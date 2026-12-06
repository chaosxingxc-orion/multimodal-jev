"""Exact one-step execute/defer credit with global actor hard-negative mining."""
import math

import numpy as np
import torch
import torch.nn.functional as F

TERMS = ('positive', 'negative', 'margin', 'harness')
COUNTERS = ('nominated_pairs', 'rerank_forward_pairs', 'grad_forward_pairs', 'loss_pairs')


def validate(cfg, classes):
    k = cfg['top_k']
    if (type(k) is not int or not 1 <= k < classes or cfg['classes'] != classes
            or type(cfg['forward_row_cap']) is not int or cfg['forward_row_cap'] < 1):
        raise ValueError('invalid global Top-K menu or budget')
    if (not 0 < cfg['margin'] < 1 or not 0 < cfg['threshold'] < 1
            or not 0 < cfg['defer_cost'] < cfg['wrong_cost']
            or not all(math.isfinite(cfg[x]) and cfg[x] > 0 for x in ('temperature','wrong_cost','slope'))
            or not math.isfinite(cfg['bias'])):
        raise ValueError('invalid gate calibration, temperature or action costs')
    w = cfg['weights']
    if set(w) != set(TERMS) or not all(math.isfinite(x) and x >= 0 for x in w.values()) or not math.isclose(sum(w.values()), 1):
        raise ValueError('invalid credit weights')


def objective(pos, neg, correct, cfg, macro):
    # Winner and top-K are discrete and detached; selected logits are differentiable.
    winner = torch.where(correct, pos, neg[:,0])
    tau = cfg['threshold']
    gate = torch.sigmoid((cfg['slope'] * winner + cfg['bias'] - math.log(tau/(1-tau))) / cfg['temperature'])
    cost = torch.where(correct, 0., cfg['wrong_cost']) * gate + cfg['defer_cost'] * (1-gate)
    gap = F.relu(cfg['margin'] - pos.sigmoid() + neg.sigmoid().amax(1)).square()
    parts = torch.stack([x.sum() for x in (F.softplus(-pos), F.softplus(neg).mean(1), gap, cost)]) / macro
    return parts, parts @ parts.new_tensor([cfg['weights'][key] for key in TERMS])


def scan_rivals(scorer, tiles, gold, cfg, mark=None, row_ids=None):
    n, k, width = len(gold), cfg['top_k'], len(tiles)-1
    all_cols = np.arange(width+1)
    rivals = np.broadcast_to(all_cols,(n,width+1))[all_cols[None,:] != np.asarray(gold)[:,None]].reshape(n,width)
    row_ids = range(n) if row_ids is None else row_ids
    before = scorer.scored_rows
    with torch.no_grad():
        scan = {"row_cap": cfg["scan_row_cap"]} if "scan_row_cap" in cfg else {}
        scores = scorer.sparse([(i,tiles[j]) for i,row in zip(row_ids,rivals,strict=True) for j in row], **scan).reshape(n,width)
        scores = scores.float().cpu().numpy()
        if mark:
            mark("scan_and_transfer")
        if not np.isfinite(scores).all():
            raise ValueError('non-finite rollout logits')
        order = np.argsort(-scores, axis=1, kind='stable')[:, :k]
        chosen = np.take_along_axis(rivals, order, axis=1)
        strongest = np.take_along_axis(scores,order[:,:1],axis=1)[:,0]
    if mark:
        mark("host_topk")
    return chosen, strongest, scorer.scored_rows - before


def selected_logits(scorer, tiles, gold, cfg, mark=None):
    n,k,width = len(gold),cfg["top_k"],len(tiles)-1
    chosen,strongest,ranked = scan_rivals(scorer,tiles,gold,cfg,mark)
    before = scorer.scored_rows
    req = [(i, tiles[j]) for i,row in enumerate(chosen) for j in (gold[i], *row)]
    grad = {"row_cap": cfg["gradient_row_cap"]} if "gradient_row_cap" in cfg else {}
    z = scorer.sparse(req, **grad).float().reshape(n,1+k)
    pos, neg = z[:,0], z[:,1:]
    with torch.no_grad():
        other = torch.as_tensor(strongest,device=z.device)
        tie = torch.as_tensor(np.asarray(gold) < chosen[:,0],device=z.device)
        correct = (pos > other) | ((pos == other) & tie)
    if mark:
        mark("selected_forward")
    return pos, neg, correct, (n*width,ranked,scorer.scored_rows-before,z.numel())


def batch_objective(scorer, tiles, gold, cfg, macro):
    pos, neg, correct, counts = selected_logits(scorer, tiles, gold, cfg)
    parts, loss = objective(pos, neg, correct, cfg, macro)
    return parts, loss, counts


def audit_counts(row,cfg):
    if cfg.get('mode') == 'global_actor_cartesian':
        from .cartesian_harness import audit_counts as check_grid
        return check_grid(row,cfg)
    n, width, k = row['anchors'], cfg['classes']-1, cfg['top_k']
    if (row['candidate_width'] != width or row['top_k'] != k
            or tuple(row[key] for key in COUNTERS) != (n*width,n*width,n*(1+k),n*(1+k))):
        raise ValueError('unexpected full-menu rollout or sparse replay row count')


DUAL_TERMS = ('positive', 'negative', 'margin', 'ranking', 'selection')


def validate_dual(cfg, classes):
    k = cfg['top_k']
    w = cfg['weights']
    if any(type(cfg[key]) is not int or cfg[key] < 1 for key in
           ('scan_row_cap', 'gradient_row_cap') if key in cfg):
        raise ValueError('invalid phase row cap')
    if cfg.get('selection_credit', 'pair_mean') not in ('pair_mean','weakest_side','two_sided_log'):
        raise ValueError('unknown selection credit')
    if (type(k) is not int or not 1 <= k < classes or cfg['classes'] != classes
            or type(cfg['forward_row_cap']) is not int or cfg['forward_row_cap'] < 1
            or not 0 < cfg['margin'] < 1 or not 0 <= cfg['ema_beta'] < 1
            or not 0 < cfg['initial_threshold'] < 1 or set(w) != set(DUAL_TERMS)
            or not all(math.isfinite(x) and x > 0 for x in (*w.values(), cfg['rank_temperature'], cfg['gate_temperature']))
            or not math.isclose(sum(w.values()), 1)):
        raise ValueError('invalid dual harness objective')


def macro_threshold(pos, neg, macro, rank, world, previous, beta, sum_tensor):
    from multimodal_jev.harness_decision import fit_interval
    scores = pos.new_zeros((macro, 2))
    # Each slot has exactly one owner (also on uneven tails); sum only detached statistics.
    scores[rank::world] = torch.stack((pos.detach().sigmoid(), neg.detach().amax(1).sigmoid()), 1)
    p, h = sum_tensor(scores).double().cpu().numpy().T
    raw = fit_interval(p, h, previous)
    return raw, previous + (1-beta)*(raw-previous)


def dual_objective(pos, neg, cfg, macro, threshold):
    # Expected unit reward for drawing gold from a categorical group policy.
    rank_prob = torch.cat((pos[:,None], neg), 1).div(cfg['rank_temperature']).softmax(1)[:,0]
    # Uniform opponent credit: accept gold AND reject the drawn opponent under soft gates.
    # The deployed gate uses ALL opponents; the pair average supplies dense partial credit.
    cut = math.log(threshold/(1-threshold))
    temp = cfg['gate_temperature']
    credit = cfg.get('selection_credit', 'pair_mean')
    if credit == 'two_sided_log':
        # Negative log of the product of the gold-accept and hardest-rival-reject gates.
        selection = F.softplus((cut-pos)/temp) + F.softplus((neg.amax(1)-cut)/temp)
    elif credit == 'weakest_side':
        selection = 1-torch.minimum((pos-cut)/temp, (cut-neg.amax(1))/temp).sigmoid()
    else:
        selection = 1-((pos-cut)/temp).sigmoid() * ((cut-neg)/temp).sigmoid().mean(1)
    gap = F.relu(cfg['margin'] - pos.sigmoid() + neg.sigmoid().amax(1)).square()
    parts = torch.stack([v.sum() for v in (F.softplus(-pos), F.softplus(neg).mean(1), gap,
                                            1-rank_prob, selection)]) / macro
    return parts, parts @ parts.new_tensor([cfg['weights'][key] for key in DUAL_TERMS])
