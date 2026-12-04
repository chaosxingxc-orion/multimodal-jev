"""Recording-conditioned shortlist, actor reranking and joint binary decision credit."""
import math

import numpy as np
import torch
import torch.nn.functional as F


TERMS = ('positive', 'negative', 'joint')


def validate(cfg, classes):
    width, k = cfg['candidate_width'], cfg['top_k']
    if (any(type(v) is not int for v in (width, k, cfg['forward_row_cap']))
            or not 1 <= k <= width < classes - 1 or cfg['forward_row_cap'] < 1):
        raise ValueError('require 1 <= top_k <= candidate_width < number of negative cards')
    weights = cfg['weights']
    if (set(weights) != set(TERMS) or not all(math.isfinite(w) and w > 0 for w in weights.values())
            or not math.isclose(sum(weights.values()), 1.)):
        raise ValueError('invalid supervised and joint credit weights')


def nominate(prior, gold, cfg):
    """One-time CPU selection from already scored TRAIN rows; ties use frozen label order."""
    scores = np.asarray(prior)
    gold = np.asarray(gold)
    if (scores.ndim != 2 or not np.issubdtype(scores.dtype, np.floating)
            or gold.shape != (len(scores),) or not np.issubdtype(gold.dtype, np.integer)
            or np.any((gold < 0) | (gold >= scores.shape[1])) or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))):
        raise ValueError('invalid Stage1 TRAIN prior or gold')
    validate(cfg, scores.shape[1])
    descending = -scores
    descending[np.arange(len(scores)), gold] = np.inf
    chosen = np.argsort(descending, axis=1, kind='stable')[:, :cfg['candidate_width']]
    # Actor score ties also use frozen label order, independent of the prior rank.
    return np.sort(chosen, axis=1)


def batch_objective(scorer, tiles, gold, candidates, cfg, macro_count):
    """scorer.sparse takes (local recording index, tile); no menu/text-model entry point."""
    width, k = cfg['candidate_width'], cfg['top_k']
    n = len(gold)
    if not 0 < n <= macro_count or candidates.shape != (n, width):
        raise ValueError('invalid macro shard')
    neg = candidates.tolist()
    if any(len(set(row)) != width or row != sorted(row) or y in row for y, row in zip(gold, neg, strict=True)):
        raise ValueError('invalid negative shortlist')
    with torch.no_grad():
        requests = [(i, tiles[j]) for i, row in enumerate(neg) for j in row]
        before = scorer.scored_rows
        z = scorer.sparse(requests).reshape(n, width)
        ranked = scorer.scored_rows - before
        # Transfer once per shard; stable tie-break on the canonical card index.
        values = z.float().cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError('non-finite actor shortlist scores')
        cols = np.argsort(-values, axis=1, kind='stable')[:, :k]
        selected = np.take_along_axis(candidates, cols, axis=1)
    requests = [(i, tiles[j]) for i, (y, row) in enumerate(zip(gold, selected.tolist(), strict=True))
                for j in (y, *row)]
    before = scorer.scored_rows
    logits = scorer.sparse(requests).reshape(n, k + 1).float()
    pos, neg = logits[:, 0], logits[:, 1:]
    # 1 - P(accept true AND reject rival), written without cancellation near success.
    joint = (-pos).sigmoid() + pos.sigmoid() * neg.sigmoid().mean(1)
    parts = torch.stack((F.softplus(-pos).sum(), F.softplus(neg).mean(1).sum(), joint.sum())) / macro_count
    loss = parts @ parts.new_tensor([cfg['weights'][key] for key in TERMS])
    counts = (candidates.size, ranked, scorer.scored_rows - before, logits.numel())
    return parts, loss, counts


COUNTERS = ('nominated_pairs', 'rerank_forward_pairs', 'grad_forward_pairs', 'loss_pairs')


def audit_counts(row, cfg):
    n, width, k = row['anchors'], cfg['candidate_width'], cfg['top_k']
    expected = (n * width, n * width, n * (1 + k), n * (1 + k))
    if row['top_k'] != k or row['candidate_width'] != width or tuple(row[key] for key in COUNTERS) != expected:
        raise ValueError('sparse Top-K evidence differs from configuration')
