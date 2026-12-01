"""Positive member supervision plus separately switchable routing, invariance and separation rewards."""
import math

import torch
from torch.nn import functional as F

from .paired_routing_reward import greedy_routing_utility


def crossed_margin_cost(z, labels, config, options):
    """Probability gaps for a labelled two-audio, two-rule contrast."""
    row = torch.arange(z.shape[0], device=z.device)
    a, b = labels[:, 0], labels[:, 1]
    aa, ab = z[row, 0, a], z[row, 0, b]
    ba, bb = z[row, 1, a], z[row, 1, b]
    positives = torch.stack((aa, bb), dim=-1).sigmoid()
    wrong_logits = torch.stack((ab, ba), dim=-1)
    negatives = wrong_logits.sigmoid()
    margin = config['probability_margin']
    # Crossing tests one named rival; keep other menu competitors visible.
    wrong = z[:, :2].masked_fill(F.one_hot(labels[:, :2], z.shape[-1]).bool(), -torch.inf)
    row_gaps = positives - wrong.max(-1).values.sigmoid()
    gaps = row_gaps
    if options['audio_swap']:
        # Same rule A: A-audio over B-audio. Same rule B: B-audio over A-audio.
        gaps = torch.cat((gaps, positives - negatives.flip((-1,))), dim=-1)
    cost = (margin - gaps).relu().mean()
    if options['false_accept_cost']:
        cap = config['false_accept_probability']
        if not 0 < cap < 1:
            raise ValueError('false-accept operating point must lie inside (0,1)')
        scope = options.get('false_accept_scope', 'crossed_cells')
        if scope == 'crossed_cells':
            penalty = (F.softplus(wrong_logits) + math.log1p(-cap)).relu()
        elif scope == 'menu_exceedances':
            # One violating rule reproduces the original one-rule cost exactly.
            # At zero PyTorch chooses the zero subgradient of the Euclidean norm.
            excess = (F.softplus(wrong) + math.log1p(-cap)).relu()
            penalty = torch.linalg.vector_norm(excess, dim=-1)
        else:
            raise ValueError('unknown false accept scope')
        cost = cost + config['false_accept_weight'] * penalty.mean()
    return cost


def components(z, labels, equivalent_card, replay, replay_gold, config, arm):
    opt = config['arms'][arm]
    # Explicitly normalize populations; adding a replay item cannot dilute a hard unit by accident.
    take = lambda table, indices: table.gather(-1, indices[..., None]).squeeze(-1)
    anchor, gold = z[:, 0], labels[:, 0]
    share = config['positive_hard_share']
    true_logits = take(z[:, :2], labels[:, :2]) if 'crossed' in opt else take(anchor, gold)
    supervision = opt.get('supervision', 'positive')
    if supervision == 'positive':
        terms = {'positive': share * F.softplus(-true_logits).mean() +
                 (1-share) * F.softplus(-take(replay, replay_gold)).mean()}
    elif supervision == 'representative_menu':
        # One trusted single-member menu per uniform replay request. A sum over
        # rules keeps the gold log-score coefficient independent of menu size.
        truth = F.one_hot(replay_gold, replay.shape[-1]).to(replay.dtype)
        terms = {'replay_member': F.binary_cross_entropy_with_logits(
            replay, truth, reduction='none').sum(-1).mean()}
    else:
        raise ValueError('unknown member supervision population')
    if opt['select']:
        utility, _, _ = greedy_routing_utility(z[:, [0, 2]], labels[:, [0, 2]],
                                               routing_temperature=config['routing_temperature'])
        terms['select'] = -config['normalized_utility_weight'] * utility.mean()
    if opt['equivalence']:
        pair = z[:, 3:5].sigmoid()
        d = take(pair[:, 0], equivalent_card) - take(pair[:, 1], equivalent_card)
        terms['equivalence'] = config['equivalence_weight'] * d.square().mean()
    if 'crossed' in opt:
        terms['crossed_margin'] = config['margin_weight'] * crossed_margin_cost(z, labels, config, opt['crossed'])
    if opt['margin']:
        prob = anchor.sigmoid()
        rival = prob.masked_fill(F.one_hot(gold, anchor.shape[-1]).bool(), -torch.inf).max(-1).values
        terms['margin'] = config['margin_weight'] * (config['probability_margin'] - take(prob, gold) + rival).relu().mean()
    return sum(terms.values()), terms
