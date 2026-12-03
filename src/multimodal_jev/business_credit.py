"""Partial business credit for complete menus and matched specification edits."""
import math

import torch


CREDIT_TERMS = ("choice", "positive", "negative", "consistency", "counterfactual")


def validate(spec, reward):
    weights = spec['weights']
    if (set(weights) != set(CREDIT_TERMS)
            or not all(math.isfinite(w) and w > 0 for w in weights.values())
            or not math.isclose(sum(weights.values()), 1.)
            or not 0 < spec['choice_power'] <= 1
            or not 0 < spec['edit_margin'] < reward['negative_cap'] < reward['positive_floor'] < 1
            or not math.isfinite(reward['temperature']) or reward['temperature'] <= 0 or not 0 <= reward['named_weight'] <= 1):
        raise ValueError('invalid business credit contract')


def row_deficits(row, gold, cfg, edge, power):
    """Each deficit is 1 minus the corresponding bounded partial reward."""
    prob = row.sigmoid()
    truth = prob[gold]
    floor, cap = cfg['positive_floor'], cfg['negative_cap']
    choice = 1 - (power * (row / cfg['temperature']).log_softmax(0)[gold]).exp()
    positive = (floor-truth).relu() / floor
    wrong = prob.masked_fill(torch.arange(len(row), device=row.device) == gold, -torch.inf).max()
    negative = (wrong-cap).relu() / (1-cap)
    named = edge[gold]
    gap = floor-cap
    directed = (((prob-cap).relu()/(1-cap) + (gap-truth+prob).relu()/(1+gap)) * named).sum()
    directed = directed / (2*named.sum().clamp_min(1))
    share = cfg['named_weight'] * named.any()
    return choice, positive, (1-share)*negative + share*directed


def menu_deficits(logits, prob, gold, cfg, edge, power):
    """Vectorized row deficits from the shared menu logits and probabilities."""
    target = gold[:, None]
    truth = prob.gather(1, target)
    floor, cap = cfg['positive_floor'], cfg['negative_cap']
    choice = 1 - (power * (logits / cfg['temperature']).log_softmax(1).gather(1, target)).exp()
    positive = (floor - truth).relu() / floor
    wrong = prob.scatter(1, target, -torch.inf).amax(dim=1, keepdim=True)
    negative = (wrong - cap).relu() / (1 - cap)
    named = edge.index_select(0, gold)
    gap = floor - cap
    named_cost = (prob - cap).relu() / (1 - cap) + (gap - truth + prob).relu() / (1 + gap)
    directed = (named_cost * named).sum(1, keepdim=True) / (2 * named.sum(1, keepdim=True).clamp_min(1))
    share = cfg['named_weight'] * named.any(dim=1, keepdim=True)
    return torch.cat((choice, positive, (1 - share) * negative + share * directed), dim=1)


def consistency_deficit(truth):
    weak = torch.minimum(truth[::2], truth[1::2])
    strong = torch.maximum(truth[::2], truth[1::2]).detach()
    return (strong-weak).square().mean()


def edited_deficit(on, off, true, cfg, epsilon):
    """Only the clause-present wrong score and the edited true score receive credit."""
    b = off.detach()
    target = torch.minimum(torch.full_like(b, cfg['negative_cap']-epsilon),
                           b-torch.minimum(torch.full_like(b, epsilon), b/2))
    exclusion = (on-target).relu() / (1-target)
    true_shortfall = (cfg['positive_floor']-true).relu() / cfg['positive_floor']
    return (exclusion + true_shortfall) / 2
