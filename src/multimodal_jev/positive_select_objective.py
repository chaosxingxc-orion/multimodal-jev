"""Positive member supervision plus separately switchable routing, invariance and separation rewards."""
import torch
from torch.nn import functional as F

from .paired_routing_reward import greedy_routing_utility


def components(z, labels, equivalent_card, replay, replay_gold, config, arm):
    opt = config['arms'][arm]
    # Explicitly normalize populations; adding a replay item cannot dilute a hard unit by accident.
    take = lambda table, indices: table.gather(-1, indices[..., None]).squeeze(-1)
    anchor, gold = z[:, 0], labels[:, 0]
    share = config['positive_hard_share']
    terms = {'positive': share * F.softplus(-take(anchor, gold)).mean() +
             (1-share) * F.softplus(-take(replay, replay_gold)).mean()}
    if opt['select']:
        utility, _, _ = greedy_routing_utility(z[:, [0, 2]], labels[:, [0, 2]],
                                               routing_temperature=config['routing_temperature'])
        terms['select'] = -config['normalized_utility_weight'] * utility.mean()
    if opt['equivalence']:
        pair = z[:, 3:5].sigmoid()
        d = take(pair[:, 0], equivalent_card) - take(pair[:, 1], equivalent_card)
        terms['equivalence'] = config['equivalence_weight'] * d.square().mean()
    if opt['margin']:
        prob = anchor.sigmoid()
        rival = prob.masked_fill(F.one_hot(gold, anchor.shape[-1]).bool(), -torch.inf).max(-1).values
        terms['margin'] = config['margin_weight'] * (config['probability_margin'] - take(prob, gold) + rival).relu().mean()
    return sum(terms.values()), terms
