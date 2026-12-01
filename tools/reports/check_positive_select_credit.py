"""Compare direct positive supervision and routing credit at the frozen Stage1 endpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_config import load_config
from tools.reports.business_routing_batch import macro, objective, selected_cells
from tools.reports.business_routing_panel import business_config


def audit(config, arm, margin):
    if not 0 < margin < 1:
        raise ValueError('probability margin must be in (0, 1)')
    torch.set_num_threads(config['threads'])
    root = Path(config['output'])
    panel = root / 'panel.npz'
    if file_hash(panel) != json.loads((root / 'prepare.json').read_bytes())['files']['panel.npz']:
        raise ValueError('prepared roster differs')
    with np.load(panel, allow_pickle=False) as arrays:
        data = {key: arrays[key] for key in ('gold', 'baseline', *(
            f'{field}_{fold}' for field in ('hard', 'equity', 'replay') for fold in config['rounds']
        ))}
    if config['arms'][arm]['route'] != 'greedy':
        raise ValueError('requires actual winner routing')
    observed = []
    for fold in config['rounds']:
        for step in range(config['steps']):
            hard, equity, replay = macro(data, config, fold, step)
            keys = selected_cells(data, hard, equity, replay)
            index = {key: i for i, key in enumerate(keys)}
            probabilities = torch.tensor(data['baseline'][tuple(zip(*keys))], dtype=torch.float64)
            slopes = probabilities * (1 - probabilities)
            logits = probabilities.logit().requires_grad_()
            full, parts = objective(logits, keys, data, hard, equity, replay, config, arm)
            gold = data['gold']
            anchors, guards = hard[:, 0], hard[:, 2]
            true_pos = [index[i, gold[i]] for i in anchors]
            positive = F.softplus(-logits[true_pos]).mean()
            probabilities_now = logits.sigmoid()
            bad_pos = [index[i, data['baseline'][i].argmax()] for i in anchors]
            gap = probabilities_now[true_pos] - probabilities_now[bad_pos]
            # At this endpoint the selected rival is the unique current strongest wrong card.
            shortfall = (margin - gap).relu().mean()
            left = [index[i, c] for i, c in zip(hard[:, 3], equity, strict=True)]
            right = [index[i, c] for i, c in zip(hard[:, 4], equity, strict=True)]
            disparity = (probabilities_now[left] - probabilities_now[right]).square().mean()
            # Unit positive weight and the identical deployed route coefficient.
            losses = {'positive_only': positive, 'positive_plus_select': positive + parts['route'],
                      'registered_B': full, 'three_rewards_one_loss': positive + parts['route'] +
                          config['edge_weight'] * shortfall + config['protection_weight'] * disparity}
            statistics = {}
            for name, loss in losses.items():
                gradient, = torch.autograd.grad(loss, logits, retain_graph=True)
                dp = (-slopes * gradient).detach().numpy()
                values = []
                for i, j in zip(anchors, guards, strict=True):
                    pi, pj = data['baseline'][[i, j]]
                    wrong, correct = pi.argmax(), pj.argmax()
                    if wrong == gold[i] or correct != gold[j] or (pi == pi.max()).sum() != 1 or (pj == pj.max()).sum() != 1:
                        raise ValueError('expected a strict wrong/correct pair')
                    gt, rival, guard = dp[index[i, gold[i]]], dp[index[i, wrong]], dp[index[j, correct]]
                    values.append((gt, rival, gt-rival, guard-rival, bool(pi[wrong] > pj[correct])))
                with torch.no_grad():
                    variance_direction = 2 * (probabilities_now[left] - probabilities_now[right]).numpy() * (dp[left] - dp[right])
                statistics[name] = [(*v, de) for v, de in zip(values, variance_direction, strict=True)]
            observed.append(statistics)
    report = {}
    for name in observed[0]:
        gold, rival, gap_direction, routing, inverted, disparity_direction = np.array([v for m in observed for v in m[name]]).T
        report[name] = dict(pairs=len(gap_direction), gold_up=int(sum(gold > 0)), wrong_winner_down=int(sum(rival < 0)),
                            choice_margin_up=int(sum(gap_direction > 0)), routing_gap_up=int(sum(routing > 0)),
                            equivalence_gap_shrinks=int(sum(disparity_direction < 0)), equivalence_gap_grows=int(sum(disparity_direction > 0)),
                            inverted_pairs=int(sum(inverted)), inverted_gap_up=int(sum((inverted == 1) & (routing > 0))))
    return dict(panel_sha256=file_hash(panel), macros=len(observed), arms=report, probability_margin=margin,
                probe_weights=dict(positive=1, select=config['normalized_utility_weight'], equivalence=config['protection_weight'], margin=config['edge_weight']),
                scope='CPU first-order independent-logit directions at the frozen endpoint; one positive term per hard anchor')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config', 'local', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--margin', required=True, type=float)
    args = parser.parse_args()
    config, _ = load_config(args.config, args.local)
    result = audit(business_config(config), args.arm, args.margin)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
