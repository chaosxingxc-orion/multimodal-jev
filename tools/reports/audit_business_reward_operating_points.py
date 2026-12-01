"""Describe single-card reliability and equivalent-pair decisions for saved pilot endpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize(scores, truth, member, edges, boundaries, threshold):
    probabilities = scores[member]
    is_member = truth[member, None] == np.arange(scores.shape[1])
    bins = []
    for i, (left, right) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
        selected = (probabilities >= left) & (
            (probabilities <= right) if i == len(boundaries) - 2 else (probabilities < right)
        )
        count = int(selected.sum())
        bins.append(dict(left=left, right=right, count=count, positives=int(is_member[selected].sum()),
                         mean_probability=float(probabilities[selected].mean()) if count else None))
    assert sum(row['count'] for row in bins) == probabilities.size
    cells = {}
    for name, indices in edges.items():
        first, second, card = indices.T
        left, right = scores[first, card], scores[second, card]
        accepted = (left >= threshold).astype(int) + (right >= threshold)
        cells[name] = dict(pairs=len(card), mean_gap=float(np.abs(left - right).mean()),
                           pairs_accepting_0_1_2=np.bincount(accepted, minlength=3).tolist())
    return dict(member_recordings=len(member), member_positives=int(is_member.sum()),
                brier=float(np.square(probabilities - is_member).mean()), bins=bins, cells=cells)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('panels', type=Path)
    parser.add_argument('verification', type=Path)
    parser.add_argument('--bins', nargs='+', type=float, required=True)
    parser.add_argument('--threshold', type=float, required=True)
    args = parser.parse_args()
    if not (0 <= args.threshold <= 1 and args.bins[0] == 0 and args.bins[-1] == 1
            and np.all(np.diff(args.bins) > 0)):
        parser.error('supply an increasing partition of [0,1] and a threshold in [0,1]')
    receipt = json.loads(args.verification.read_text())
    assert hashlib.sha256(args.predictions.read_bytes()).hexdigest() == receipt['prediction_sha256']
    panel = json.loads(args.panels.read_text())
    with np.load(args.predictions, allow_pickle=False) as raw:
        index = {uid: pos for pos, uid in enumerate(raw['ids'])}
        assert len(index) == len(raw['ids'])
        member = np.array([index[uid] for uid in panel['member']])
        assert len(set(member)) == len(member)
        truth = raw['gold']
        edges = {}
        for name, pairs in panel['pairs'].items():
            if not pairs or name.startswith('boundary'):
                continue
            indices = np.array([(index[a], index[b], c) for a, b, c in pairs])
            a, b, c = indices.T
            assert np.all(a != b) and np.all(truth[a] == truth[b])
            assert np.all((c == truth[a]) == (name.rsplit('/', 1)[1] == '1'))
            edges[name] = indices
        result = dict(panels_sha256=hashlib.sha256(args.panels.read_bytes()).hexdigest(),
                      prediction_sha256=receipt['prediction_sha256'], threshold=args.threshold)
        for name in ('baseline', 'joint'):
            result[name] = summarize(raw[name].astype(np.float64), truth, member, edges,
                                     args.bins, args.threshold)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
