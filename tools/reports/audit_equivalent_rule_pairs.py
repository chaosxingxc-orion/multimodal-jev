"""Re-score equivalent audio pairs using the independently audited prediction matrix."""
import argparse
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash


def pair_metrics(p, gold, groups, edges, member, threshold, confidence):
    left, right, card = edges.T
    if not len(left):
        return {'pairs': 0}
    if (np.any(edges < 0) or np.any(edges[:, :2] >= len(gold)) or np.any(card >= p.shape[1])
            or np.any(left == right) or np.any(groups[left] != groups[right])
            or np.any(gold[left] != gold[right]) or np.any((gold[left] == card) != member)):
        raise ValueError('incompatible equivalent pair or rule label')
    a, b = p[left, card].astype(float), p[right, card].astype(float)
    win = p.argmax(axis=1)
    hit = win == gold
    high = p.max(axis=1).astype(float) >= confidence
    both_wrong = ~hit[left] & ~hit[right]
    # The weaker endpoint has lower truth probability for both member and nonmember pairs.
    evidence = np.minimum(a, b) if member else 1 - np.maximum(a, b)
    accepted_a, accepted_b = a >= threshold, b >= threshold
    return dict(pairs=len(left), recordings=len(np.unique(edges[:, :2])), groups=len(np.unique(groups[left])),
                both_choice_correct=int((hit[left] & hit[right]).sum()),
                same_winner_both_wrong=int((both_wrong & (win[left] == win[right])).sum()),
                high_confidence_both_wrong=int((both_wrong & high[left] & high[right]).sum()),
                both_select_correct=int(((accepted_a == member) & (accepted_b == member)).sum()),
                both_select_wrong=int(((accepted_a != member) & (accepted_b != member)).sum()),
                select_disagrees=int((accepted_a != accepted_b).sum()),
                weak_truth_probability_p10=float(np.quantile(evidence, .1)),
                rule_probability_gap_p90=float(np.quantile(abs(a-b), .9)))


def audit(root, receipt, frozen_run, confidence):
    read = lambda path: json.loads(path.read_bytes())
    proof = read(receipt)['result']
    scores = read(root/'audit.json')
    run = read(frozen_run)
    if (not 0 < confidence < 1 or proof['status'] != 'audited' or scores['audited'] is not True
            or {'file': 'audit.json', 'sha256': file_hash(root/'audit.json')} not in proof['evidence']
            or file_hash(root/'predictions.npz') != scores['predictions']
            or file_hash(root/'panel.json') != run['panel_sha'] or file_hash(root/'panel.npz') != run['arrays_sha']):
        raise ValueError('prediction, audit or population identity differs')
    meta = read(root/'panel.json')
    start = meta['hold_offset']
    threshold = meta['threshold']['threshold']
    if scores['threshold'] != threshold:
        raise ValueError('threshold differs from audited operating point')
    results = {}
    with np.load(root/'panel.npz', allow_pickle=False) as panel, np.load(root/'predictions.npz', allow_pickle=False) as pred:
        y, groups = panel['gold'][start:], panel['groups'][start:]
        if not np.array_equal(panel['baseline'][start:], pred['baseline']):
            raise ValueError('baseline or row order differs')
        for key in pred.files:
            p = pred[key]
            if p.shape != pred['baseline'].shape or not np.isfinite(p).all() or np.any((p<0) | (p>1)):
                raise ValueError('invalid full-menu probabilities')
            results[key] = {label: pair_metrics(p, y, groups, panel[f'confirm_{sign}'], bool(sign), threshold, confidence)
                            for sign, label in enumerate(('nonmember', 'member'))}
    return dict(audit_sha256=file_hash(root/'audit.json'), prediction_sha256=scores['predictions'],
                member_threshold=threshold, confidence_observation=confidence, endpoints=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'receipt', 'frozen_run'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--confidence', required=True, type=float)
    args = parser.parse_args()
    print(json.dumps(audit(**vars(args)), indent=2))
