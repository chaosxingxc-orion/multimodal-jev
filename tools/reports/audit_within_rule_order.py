"""Compare source confirmation recordings for the same rule across audited policies."""
import argparse
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash


def within_rule_order(reference, predictions, gold, groups, threshold):
    rows = np.arange(len(gold))
    competitors = reference.copy()
    competitors[rows, gold] = -np.inf
    hardest = competitors.argmax(1)
    outcomes = {}
    support = {}
    for name, p in predictions.items():
        # Counts are per eligible ordered (member recording, nonmember recording, fixed rule).
        total = np.zeros((3, 3), dtype=np.int64)
        per_rule = []
        for card in np.unique(gold):
            pos = rows[gold == card]
            neg = rows[hardest == card]
            i, j = np.nonzero(groups[pos, None] != groups[neg][None, :])
            if not len(i):
                continue
            left, right = pos[i], neg[j]
            def order(matrix):
                a, b = matrix[left, card], matrix[right, card]
                return (a > b).astype(int) - (a < b).astype(int) + 1
            cross = np.bincount(3*order(reference)+order(p), minlength=9).reshape(3, 3)
            total += cross
            # Macro gives each evaluable rule equal weight regardless of pair count.
            per_rule.append(float(cross[:,2].sum()/len(left)))
            support[str(card)] = len(i)
        if not per_rule:
            raise ValueError('no cross-group pairs')
        outcomes[name] = dict(stage1_by_candidate_order=total.tolist(), strict_order_macro=float(np.mean(per_rule)),
                              truth_accepted=int((p[rows,gold].astype(float)>=threshold).sum()),
                              frozen_rival_accepted=int((p[rows,hardest].astype(float)>=threshold).sum()))
    return dict(rows=len(rows), pairs_by_rule=support, order=['reversed','tied','correct'], endpoints=outcomes)


def audit(root, receipt, frozen_run):
    read = lambda path: json.loads(path.read_bytes())
    proof, result, run = read(receipt)['result'], read(root/'audit.json'), read(frozen_run)
    if (proof['status'] != 'audited' or result['audited'] is not True or
        {'file':'audit.json','sha256':file_hash(root/'audit.json')} not in proof['evidence'] or
        result['predictions'] != file_hash(root/'predictions.npz') or
        run['arrays_sha'] != file_hash(root/'panel.npz') or run['panel_sha'] != file_hash(root/'panel.json')):
        raise ValueError('unverified source population or endpoints')
    panel = read(root/'panel.json')
    start = panel['hold_offset']
    with np.load(root/'panel.npz', allow_pickle=False) as f, np.load(root/'predictions.npz', allow_pickle=False) as pred:
        ref, gold, groups = (f[k][start:] for k in ('baseline','gold','groups'))
        if not np.array_equal(ref,pred['baseline']) or result['threshold'] != panel['threshold']['threshold']:
            raise ValueError('reference or threshold mismatch')
        values = {k:pred[k] for k in pred.files}
        for p in values.values():
            if p.shape != ref.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
                raise ValueError('invalid probability matrix')
        return dict(predictions_sha256=result['predictions'], panel_sha256=run['arrays_sha'],
                    threshold=result['threshold'], **within_rule_order(ref,values,gold,groups,result['threshold']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root','receipt','frozen_run'):
        parser.add_argument(key,type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2,allow_nan=False))
