"""Fit one shared positive-slope probability map to a frozen endpoint's source TRAIN outputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_card_probability_scale import digest, fit_affine, read, sigmoid
from paired_stage2_error_profile import arm_data


def summarize(z, gold, mapped):
    y = np.arange(z.shape[1]) == gold[:, None]
    p = sigmoid(mapped)
    squared = (p - y) ** 2
    high = p > .9
    return dict(rows=len(z), top1_changes=int((z.argmax(1) != p.argmax(1)).sum()),
                brier=float(squared.mean()), positive_brier=float(squared[y].mean()),
                negative_brier=float(squared[~y].mean()),
                nll=float((np.logaddexp(0, mapped) - y * mapped).mean()),
                high_pairs=int(high.sum()), high_true=int((high & y).sum()))


def logits(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("interior member scores required")
    return np.log(p) - np.log1p(-p)


def audit(root, arm, folds, old, datasets):
    cfg = read(root/'entry/calibration-fit.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    cal = cfg['calibration']
    roster = read(root/'entry/calibration-roster.json', cal['roster']['sha256'])
    parent = read(root/'entry/parent.json', cfg['parent_sha'])
    release = Path(parent['release'])
    manifest = read(release/'MANIFEST.json', parent['release_sha256'])
    task = read(release/'tasks.json', manifest['files']['tasks.json'])['intent']
    cards = [c['id'] for c in task['schema']['candidates']]
    identity = {}
    inputs = {}
    for path in cfg['shards']:
        rel = Path(path).name + '/' + arm + '.json'
        inputs[rel] = digest((root/rel).read_bytes())
        shard = read(root/rel, inputs[rel])
        if shard['policy_id'] != cal['policy_ids'][arm]:
            raise ValueError("endpoint mismatch")
        for item in shard['records']:
            if item['id'] in identity:
                raise ValueError("duplicate recording")
            identity[item['id']] = item['prob']
    ids = [r['id'] for r in roster]
    if len(ids) != len(set(ids)) or set(ids) != set(identity) or len(ids) != cal['recordings']:
        raise ValueError("population mismatch")
    z = logits([identity[i] for i in ids])
    if z.shape != (len(ids),len(cards)):
        raise ValueError("candidate geometry mismatch")
    gold = np.array([cards.index(r['intent']) for r in roster])
    groups = [r['source_group'] for r in roster]
    fold_ids = np.array([int(digest(g.encode()),16) % folds for g in groups])
    mapped = np.empty_like(z)
    for fold in range(folds):
        valid = fold_ids == fold
        if not valid.any() or valid.all():
            raise ValueError("empty fold")
        a,b = fit_affine(z[~valid], gold[~valid])
        mapped[valid] = a*z[valid] + b
    a,b = fit_affine(z, gold)
    def previous(s):
        return old['a'] * s + old['b']
    held = {}
    for ds in datasets:
        labels, truth, metrics, probs, seal = arm_data(root, ds, arm)
        if metrics['policy_id'] != cal['policy_ids'][arm]:
            raise ValueError("held-out policy mismatch")
        x = logits(probs)
        y = np.array([labels.index(r['gold']) for r in truth])
        held[ds] = dict(seal=seal, old=summarize(x,y,previous(x)), endpoint=summarize(x,y,a*x+b))
    return dict(policy=cal['policy_ids'][arm], roster=cal['roster']['sha256'], shards=inputs,
                groups=len(set(groups)), source_cards=len(cards), folds=folds, old_map=[old['a'],old['b']], a=float(a), b=float(b),
                source_old=summarize(z,gold,previous(z)),source_oof=summarize(z,gold,mapped), heldout=held)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('arm')
    parser.add_argument('scale',type=Path)
    parser.add_argument('folds',type=int)
    parser.add_argument('datasets', nargs='+')
    args=parser.parse_args()
    print(json.dumps(audit(args.root, args.arm, args.folds, read(args.scale)['frozen_probability'],
                           args.datasets), indent=2, allow_nan=False))
