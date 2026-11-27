"""Seal a mixed TRAIN control, disjoint by wording, audio, native ID and source group."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.local_config import load_config
from tools.reports.decision_source_evidence import annotations, checked, components, read, tag


def finite_ids(plan, part):
    return {s['id'] for i in plan[part] for s in plan['updates'][i]['slots'] if not s['padding']}


def build(config, design, fit_panel):
    base = Path(config['pool'])
    manifest = read(checked(base / 'MANIFEST.json', config['pool_sha256']))
    items = read(checked(base / 'rows.json', manifest['files']['rows.json']))
    cal = read(checked(base / 'calibration.json', manifest['files']['calibration.json']))
    ref = torch.load(checked(base / 'reference.pt', manifest['files']['reference.pt']), weights_only=True).numpy()
    if ref.shape != (len(items), len(manifest['candidate_ids'])) or not np.isfinite(ref).all():
        raise ValueError('reference shape or score invalid')
    allrows = dict(items)
    for r in cal:
        if r['id'] in allrows:
            raise ValueError('calibration source overlap')
        allrows[r['id']] = dict(intent=r['intent'], group=r['source_group'], audio_sha256=r['audio_sha256'])
    roots = components(allrows, annotations(config['annotations'], set(allrows)))
    by_root = defaultdict(set)
    for uid, row in allrows.items():
        by_root[roots[uid]].add(row['intent'])
    fit = read(checked(fit_panel, design['fit_panel_sha256']))
    plan = read(checked(Path(config['independent_root'])/'package/entry/optimizer-buckets.json', config['independent_sha256']))
    dev = read(checked(Path(config['development_plan']), config['development_sha256']))
    used = {roots[u] for u in set(allrows).difference(items) | set(fit['rows']) |
            finite_ids(plan, 'finite') | finite_ids(plan, 'independent') | finite_ids(dev, 'finite')}
    used.update(k for k, intents in by_root.items() if len(intents) > 1)
    groups = {name: [] for name in design['groups']}
    counts = Counter()
    for uid in sorted(items, key=lambda u: tag(design['seed'] + ':' + u)):
        if roots[uid] in used:
            continue
        row = items[uid]
        scores = ref[row['index']]
        gold = row['gold']
        order = np.argsort(-scores, kind='stable')
        rivals = order[order != gold][:design['wrong_cards']]
        gap = float(scores[gold] - scores[rivals[0]])
        if gap != row['ref_gap'] or rivals[0] != row['competitor']:
            raise ValueError('frozen row and raw scores differ')
        rank = int(np.flatnonzero(order == gold)[0]) + 1
        if gap > 0:
            kind = row['stratum']
        elif gap == 0:
            kind = 'tie'
        else:
            kind = f'rank{rank}' if rank < 4 else 'rank4plus'
        if kind not in groups or len(groups[kind]) == design['per_stratum']:
            continue
        cards = [gold, *map(int, rivals)]
        groups[kind].append(dict(ids=[uid], cards=cards, phase=kind, rank=rank, ref=[scores[cards].tolist()]))
        used.add(roots[uid])
        counts[kind] += 1
        if all(len(records) == design['per_stratum'] for records in groups.values()):
            break
    if min(map(len, groups.values())) != design['per_stratum']:
        raise ValueError(f'incomplete control groups: {counts}')
    examples = [v for records in groups.values() for v in records]
    return dict(pool_manifest=config['pool_sha256'], protocol=design, examples=examples,
                rows={u:{k:items[u][k] for k in ('audio_sha256','group')} for v in examples for u in v['ids']})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'local', 'design', 'fit_panel'):
        ap.add_argument(arg, type=Path)
    args = ap.parse_args()
    c, _ = load_config(args.source, args.local)
    print(json.dumps(build(c, read(args.design), args.fit_panel), indent=2))
