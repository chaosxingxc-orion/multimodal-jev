"""Prepare a group-isolated, source TRAIN panel without using held-out targets."""
import json
from pathlib import Path

import numpy as np

from multimodal_jev.local_checkpoint import commit_file, commit_json
from tools.reports.counterfactual_readout_trial import digest, load_inputs
from tools.reports.extend_business_reward_pilot import operating_point
from tools.reports.pilot_stage2_business_rewards import key


def prepare(cfg):
    p, _, _, labels, ids, groups, populations, equiv = load_inputs(cfg)
    if digest(cfg['full']) != cfg['full_sha']:
        raise ValueError('TRAIN manifest differs')
    full = json.loads(Path(cfg['full']).read_bytes())
    rows = {row['id']: row for row in full['rows']}
    out = Path(cfg['output'])
    out.mkdir(parents=True, exist_ok=True)
    selected = []
    edges = {}
    for r, pop in zip(cfg['rounds'], populations[1:], strict=True):
        ordered = sorted(range(len(pop)), key=lambda k: (key(cfg['subset_seed'],str(groups[pop[k]])), str(ids[pop[k]])))
        local = np.array(ordered[:cfg['train_per_fold']])
        selected.append(pop[local])
        remap = np.full(len(pop), -1)
        remap[local] = np.arange(len(local))
        for sign, triples in enumerate(equiv[str(r)]):
            i,j,c = triples.numpy().T
            keep = (remap[i]>=0)&(remap[j]>=0)
            if not keep.any():
                raise ValueError('empty training invariance cell')
            edges[f'eq_{r}_{sign}'] = np.stack([remap[i[keep]],remap[j[keep]],c[keep]],1)
    confirm = populations[0]
    for sign, triples in enumerate(equiv['confirm']):
        edges[f'confirm_{sign}'] = triples.numpy()
    order = np.concatenate([*selected,confirm])
    with np.load(cfg['panels'],allow_pickle=False) as panels:
        cal = panels['calibrate']
    if set(groups[order]) & set(groups[cal]):
        raise ValueError('calibration group overlap')
    threshold = operating_point(p.numpy(), labels.numpy(), cal, cfg['negative_budget'])
    records = [rows[u] for u in ids[order]]
    if any(row['synthetic'] or full['labels'][int(labels[ix])] != row['intent'] for row,ix in zip(records,order,strict=True)):
        raise ValueError('source supervision mismatch')
    commit_json(out/'panel.json', dict(rows=records,labels=full['labels'],threshold=threshold))
    commit_file(out/'panel.npz', lambda f: np.savez(f,baseline=p[order].numpy(),gold=labels[order].numpy(),
                groups=groups[order],ids=ids[order], **edges))
    return dict(files={k:digest(out/k) for k in ('panel.json','panel.npz')},fold_sizes=list(map(len,selected)),
                confirm=len(confirm),calibration=len(cal),threshold=threshold)
