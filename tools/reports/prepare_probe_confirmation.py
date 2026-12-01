"""Materialize all registered fit folds and the pre-reserved, source-only confirmation roster."""
import argparse
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_file, commit_json
from multimodal_jev.local_config import load_config


def prepare(c):
    source = Path(c['sealed_panel'])
    reserve_path = source / c['reserve']['file']
    if file_hash(reserve_path) != c['reserve']['sha256']:
        raise ValueError('confirmation roster differs from the pre-screen reservation')
    reserve = json.loads(reserve_path.read_bytes())
    for name, digest in reserve['source_inputs'].items():
        if file_hash(source/name) != digest:
            raise ValueError('original panel differs')
    meta = json.loads((source/'panel.json').read_bytes())
    start = meta['hold_offset']
    ids = reserve['ids']
    with np.load(source/'panel.npz',allow_pickle=False) as panel:
        full_ids = panel['ids'].tolist()
        if (full_ids != [r['id'] for r in meta['rows']] or len(set(full_ids)) != len(full_ids)
                or len(ids) != len(set(ids)) or meta['source_policy'] != reserve['source_policy']):
            raise ValueError('inconsistent source roster')
        lookup = {uid:i for i,uid in enumerate(full_ids)}
        confirm = np.array([lookup[uid] for uid in ids])
        if np.any(confirm < start) or set(panel['groups'][:start]) & set(panel['groups'][confirm]):
            raise ValueError('confirmation overlaps training groups')
        keep = np.r_[np.arange(start), confirm]
        arrays = {k:panel[k][keep] for k in ('ids','groups','gold','baseline')}
        for fold in c['rounds']:
            hard, equity, replay = [panel[f'{k}_{fold}'] for k in ('hard','equity','replay')]
            if min(hard.min(),replay.min())<0 or max(hard.max(),replay.max())>=start:
                raise ValueError('illegal training role')
            for key, data in [('hard',hard),('equity',equity),('replay',replay)]:
                arrays[f'{key}_{fold}'] = data
        remap=np.full(len(full_ids)-start,-1)
        remap[confirm-start]=np.arange(len(confirm))
        for sign in (0,1):
            i,j,card=panel[f'confirm_{sign}'].T
            left,right=remap[i],remap[j]
            allowed=(left>=0)&(right>=0)
            if not allowed.any():
                raise ValueError('missing independent equivalent pairs')
            arrays[f'confirm_{sign}']=np.column_stack([left[allowed],right[allowed],card[allowed]])
    out=Path(c['output'])
    out.mkdir(parents=True,exist_ok=True)
    selected=[meta['rows'][i] for i in keep]
    real=reserve['population']['real']['recordings']
    if [v['synthetic'] for v in selected[start:]] != [False]*real+[True]*(len(ids)-real):
        raise ValueError('wrong evaluation strata order')
    meta=dict(meta,rows=selected)
    if (out/'panel.json').exists():
        if json.loads((out/'panel.json').read_bytes())!=meta:
            raise ValueError('existing metadata differs')
    else:
        commit_json(out/'panel.json',meta)
    if (out/'panel.npz').exists():
        with np.load(out/'panel.npz',allow_pickle=False) as saved:
            if set(saved)!=set(arrays) or any(not np.array_equal(saved[k],v) for k,v in arrays.items()):
                raise ValueError('existing confirmation panel differs')
    else:
        commit_file(out/'panel.npz',lambda f:np.savez(f,**arrays))
    provenance={}
    if 'training_view' in c:
        if file_hash(c['training_view']['path'])!=c['training_view']['sha256']:
            raise ValueError('training manifest differs')
        provenance['train_manifest']=c['training_view']['sha256']
    return dict(**provenance,population=len(ids),real=real,synthetic=len(ids)-real,rounds=c['rounds'],
                confirm_pairs=[len(arrays[f'confirm_{i}']) for i in (0,1)],
                files={k:file_hash(out/k) for k in ('panel.json','panel.npz')},
                reserve_sha256=c['reserve']['sha256'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('config','local'):
        parser.add_argument(key,type=Path)
    args=parser.parse_args()
    print(json.dumps(prepare(load_config(args.config,args.local)[0]),indent=2))
