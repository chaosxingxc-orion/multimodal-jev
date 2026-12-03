"""Adapt the authenticated complete Stage2 view without mining or scoring again."""
from pathlib import Path
import json
import math
import numpy as np
import torch
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_file,commit_json


def prepare_full(c,root):
    bucketed = 'bucket_training' in c
    if bucketed:
        from multimodal_jev.bucket_menu_training import menu_runtime
        if 'episodes_per_rank' in c or 'steps' in c:
            raise ValueError('bucket epoch sets its own update count')
        menu_runtime(c['bucket_training'], c['reward'])
    view=Path(c['formal']['view']);manifest=view/'MANIFEST.json'
    if file_hash(manifest)!=c['formal']['manifest']:raise ValueError('different full Stage2 view')
    m=json.loads(manifest.read_bytes())
    def pinned(name):
        p=view/name
        if file_hash(p)!=m['files'][name]:raise ValueError('changed view asset '+name)
        return p
    rows=sorted(json.loads(pinned('rows.json').read_bytes()).values(),key=lambda r:r['index'])
    n=len(rows); labels=m['candidate_ids'];ref=torch.load(pinned('reference.pt'),weights_only=True,map_location='cpu').numpy()
    if (n!=m['recordings'] or [r['index'] for r in rows]!=list(range(n))
        or ref.shape!=(n,len(labels)) or not ((ref>0)&(ref<1)).all() or m['card_input']['cards_sha256']!=c['cards_sha']
        or any(labels[r['gold']]!=r['intent'] for r in rows)):raise ValueError('invalid full view')
    # Monitoring uses source TRAIN calibration groups, disjoint from policy updates.
    cal={x['id']:x for x in json.loads(pinned('calibration.json').read_bytes())}
    if 'reserved-reference.json' in m['files']:
        reserved = json.loads(pinned('reserved-reference.json').read_bytes())
        reference_rows = [item['row'] for item in reserved]
        baseline = np.asarray([item['probabilities'] for item in reserved], dtype=np.float32)
        ids = [row['id'] for row in reference_rows]
        if (len(ids) != len(cal) or set(ids) != set(cal)
                or baseline.shape != (len(ids), len(labels))
                or not ((baseline > 0) & (baseline < 1)).all()
                or any(row['synthetic'] or any(row[k] != cal[row['id']][k]
                    for k in ('intent', 'audio_sha256')) for row in reference_rows)):
            raise ValueError('invalid reserved TRAIN reference')
    else:
        prior=Path(c['panel'])
        for k,v in c['panel_pins'].items():
            if file_hash(prior/k)!=v:raise ValueError('prior panel differs')
        meta=json.loads((prior/'panel.json').read_bytes())
        if meta['source_policy']!=m['source_policy'] or meta['labels']!=labels:raise ValueError('reference mismatch')
        reference_rows = meta['rows']
        with np.load(prior/'panel.npz',allow_pickle=False) as f:
            baseline = f['baseline']
    groups={r['group'] for r in rows}; hashes={r['audio_sha256'] for r in rows}
    keep=[(i,r) for i,r in enumerate(reference_rows) if r['id'] in cal and r['audio_sha256']==cal[r['id']]['audio_sha256'] and r['audio_sha256'] not in hashes and cal[r['id']]['source_group'] not in groups]
    if len(keep)<c['validation_queries']:raise ValueError('insufficient reserved validation')
    val=baseline[[i for i,_ in keep]]
    training_ids={r['id'] for r in rows}
    if len(training_ids)!=n or any(r['id'] in training_ids for _,r in keep):raise ValueError('overlap')
    rows.extend(dict(r,group=cal[r['id']]['source_group'],gold=labels.index(r['intent'])) for _,r in keep)
    commit_json(root/'panel.json',dict(rows=rows,hold_offset=n,labels=labels,source_policy=m['source_policy']))
    commit_file(root/'panel.npz',lambda f:np.savez(f,ids=[r['id'] for r in rows],groups=[r['group'] for r in rows],gold=[r['gold'] for r in rows],baseline=np.vstack([ref,val])))
    if bucketed:
        return {k:file_hash(root/k) for k in ('panel.json','panel.npz')}
    steps=math.ceil(n/(c['width']*c['episodes_per_rank']))
    if steps!=c['steps']:raise ValueError('formal schedule differs from complete population')
    return {k:file_hash(root/k) for k in ('panel.json','panel.npz')}
