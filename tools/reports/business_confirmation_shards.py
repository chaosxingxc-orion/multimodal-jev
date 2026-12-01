"""Reassemble independently verified source confirmation blocks after the training device exits."""
import json

import numpy as np
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_file, commit_json


def collect(cfg, root, lane, fetch):
    task=cfg['fold_tasks'][lane]
    arm,fold=task['arm'],task['fold']
    key=f'{arm}_{fold}'
    dest=root/f'probe-{lane}'
    def read(name):
        fetch(f'probe-{lane}/{name}')
        return json.loads((dest/name).read_bytes())
    trained=read(key+'.json')
    fetch(f'probe-{lane}/{key}.pt')
    weight=file_hash(dest/(key+'.pt'))
    binding=dict(run=file_hash(root/'run.json'),source=file_hash(root/'source.tgz'),arm=arm,
                 panel=file_hash(root/'panel.npz'),metadata=file_hash(root/'panel.json'))
    if trained['binding']!=binding or trained['weights']!=weight:raise ValueError('training producer mismatch')
    hold=json.loads((root/'panel.json').read_bytes())['hold_offset']
    with np.load(root/'panel.npz',allow_pickle=False) as f: ref=f['baseline'][hold:]
    scores=np.empty_like(ref)
    parity={};examples=None;peak=0;devices=set()
    for shard in range(cfg['confirmation_shards']):
        proof=read(f'{key}-shard-{shard}.json')
        if (proof['binding']!=binding or proof['weights']!=weight or proof['shard']!=shard or
                set(proof['parity'])!={'initial',key} or proof['peak_bytes']<=0):
            raise ValueError('different confirmation checkpoint or partition')
        if examples is None:examples=proof['parity_examples']
        if examples!=proof['parity_examples']:raise ValueError('different parity examples')
        for k,v in proof['parity'].items():
            if not np.isfinite(v) or not 0<=v<=cfg['projection_parity']:raise ValueError('native parity failure')
            parity[k]=max(v,parity.get(k,0))
        peak=max(peak,proof['peak_bytes']);devices.add(proof['device'])
        width=cfg['eval_block']
        for first in range(shard*width,len(ref),cfg['confirmation_shards']*width):
            last=min(len(ref),first+width)
            stem=f'{key}-confirm-{hold+first}'
            block=read(stem+'.json')
            fetch(f'probe-{lane}/{stem}.npy')
            if block!=dict(binding=binding,weights=weight,start=hold+first,stop=hold+last,
                           sha256=file_hash(dest/(stem+'.npy'))):raise ValueError('changed confirmation block')
            p=np.load(dest/(stem+'.npy'),allow_pickle=False)
            if p.shape!=scores[first:last].shape or p.dtype!=ref.dtype or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
                raise ValueError('invalid probability block')
            scores[first:last]=p
    if len(devices)!=1:raise ValueError('inconsistent confirmation hardware')
    state=torch.load(dest/(key+'.pt'),weights_only=True,map_location='cpu')
    commit_file(dest/'weights.pt',lambda f:torch.save({key:state},f))
    commit_file(dest/'predictions.npz',lambda f:np.savez(f,baseline=ref,**{key:scores}))
    parent=json.loads((root/'panel.json').read_bytes())['source_policy']
    commit_json(dest/'fit.json',dict(device=devices.pop(),peak_bytes=peak,paired_parity=parity,parity_examples=examples,
                replay_max=max(parity.values()),initial_head=parent,trace={key:trained['trace']},
                weights=file_hash(dest/'weights.pt'),predictions=file_hash(dest/'predictions.npz')))
