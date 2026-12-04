"""Bind both text views to the complete eligible source TRAIN partition."""
import json
from pathlib import Path
import numpy as np
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.stage2_text_aux import bind_pool
from tools.reports.build_stage2_contract_select import load,pinned
from tools.reports.sample_full_menu_shots import complete


def prepare_pool(root,design,spec):
    cfg=load(Path(design['paired_design']))
    view=Path(spec['view'])
    reserved=pinned(view/'calibration.json',load(view/'MANIFEST.json')['files']['calibration.json'])
    support=load(root/'support.json')
    with np.load(root/'prior.npz',allow_pickle=False) as p:
        groups=dict(zip(p['ids'].tolist(),p['groups'].tolist(),strict=True))
    pool=bind_pool(pinned(Path(design['mining']['bank']),design['mining']['bank_sha256']),
                   pinned(Path(spec['text_examples']),design['paired_examples_sha256']),support,groups,reserved,1)
    supplement=spec['sources']['synthetic']
    rows=complete(pool,support,reserved,pinned(Path(supplement['path']),supplement['sha256']),cfg['text']['shots'])
    if any(groups[e['id']]!=e['group'] for es in rows.values() for e in es):
        raise ValueError('supplementary source group mismatch')
    for k in pool: pool[k]['examples']=rows[k]
    pins={}
    for name,value in [('paired-pool.json',pool),('paired-design.json',cfg)]:
        dest=root/name
        if dest.exists() and load(dest)!=value: raise ValueError('paired artifact changed')
        if not dest.exists(): commit_json(dest,value)
        pins[name]=file_hash(dest)
    return pins
