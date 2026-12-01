"""Audit the published episode population against the original score blocks and clean TRAIN."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_config import load_config
from tools.reports.build_business_trainview import checked
from tools.reports.audit_card_scoring_benchmark import validate_block
from tools.reports.card_scoring_multihost import block_tasks


def verify(c, workers):
    output=Path(c['output'])
    manifest=json.loads((output/'manifest.json').read_bytes())
    for name, expected in manifest['files'].items():
        if file_hash(output/name)!=expected: raise ValueError('published view changed')
    full=json.loads(checked(c['full']).read_bytes())
    audit=json.loads(checked(c['score']).read_bytes())
    root=Path(c['full']['path']).parents[1]
    spec=json.loads((root/'entry/score.json').read_bytes())['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    meta=[json.loads(s) for s in (output/'audio-index.jsonl').read_bytes().splitlines()]
    rows=[json.loads(s) for s in (output/'episodes.jsonl').read_bytes().splitlines()]
    ids={v['id']:i for i,v in enumerate(meta)}
    with np.load(output/'reference.npz',allow_pickle=False) as f:
        p,y=f['frozen_probability'],f['gold']
        if list(f['ids'])!=list(ids) or list(f['labels'])!=full['labels']: raise ValueError('wrong order')
    selected=[t for t in block_tasks(root,spec,full,audit) if any(u in ids for u in t[3])]
    def one(job):
        if file_hash(job[1])!=job[0]: raise ValueError('score block changed')
        v=validate_block(job[1:])
        seen=set()
        for uid, prob in zip(job[3],v,strict=True):
            if uid not in ids: continue
            if not np.array_equal(np.asarray(prob,dtype=p.dtype),p[ids[uid]]):
                raise ValueError('source and published reference disagree')
            seen.add(uid)
        return seen
    with ThreadPoolExecutor(max_workers=workers) as pool:
        seen=set().union(*pool.map(one,selected))
    if seen!=set(ids): raise ValueError('missing source predictions')
    menu=np.arange(p.shape[1])
    with np.load(checked(c['factors']),allow_pickle=False) as f:
        eq=[set(map(tuple,f[f'pair_exact:different/{s}'].tolist())) for s in (0,1)]
    examples=set()
    for fold in c['folds']:
        units=[v for v in rows if v['fold']==fold]
        hard=[v for v in units if v['role']=='hard']; simple=[v for v in units if v['role']=='uniform']
        if (len(set(v['anchor'] for v in hard))!=c['hard_per_fold'] or len(hard)!=c['hard_per_fold']
                or len(simple)!=c['representative_per_fold'] or len(hard)+len(simple)!=len(units)):
            raise ValueError('wrong quota')
        for v in units:
            kinds=[v['anchor']]
            if v['role']=='hard':
                u,w,k,s=v['equivalent']; left,right=(meta[ids[t]]['source_index'] for t in (u,w))
                if (left,right,k) not in eq[s]: raise ValueError('speaker/meaning pair not verified')
                kinds.extend([v['reverse'],v['guard'],u,w])
                a,b,g=[ids[t] for t in kinds[:3]]
                neg=menu!=y[a]
                if (p[a,y[a]]>=p[a,neg].max() or np.where(neg,p[a],-1).argmax()!=y[b]
                        or v['cards']!=[y[a],y[b]] or not 0<v['partner_q']<=1):
                    raise ValueError('invalid reversal or partner')
                delta=p[g,y[g]]-p[g,menu!=y[g]].max()
                if not 0<delta<=c['guard_margin'] or meta[a]['group']==meta[b]['group']: raise ValueError('invalid guard or partner group')
            if any(meta[ids[t]]['fold']!=fold for t in kinds): raise ValueError('cross-fold unit')
            examples.update(kinds)
    if examples!=set(ids): raise ValueError('unreferenced or missing recording')
    return dict(manifest=file_hash(output/'manifest.json'),recordings=len(seen),episodes=len(rows),
                original_blocks=len(selected),checked_menu_entries=int(p.size),max_reference_difference=0.,
                source_policy=audit['policy_id'],npu_executed=False,passed=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('config','local','options','output'): cli.add_argument(k,type=Path)
    a=cli.parse_args()
    cfg,_=load_config(a.config,a.local)
    result=verify(cfg,json.loads(a.options.read_bytes())['io_workers'])
    a.output.write_text(json.dumps(result,indent=2)+'\n')
