"""Check which same-card TRAIN constraints a row-only policy target already solves."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.decision_interaction import close_membership_edges
from multimodal_jev.decision_policy_reward import reference_margin_target
from multimodal_jev.local_config import load_config
from tools.reports.decision_source_evidence import checked, read


def audit(c):
    pool=Path(c['pool']);pm=read(checked(pool/'MANIFEST.json',c['pool_sha256']))
    entry=Path(c['independent_root'])/'package/entry'
    plan=read(checked(entry/'optimizer-buckets.json',c['independent_sha256']))
    root=entry/'targets';m=read(checked(root/'MANIFEST.json',plan['target_sha']))
    full=read(checked(pool/'rows.json',pm['files']['rows.json']))
    if pm['candidate_ids']!=m['candidate_ids'] or m['pool_manifest_sha256']!=c['pool_sha256']:
        raise ValueError('target lineage differs')
    pairs=Path(c['output']);summary=read(pairs/'summary.json')
    if summary['pool_manifest']!=c['pool_sha256'] or summary['panels']!=[c['development_sha256'],c['independent_sha256']]:
        raise ValueError('pair root differs')
    with checked(pairs/'source-pairs.jsonl',summary['source_pairs_sha256']).open() as f:records=[json.loads(l) for l in f]
    names=sorted({u for r in records for u in [r['anchor'],r['mutual_negative'],r['negative'],r['replica']] if u is not None})
    index={u:i for i,u in enumerate(names)}
    ref=torch.load(checked(pool/'reference.pt',pm['files']['reference.pt']),map_location='cpu',weights_only=True)
    p=ref[[full[u]['index'] for u in names]]
    g=np.array([full[u]['gold'] for u in names])
    spec=m['decision_reward'];margin,eps=spec['margin'],spec['roundoff']
    baseline=reference_margin_target(p,torch.tensor(g),margin,spec['interior_epsilon'])
    previous=read(checked(root/'rows.json',m['files']['rows.json']))
    frozen=torch.load(checked(root/'targets.pt',m['files']['targets.pt']),weights_only=True)[0]
    shared=[u for u in names if u in previous]
    if not torch.equal(baseline[[index[u] for u in shared]],frozen[[previous[u]['index'] for u in shared]]):
        raise ValueError('projection differs from the sealed v3/v4 targets')
    q=baseline.sigmoid().double().numpy();raw=p.double().numpy()
    populations={};allpr=[];allnr=[]
    for kind in ['negative','mutual_negative']:
        buf=[r for r in records if r[kind] is not None]
        pos=np.array([index[r['anchor']] for r in buf]);neg=np.array([index[r[kind]] for r in buf])
        if any(full[r['anchor']]['competitor']!=full[r[kind]]['gold'] for r in buf):
            raise ValueError('negative outside named confusion')
        # x_g against y_g and y_r against x_r, with the same true-negative polarity.
        pr=np.column_stack([pos,neg]);nr=np.column_stack([neg,pos])
        populations[kind]=(pr,nr,np.array([r['rank'] for r in buf]))
        allpr.extend(pr.ravel());allnr.extend(nr.ravel())
    pr,nr=np.array(allpr),np.array(allnr)
    new,lower=close_membership_edges(q,g,pr,nr,margin,spec['interior_epsilon'])
    extra=np.abs(new-q).max()
    if abs(extra-lower.max())>1e-12:raise ValueError('not minimax')
    # Review the actual actor FP32 target and hinge subtraction, not only FP64 construction.
    z=torch.from_numpy(new).logit().float();tg=torch.from_numpy(g)
    for _ in range(32):
        fq=z.sigmoid()
        fc=fq[torch.arange(len(g)),tg][:,None]-fq
        wr=fc < margin;wr.scatter_(1,tg[:,None],False)
        h=(fq[pr,g[pr]]-fq[nr,g[pr]])<margin
        wr[nr[h],g[pr[h]]]=True
        if not wr.any():break
        z=torch.where(wr,torch.nextafter(z,torch.full_like(z,-torch.inf)),z)
    else:raise ValueError('FP32 constraints not attained')
    final=z.sigmoid().double().numpy()
    report={}
    for kind,(pr,nr,ranks) in populations.items():
        report[kind]={}
        for name,x in [('reference',raw),('row_target',q),('joint_target_fp32',final)]:
            d=x[pr,g[pr]]-x[nr,g[pr]]
            report[kind][name]={}
            for s,idx in [('all',np.ones(len(pr),bool)),('rank4plus',ranks>=4)]:
                report[kind][name][s]=dict(rows=int(idx.sum()),both_strict=int((d[idx].min(1)>eps).sum()),
                        both_margin=int((d[idx].min(1)>=margin-eps).sum()),neither_strict=int((d[idx].max(1)<=eps).sum()),
                        mean_min_gap=float(d[idx].min(1).mean()))
    return dict(pool_manifest=c['pool_sha256'],pairs_sha=summary['source_pairs_sha256'],inference_inputs_changed=False,
          selected_recordings=len(names),overlap_exact_with_saved_targets=len(shared),max_extra_change_fp64=float(extra),
          actual_max_extra_change=float(np.abs(final-q).max()),changed_rows=int((np.abs(final-q).max(1)>eps).sum()),
          changed_pairs=int((np.abs(final-q)>eps).sum()),shared_negative_reads_per_edge_max=max(Counter(zip(allnr,g[allpr])).values()),
          row_floor=float(np.min(final[np.arange(len(g)),g]-np.where(np.eye(len(pm['candidate_ids']),dtype=bool)[g],-np.inf,final).max(1))),
          populations=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('config');ap.add_argument('local');a=ap.parse_args()
    c,_=load_config(a.config,a.local);torch.set_num_threads(c['cpu_threads'])
    print(json.dumps(audit(c),indent=2,allow_nan=False))
