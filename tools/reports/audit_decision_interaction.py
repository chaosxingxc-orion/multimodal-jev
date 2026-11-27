"""Measure which full-menu constraints a pair-only free-output repair preserves on TRAIN."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.decision_interaction import interaction_target
from multimodal_jev.local_config import load_config
from tools.reports.decision_source_evidence import checked, read


def audit(c):
    pool=Path(c['pool']);m=read(checked(pool/'MANIFEST.json',c['pool_sha256']))
    root=Path(c['output']);summary=read(root/'summary.json')
    if summary['pool_manifest']!=c['pool_sha256'] or summary['panels']!=[c['development_sha256'],c['independent_sha256']]:
        raise ValueError('counterevidence identity differs')
    with checked(root/'source-pairs.jsonl',summary['source_pairs_sha256']).open() as f:
        rows=[v for l in f if (v:=json.loads(l))['mutual_negative'] is not None]
    meta=read(checked(pool/'rows.json',m['files']['rows.json']))
    ref=torch.load(checked(pool/'reference.pt',m['files']['reference.pt']),weights_only=True).double().logit().numpy()
    a=np.array([meta[r['anchor']]['index'] for r in rows]);b=np.array([meta[r['mutual_negative']]['index'] for r in rows])
    x,y=ref[a],ref[b];g=np.array([meta[r['anchor']]['gold'] for r in rows]);j=np.array([meta[r['mutual_negative']]['gold'] for r in rows])
    train=Path(c['independent_root'])/'package/entry';plan=read(checked(train/'optimizer-buckets.json',c['independent_sha256']))
    cfg=read(checked(train/'targets/MANIFEST.json',plan['target_sha']))['decision_reward'];marg=cfg['margin'];eps=cfg['roundoff']
    xx,yy,t=interaction_target(x,y,g,j,marg,eps)
    i=np.arange(len(rows))
    if not ((x[i,g]<x[i,j]).all() and (y[i,j]<y[i,g]).all()):raise ValueError('not reciprocal')
    if not (np.allclose((xx-x).sum(1),0,rtol=0,atol=eps) and np.allclose((yy-y).sum(1),0,rtol=0,atol=eps) and
            np.allclose((xx-x)+(yy-y),0,rtol=0,atol=eps)):raise ValueError('row or column drift')
    def full(z,g):
        p=expit(z);right=p[i,g];p[i,g]=-np.inf;return right-p.max(1)
    dx,dy=full(xx,g),full(yy,j);rank=np.array([r['rank'] for r in rows])
    if not ((expit(xx[i,g])-expit(xx[i,j])>=marg-eps).all() and (expit(yy[i,j])-expit(yy[i,g])>=marg-eps).all()):
        raise ValueError('binary repair failed')
    result={}
    for k,s in [('all',np.ones(len(rows),dtype=bool)),('rank2',rank==2),('rank3',rank==3),('rank4plus',rank>=4)]:
        result[k]=dict(anchor_rows=int(s.sum()),distinct_negative_audio=len(set(b[s].tolist())),
                      strict_anchor=int((dx[s]>eps).sum()),strict_both=int(((dx[s]>eps)&(dy[s]>eps)).sum()),
                      full_margin_anchor=int((dx[s]>=marg-eps).sum()),both_full_margin=int(((dx[s]>=marg-eps)&(dy[s]>=marg-eps)).sum()),
                      shift_median=float(np.median(t[s])),shift_max=float(t[s].max()))
    return dict(pair_sha=summary['source_pairs_sha256'],margin=marg,epsilon=eps,free_output_only=True,
                joint_target_compiled=False,pair_counts=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('config');ap.add_argument('local');a=ap.parse_args()
    c,_=load_config(a.config,a.local);torch.set_num_threads(c['cpu_threads'])
    print(json.dumps(audit(c),indent=2,allow_nan=False))
