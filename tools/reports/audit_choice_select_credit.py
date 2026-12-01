"""Audit a completed Stage2 TRAIN target package in output space; no model/inference."""
import argparse
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path

import torch


def read(path, digest=None):
    data = path.read_bytes()
    if digest and hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'content mismatch: {path.name}')
    return data


def tail(x, alpha):
    # Exact empirical upper expected shortfall, including fractional ties/cutoff mass.
    t = x.sort().values[math.ceil(alpha * len(x)) - 1]
    return t, t + (x - t).relu().mean() / (1 - alpha)


def summarize(x, alpha):
    t, es = tail(x, alpha)
    return dict(mean=x.mean().item(), quantile=t.item(), expected_shortfall=es.item())


def run(package, alpha):
    root = package/'targets'
    receipt = json.loads(read(package/'actor/ops/tpo-collected.json'))
    if not receipt['passed']:
        raise ValueError('unaudited actor')
    digest = receipt['binding']['target_sha']
    m = json.loads(read(root/'MANIFEST.json', digest))
    def data(name):
        return read(root/name, m['files'][name])
    p = torch.load(io.BytesIO(data('reference.pt')), weights_only=True, map_location='cpu').double()
    t = torch.load(io.BytesIO(data('targets.pt')), weights_only=True, map_location='cpu')
    if t.shape != (1,*p.shape): raise ValueError('one ordinary target per recording required')
    q = t[0].sigmoid().double()  # match actor fp32 sigmoid for strict tie gate
    rows = json.loads(data('rows.json'))
    labels = m['candidate_ids']
    ordered = sorted(rows.values(), key=lambda row:row['index'])
    if [v['index'] for v in ordered]!=list(range(len(p))) or len(labels)!=p.shape[1]:
        raise ValueError('invalid TRAIN axes')
    ix=torch.arange(len(p)); gold=torch.tensor([v['gold'] for v in ordered])
    mask=torch.arange(len(labels))[None,:]==gold[:,None]
    def gap(a):
        return a[ix,gold]-a.masked_fill(mask,-1).amax(1)
    gp,gq=gap(p),gap(q)
    d=q-p
    ordinary=dict(rows=len(p), cards=len(labels), gold_up=int((d[mask]>0).sum()),
                  gold_equal=int((d[mask]==0).sum()), gold_down=int((d[mask]<0).sum()),
                  negatives_up=int((d[~mask]>0).sum()), negative_count=int((~mask).sum()),
                  ref_non_strict=int((gp<=0).sum()), target_non_strict=int((gq<=0).sum()),
                  ref_non_strict_still_non_strict=int(((gp<=0)&(gq<=0)).sum()),
                  gap_increased=int((gq>gp).sum()))
    edges=defaultdict(list); totals=defaultdict(int)
    for uid,links in json.loads(data('select-pairs.json'))['anchors'].items():
        for link in links:
            for s,a,b in zip(link['supervision'],link['anchor_reference'],link['reference'],strict=True):
                if s['relation']!='equivalent' or not s['member']: continue
                cell=link['cell'];totals[cell]+=1
                if link['id'] not in rows: continue
                i,j,k=rows[uid]['index'],rows[link['id']]['index'],s['column']
                if gold[i]!=k or gold[j]!=k or p[i,k]!=a or p[j,k]!=b:raise ValueError('pair identity differs')
                edges[cell].append([a,b,q[i,k].item(),q[j,k].item()])
    cells={}
    for cell,total in totals.items():
        if not edges[cell]:
            cells[cell]=dict(all_edges=total,both_in_view=0);continue
        a,b,c,d=torch.tensor(edges[cell],dtype=torch.float64).T
        old,new=(a-b).abs(),(c-d).abs()
        cells[cell]=dict(all_edges=total,both_in_view=len(a),wider=int((new>old).sum()),
            weak_down=int((torch.minimum(c,d)<torch.minimum(a,b)).sum()),
            old=summarize(old,alpha),ordinary_target=summarize(new,alpha))
    # A differentiable point of the three proposed risks; compare autograd with central differences.
    z=torch.tensor([.3,-.2,.1,-.55],dtype=torch.float64,requires_grad=True)
    def risks(z):
        p=z.sigmoid(); m=p[0]-p[1:3].max(); edge=(p[0]-p[3]).abs()
        return torch.stack(((.1-m).relu(),(1-torch.minimum(p[0],p[3])).square(),(edge-.05).relu()/.1))
    eps=1e-6
    numerical=torch.stack([(risks(z+eps*e)-risks(z-eps*e))/(2*eps) for e in torch.eye(len(z),dtype=z.dtype)],dim=1)
    error=(torch.autograd.functional.jacobian(risks,z)-numerical).abs().max().item()
    if error>1e-7:raise ValueError('gradient mismatch')
    return dict(schema='jev-choice-select-train-diagnosis-v1',target_sha256=digest,tail_level=alpha,
                ordinary=ordinary,positive_directed_edges=cells,gradient_check_max_abs=error)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('package',type=Path);ap.add_argument('output',type=Path);ap.add_argument('--tail-level',required=True,type=float)
    args=ap.parse_args()
    if not 0<args.tail_level<1:ap.error('tail-level must be interior')
    args.output.write_text(json.dumps(run(args.package,args.tail_level),indent=2,allow_nan=False)+'\n')
