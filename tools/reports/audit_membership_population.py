"""Compare the inverse-inclusion estimator with the known entire TRAIN population at Stage1."""
import argparse
import json
from pathlib import Path
import torch
from multimodal_jev.context_tpo_membership import losses, targets
from multimodal_jev.frozen_probability import reference_logits, transform
from tools.reports.build_membership_tpo import checked, read


def audit(pool,view,view_sha,plan_file,plan_sha):
    m=read(checked(view/'MANIFEST.json',view_sha))
    base=read(checked(pool/'MANIFEST.json',m['pool_manifest_sha256']))
    schedule=read(checked(plan_file,plan_sha))
    if schedule['target_sha']!=view_sha or m['source_policy']!=base['source_policy']:
        raise ValueError('mixed policies or views')
    population=read(checked(pool/'rows.json',base['files']['rows.json']))
    prob=torch.load(checked(pool/'reference.pt',base['files']['reference.pt']),weights_only=True,map_location='cpu')
    rows=read(checked(view/'rows.json',m['files']['rows.json']))
    selected=sorted(rows,key=lambda k:rows[k]['index'])
    pop=sorted(population,key=lambda k:population[k]['index'])
    ix=torch.tensor([population[k]['index'] for k in selected])
    gold=torch.tensor([population[k]['gold'] for k in pop])
    y=torch.nn.functional.one_hot(gold,prob.shape[1]).bool()
    spec=m['membership_objective']
    z=reference_logits(prob,spec['scale']).float()
    q=transform(z,spec['scale']).sigmoid()
    u=targets(prob,gold,spec)
    if not torch.equal(u[ix],torch.load(checked(view/'targets.pt',m['files']['targets.pt']),weights_only=True)[0]):
        raise ValueError('reconstruction of source targets differs')
    a,b=losses(z,u,spec)
    metrics=dict(member=a,contest=b,loss=a+spec['competition_weight']*b,positive_brier=(1-q[y]).square(),
                 negative_brier=q.masked_select(~y).reshape(len(y),-1).square().mean(-1),
                 top1=(prob.argmax(-1)==gold).float())
    w=torch.tensor([rows[k]['population_weight'] for k in selected],dtype=torch.float64)
    recovered=torch.zeros_like(w); rank_batches=schedule['updates']
    for batch in rank_batches:
        ids=[rows[s['id']]['index'] for s in batch['slots'] if not s['padding']]
        if len(set(ids))!=len(ids) or len(ids)!=batch['real']:
            raise ValueError('invalid batch')
        recovered[ids]+=w[ids]*(batch['real']*len(rank_batches)/len(w))/(batch['real']*len(rank_batches))
    if not torch.allclose(w/len(w),recovered,rtol=1e-10,atol=1e-14):
        raise ValueError('formal bucket gradient mass differs from sampling design')
    return dict(target_sha256=view_sha,plan_sha256=plan_sha,recordings=len(pop),selected=len(w),formal_batches=len(rank_batches),
                sampling_effective_size=float(w.sum().square()/w.square().sum()),
                metrics={k:dict(full=float(v.double().mean()),unweighted=float(v[ix].double().mean()),
                                corrected=float(recovered@v[ix].double())) for k,v in metrics.items()},
                scope='frozen Stage1 / source population only; no model call, no estimate of training outcome')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pool','view','view_sha','plan','plan_sha'):
        p.add_argument(k,type=str if k.endswith('sha') else Path)
    p.add_argument('--threads',type=int,required=True)
    v=p.parse_args();torch.set_num_threads(v.threads)
    print(json.dumps(audit(v.pool,v.view,v.view_sha,v.plan,v.plan_sha),indent=2,allow_nan=False))
