"""Compute source-objective exposure and two exact actor-output derivatives over a whole epoch."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import expit

from multimodal_jev.local_config import load_config
from tools.reports.decision_source_evidence import checked, read


def fixed_schedule_weights(batches, index):
    count=len(index)
    if set(index.values())!=set(range(count)):raise ValueError('invalid row indices')
    weights=np.zeros(count); occurrences=np.zeros(count,dtype=int); bucket=np.full(count,-1,dtype=int)
    for b in batches:
        if any(s['weight']!=int(not s['padding']) for s in b['slots']):raise ValueError('unexpected sample weight')
        ids=np.array([index[s['id']] for s in b['slots'] if not s['padding']],dtype=int)
        if not len(ids)==b['real']>0:raise ValueError('wrong batch denominator')
        np.add.at(occurrences,ids,1);np.add.at(weights,ids,1/(len(batches)*len(ids)));bucket[ids]=b['bucket']
    if not np.all(occurrences==1) or not np.isclose(weights.sum(),1):raise ValueError('epoch is not one pass')
    return weights,bucket


def derivatives(z,t,g,spec):
    """Derivatives w.r.t. a single common bias and a positive rescale, at a=1,b=0."""
    p=z.sigmoid();q=t.sigmoid();i=torch.arange(len(g));k=p.shape[1]
    j=p.scatter(1,g[:,None],-torch.inf).argmax(1);pg=p[i,g];pj=p[i,j]
    if not (q[i,g]>q.scatter(1,g[:,None],-torch.inf).max(1).values).all():
        raise ValueError('target gate not fully open')
    dpg=pg*(1-pg);dpj=pj*(1-pj)
    if (pg-pj==spec['margin']).any():raise ValueError('nondifferentiable hinge boundary requires one-sided report')
    w=(pg-pj<spec['margin']).to(p.dtype)*spec['weight']
    db=(p-q).sum(1)/k+w*(dpj-dpg)
    da=((p-q)*z).sum(1)/k+w*(dpj*z[i,j]-dpg*z[i,g])
    return db.numpy(),da.numpy()


def bias_only_control(z, target, gold, weights, margin, hinge_weight):
    """Exact positive/negative members stay in original order under a common logit offset.

    Find the sole stationary point of the weighted Bernoulli KL restricted to
    this line. The hinge is included in reported losses, not in the fitting rule.
    """
    n,k=z.shape
    if not (target.shape==z.shape and np.isfinite(z).all() and ((target>0)&(target<1)).all()
            and weights.shape==(n,) and (weights>0).all() and np.isclose(weights.sum(),1)):
        raise ValueError('invalid population objective')
    tau=weights@target.mean(1)
    center=np.log(tau/(1-tau))
    a,b=center-z.max(),center-z.min()
    def score(offset):
        return weights@(expit(z+offset).mean(1)-target.mean(1))
    shift=brentq(score,a-1.,b+1.)
    rivals=z.copy();rivals[np.arange(n),gold]=-np.inf
    zp=z[np.arange(n),gold]; zn=rivals.max(1)
    entropy=(target*np.log(target)+(1-target)*np.log1p(-target)).mean(1)
    def loss(s):
        kl=float(weights@(entropy+(np.logaddexp(0,z+s)-target*(z+s)).mean(1)))
        hinge=float(weights@np.maximum(0,margin-expit(zp+s)+expit(zn+s)))*hinge_weight
        return dict(kl=kl,hinge=hinge,total=kl+hinge)
    before=loss(0.);after=loss(shift)
    if not np.array_equal(np.sign(zp-zn),np.sign((zp+shift)-(zn+shift))):
        raise ValueError('tie or order changed under FP64 control')
    return dict(fit='minimize only frozen KL over a single bias',logit_offset=shift,
                before=before,after=after,relative_total_drop=(before['total']-after['total'])/before['total'],
                strict_repairs=0,rankings_changed=0,probability_is_calibrated=False)


def audit(c):
    ep=Path(c['independent_root'])/'package/entry'; data=ep/'targets'
    plan=read(checked(ep/'optimizer-buckets.json',c['independent_sha256']))
    manifest=read(checked(data/'MANIFEST.json',plan['target_sha']))
    rows=read(checked(data/'rows.json',manifest['files']['rows.json']))
    prob=torch.load(checked(data/'reference.pt',manifest['files']['reference.pt']),weights_only=True).double()
    targ=torch.load(checked(data/'targets.pt',manifest['files']['targets.pt']),weights_only=True)
    if (plan['epochs']!=1 or len(targ)!=1 or manifest['decision_reward']['kind']!='reference_minimal_margin_v1'
            or manifest.get('frozen_probability') or not torch.isfinite(prob.logit()).all()
            or any(b['epoch']!=0 for b in plan['updates'])):raise ValueError('unexpected policy or schedule')
    ordered=sorted(rows.values(),key=lambda r:r['index'])
    if prob.shape!=targ[0].shape or prob.shape!=(len(ordered),len(manifest['candidate_ids'])):raise ValueError('invalid population')
    index={u:r['index'] for u,r in rows.items()}
    w,buckets=fixed_schedule_weights(plan['updates'],index)
    gold=torch.tensor([v['gold'] for v in ordered]);gprob=prob.gather(1,gold[:,None])
    rival=prob.scatter(1,gold[:,None],-torch.inf).max(1).values; old=gprob.flatten()-rival
    rank=(1+(prob>gprob).sum(1)+((prob==gprob)&(torch.arange(prob.shape[1])<gold[:,None])).sum(1)).numpy()
    db,da=derivatives(prob.logit(),targ[0].double(),gold,manifest['probability_gap'])
    gap=old.numpy()
    masks={'strict_wrong':gap<0,'tie':gap==0,'strict_right':gap>0,'rank4plus_wrong':(rank>=4)&(gap<0),
           'replay':np.array([v['stratum']=='replay' for v in ordered])}
    def stats(weight):
        return dict(common_bias_grad=float(weight@db),scale_grad=float(weight@da),
                    proportions={k:float(weight@v) for k,v in masks.items()})
    pop=stats(np.full(len(w),1/len(w))); epoch=stats(w)
    bs=[]
    for b in plan['updates']:
        ix=[index[s['id']] for s in b['slots'] if not s['padding']]
        bs.append(dict(n=len(ix),bias=float(db[ix].mean()),scale=float(da[ix].mean())))
    cohorts={}
    for key,mask in masks.items():
        cohorts[key]=dict(n=int(mask.sum()),total_exposure=float(w[mask].sum()),
                          mean_bias_grad=float(db[mask].mean()),mean_scale_grad=float(da[mask].mean()))
    windows={}
    for kind in ('finite','independent'):
        ids=[index[s['id']] for j in plan[kind] for s in plan['updates'][j]['slots'] if not s['padding']]
        ws=np.zeros(len(w));ws[ids]=1/len(ids)
        windows[kind]=dict(rows=len(ids),bucket_ids=[plan['updates'][i]['bucket'] for i in plan[kind]],
                           plan_positions_zero_based=plan[kind],**stats(ws))
    return dict(plan_sha256=c['independent_sha256'],target_sha256=plan['target_sha'],recordings=len(rows),batches=len(bs),
                rows_equal=pop,step_means_at_fixed_policy=epoch,
                increasing_bias_lowers_loss_in_batches=sum(v['bias']<0 for v in bs),
                decreasing_bias_lowers_loss_in_batches=sum(v['bias']>0 for v in bs),
                bucket_mass={str(b):dict(rows=int((buckets==b).sum()),updates=int(sum(v['bucket']==b for v in plan['updates'])),
                     row_share=float((buckets==b).mean()),step_share=float(w[buckets==b].sum())) for b in np.unique(buckets)},
                strata=cohorts,windows=windows,
                bias_only_control=bias_only_control(prob.logit().numpy(),targ[0].double().sigmoid().numpy(),
                     gold.numpy(),w,manifest['probability_gap']['margin'],manifest['probability_gap']['weight']),
                interpretation='at the frozen reference, not gradients at later parameters or AdamW displacements')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source',type=Path);a.add_argument('local',type=Path)
    v=a.parse_args();c,_=load_config(v.source,v.local);torch.set_num_threads(c['cpu_threads'])
    print(json.dumps(audit(c),indent=2,allow_nan=False))
