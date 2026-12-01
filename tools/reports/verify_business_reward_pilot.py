"""Re-score a finished CPU pilot from probabilities, review groups and audit local derivatives."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from tools.reports.pilot_stage2_business_rewards import key, load, risk


def verify(predictions, panels, report, config):
    run=load(report)
    choices=load(panels)
    assert key(choices['ids'])==run['confirmation_roster_sha']
    raw=np.load(predictions,allow_pickle=False)
    ids=list(raw['ids'])
    index={uid:i for i,uid in enumerate(ids)}
    assert len(index)==len(ids)
    truth=raw['gold']
    idx=np.array([index[u] for u in choices['choice']])
    member=np.array([index[u] for u in choices['member']])
    exact=np.array([(index[i],index[j],c) for i,j,c in choices['pairs']['exact:different/1']])
    gold=truth[idx]
    classes=sorted(set(gold))
    results={}
    flips=[]
    for name in ('baseline','joint'):
        prob=raw[name]
        assert np.isfinite(prob).all() and np.all((prob>0)&(prob<1))
        winner=prob[idx].argmax(1)
        f1=[]
        for c in classes:
            a=gold==c
            b=winner==c
            f1.append(2*np.count_nonzero(a&b)/(np.count_nonzero(a)+np.count_nonzero(b)))
        error=np.square(prob[member]-(truth[member,None]==np.arange(prob.shape[1])))
        hit=truth[member,None]==np.arange(prob.shape[1])
        i,j,c=exact.T
        assert np.array_equal(truth[i],c) and np.array_equal(truth[j],c)
        values=[np.mean(f1),(winner==gold).mean(),error[hit].mean(),error[~hit].mean(),
                np.quantile(abs(prob[i,c]-prob[j,c]),.9,method='inverted_cdf'),np.minimum(prob[i,c],prob[j,c]).mean()]
        expected=run['arms'][name]
        np.testing.assert_allclose(values,[expected['choice_f1'],expected['accuracy'],expected['positive_brier'],
            expected['negative_brier'],expected['cells']['exact:different/1']['p90'],expected['cells']['exact:different/1']['weak']],
            rtol=0,atol=1e-7)
        flips.append(winner==gold)
        results[name]=list(map(float,values))
    assign=load(config)
    assert run['config_hashes'][config.name]==hashlib.sha256(config.read_bytes()).hexdigest() and run['folds']==assign['confirmation_folds']
    rr=np.arange(len(idx))
    p0=raw['baseline'][idx]
    gap=p0[rr,gold]-np.where(np.arange(p0.shape[1])[None,:]==gold[:,None],-1,p0).max(axis=1)
    strata={}
    for name,which in [('not_strict',gap<=0),('strict_small_gap',(gap>0)&(gap<.1)),('gap_at_least_point_one',gap>=.1)]:
        strata[name]=dict(n=int(which.sum()),fixed=int((which&~flips[0]&flips[1]).sum()),
                          regressed=int((which&flips[0]&~flips[1]).sum()))
    ratio=assign['choice_relative_radius']
    hist=run['gradient_audit']
    assert len(hist)>0 and all(0<v['choice_step']<=ratio*v['select_step']+1e-6 and
        v['true_select_gradient_dot_extra']<=0 and v['select_gradient_dot_base']<0 and
        v['choice_gradient_dot_extra']<0 for v in hist)
    # Independent central differences of the revised joint example in probability coordinates.
    p=torch.tensor([.61,.72,.28,.35,.55],dtype=torch.float64,requires_grad=True)
    def terms(p):
        logits=p[:3].logit()
        loss=.35*F.softplus((.2-logits[0]+logits[1:].max())/.35)
        pp=torch.stack([p[0],p[3]])[None,:]
        tail=.5*risk(pp,torch.ones_like(pp,dtype=torch.bool),.1).sum()+5*((pp[:,0]-pp[:,1]).abs()-.1).relu().square().sum()
        member=.5*(1-p[0]).square()+.25*p[1:3].square().sum()
        boundary=risk(torch.stack([p[0],p[4]])[None,:],torch.tensor([[True,False]]),0.).sum()
        return torch.stack([loss,tail,member,boundary])
    jac=torch.autograd.functional.jacobian(terms,p)
    vectors=torch.eye(len(p),dtype=p.dtype)
    h=1e-6
    numerical=torch.stack([(terms(p+h*v)-terms(p-h*v))/(2*h) for v in vectors],dim=1)
    diff=float((jac-numerical).abs().max().detach())
    assert diff<1e-7 and all(run['gates'].values())
    return dict(by_initial_probability_gap=strata,reproduced_metrics=results,recordings=len(idx),supported_gold_classes=len(classes),exact_pairs=len(exact),
        fixed=int((~flips[0]&flips[1]).sum()),regressed=int((flips[0]&~flips[1]).sum()),
        parameter_descent_steps=len(hist),derivative_max_abs_error=diff,
        prediction_sha256=hashlib.sha256(predictions.read_bytes()).hexdigest(),
        report_sha256=hashlib.sha256(report.read_bytes()).hexdigest())


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('predictions','panels','report','config','output'):
        ap.add_argument(k,type=Path)
    a=ap.parse_args()
    a.output.write_text(json.dumps(verify(a.predictions,a.panels,a.report,a.config),indent=2,allow_nan=False)+'\n')
