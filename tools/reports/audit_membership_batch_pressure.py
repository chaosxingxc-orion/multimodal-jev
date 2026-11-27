"""At the frozen parent decompose every formal batch along additive output coordinates."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from multimodal_jev.frozen_probability import reference_logits,transform
from multimodal_jev.local_config import load_config
from tools.reports.build_membership_tpo import checked,read
from tools.reports.membership_control import inputs


def audit(c):
    torch.set_num_threads(c['cpu_threads'])
    proof,entry,m,rows,(_,plan)=inputs(c);spec=m['membership_objective'];data=entry/'targets'
    ref=torch.load(checked(data/'reference.pt',m['files']['reference.pt']),weights_only=True)
    u,=torch.load(checked(data/'targets.pt',m['files']['targets.pt']),weights_only=True)
    u=u.double(); zs=reference_logits(ref,spec['scale']);q=transform(zs,spec['scale']).sigmoid()
    a=spec['scale']['a'];k=q.shape[1]
    grad=a*((q-u)/k+spec['competition_weight']*(q/q.sum(1,keepdim=True)*u.sum(1,keepdim=True)-u)*(1-q))
    ordered=sorted(rows.values(),key=lambda v:v['index']);g=torch.tensor([v['gold'] for v in ordered])
    bad=torch.tensor([v['stratum']=='rank_error' for v in ordered]);y=F.one_hot(g,k).bool()
    gold=grad[y]; rival=zs.masked_fill(y,-torch.inf).argmax(1)
    gd=gold-grad.gather(1,rival[:,None]).squeeze(1)
    weight=torch.tensor([r['population_weight'] for r in ordered],dtype=torch.float64)
    shared=grad.sum(1);v=[]; all_ids=[]
    for batch in plan['updates']:
        ix=[rows[s['id']]['index'] for s in batch['slots'] if not s['padding']]
        all_ids+=ix
        v.append(float(weight[ix]@shared[ix])*len(plan['updates'])/m['real_exposures'])
    if sorted(all_ids)!=list(range(len(rows))): raise ValueError('not a complete single exposure')
    if abs(sum(v)/len(v)-float(weight@shared/len(rows)))>1e-8: raise ValueError('batch risk composition differs')
    def signs(vals):
        return dict(negative=int((vals<0).sum()),zero=int((vals==0).sum()),positive=int((vals>0).sum()))
    return dict(endpoint=m['source_policy'],target_sha=proof['binding']['target_sha'],formal_plan_sha=proof['binding']['optimizer_sha'],
                interpretation='CPU counterfactual at one frozen policy, no simulated parameter steps. A positive common-bias derivative favors lowering every score.',
                hard_rows=int(bad.sum()),gold_only_derivative=signs(gold[bad]),gold_up_rival_down_derivative=signs(gd[bad]),
                hard_mean_gold_gradient=float(gold[bad].mean()),hard_mean_gap_coordinate_gradient=float(gd[bad].mean()),
                hard_common_gradient=float((shared[bad]*weight[bad]).sum()/weight[bad].sum()),
                view_common_gradient=float(weight@shared/len(rows)),formal_batches=len(v),batch_common_gradient_sign=signs(torch.tensor(v)),
                first_batch_common_gradient=v[0])


if __name__=='__main__':
    import json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config');p.add_argument('local');s=p.parse_args()
    print(json.dumps(audit(load_config(s.config,s.local)[0]),indent=2,allow_nan=False))
