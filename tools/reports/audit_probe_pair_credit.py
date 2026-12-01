"""Measure which directed training cells receive direct loss credit, on frozen TRAIN only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_config import load_config
from tools.reports.business_routing_batch import macro
from tools.reports.business_routing_panel import business_config
from multimodal_jev.paired_routing_reward import episode_objective


def audit(c):
    root=Path(c['output'])
    pin=file_hash(root/'panel.npz')
    if pin!=json.loads((root/'prepare.json').read_bytes())['files']['panel.npz']:
        raise ValueError('unexpected training panel')
    torch.set_num_threads(c['threads'])
    fold,=c['rounds']
    offset=json.loads((root/'panel.json').read_bytes())['hold_offset']
    with np.load(root/'panel.npz',allow_pickle=False) as f:
        data={k:f[k] for k in ('hard_'+str(fold),'equity_'+str(fold),'replay_'+str(fold))}
        y=f['gold'][:offset]
        p=f['baseline'][:offset]
    counts={arm:dict(episodes=0) for arm in c['arms']}
    for step in range(c['steps']):
        h,e,u=macro(data,c,fold,step)
        if h.min()<0 or h.max()>=offset or u.min()<0 or u.max()>=offset:
            raise ValueError('training index outside verified TRAIN rows')
        base=torch.tensor(p[h],dtype=torch.float64)
        # Untied role occurrences isolate direct credit; do not count another
        # role's gradient or a shared-weight update as reverse-partner credit.
        z=base.logit().requires_grad_()
        replay=torch.tensor(p[u],dtype=torch.float64).logit().requires_grad_()
        labels=torch.as_tensor(y[h]); iy=torch.arange(len(h)); a,b=labels[:,0],labels[:,1]
        if a.eq(b).any() or not torch.equal(base[:,0].argmax(1),b):
            raise ValueError('expected true A and strongest wrong B on every anchor')
        for arm in counts:
            loss,_=episode_objective(z,labels,base,torch.as_tensor(e),replay,torch.as_tensor(y[u]),c,arm)
            # Hold all other roles fixed; replace the reverse member scores and
            # their reference consistently. Controls whether this role enters loss.
            with torch.no_grad():
                swapped=z.detach().clone()
                swapped[:,1]=-swapped[:,1]
                reference=base.clone()
                reference[:,1]=swapped[:,1].sigmoid()
                changed,_=episode_objective(swapped,labels,reference,torch.as_tensor(e),replay,
                                            torch.as_tensor(y[u]),c,arm)
                cost_delta=abs((loss-changed).item())
            grad,=torch.autograd.grad(loss,z)
            dp=-base*(1-base)*grad
            aa,ab,ba,bb=dp[iy,0,a],dp[iy,0,b],dp[iy,1,a],dp[iy,1,b]
            out=counts[arm];out['episodes']+=len(h)
            out['reverse_score_replace_loss_max']=max(out.get('reverse_score_replace_loss_max',0.),cost_delta)
            for key,test in [('anchor_true_up',aa>0),('anchor_rival_down',ab<0),
                             ('reverse_true_up',bb>0),('reverse_cross_down',ba<0),
                             ('reverse_any_direct_credit',(grad[:,1]!=0).any(1)),
                             ('anchor_gap_up',aa>ab),('reverse_gap_up',bb>ba),
                             ('column_A_gap_up',aa>ba),('column_B_gap_up',bb>ab)]:
                out[key]=out.get(key,0)+int(test.sum())
    return dict(panel_sha256=pin,fold=fold,macros=c['steps'],arms=counts,
                unit='TRAIN episode role; first-order independent probability changes at frozen Stage1')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','local','output'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cfg,_=load_config(args.config,args.local)
    args.output.write_text(json.dumps(audit(business_config(cfg)),indent=2)+'\n')
