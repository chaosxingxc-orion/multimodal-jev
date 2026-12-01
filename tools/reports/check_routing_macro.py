"""Compare the actual sparse macro loss and gradients with the dense menu on every TRAIN update."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_config import load_config
from multimodal_jev.paired_routing_reward import episode_objective
from tools.reports.business_routing_batch import macro,objective,selected_cells
from tools.reports.business_routing_panel import business_config


def audit(c):
    torch.set_num_threads(c['threads'])
    panel=Path(c['output'])/'panel.npz'
    with np.load(panel,allow_pickle=False) as f:
        data={k:f[k] for k in f.files if not k.startswith('confirm_')}
    worst_value=worst_grad=0.
    counts={}
    # A nonzero, deterministic finite movement exercises guards away from their zero-loss kink.
    for r in c['rounds']:
        exposure=[]
        for step in range(c['steps']):
            h,e,u=macro(data,c,r,step)
            keys=selected_cells(data,h,e,u)
            rows=list(dict.fromkeys(i for i,j in keys)); idx={i:n for n,i in enumerate(rows)}
            ih=torch.tensor([[idx[i] for i in row] for row in h]); ir=torch.tensor([idx[i] for i in u])
            ix,jx=zip(*[(idx[i],j) for i,j in keys])
            base=torch.tensor(data['baseline'][rows],dtype=torch.float64)
            y=torch.as_tensor(data['gold'][rows])
            # Dense and sparse references have the same original FP32 entries. Logits not
            # consumed by the sparse formula may change freely in this adversarial check.
            z=(base.logit()+.25*torch.sin(torch.arange(base.numel(),dtype=torch.float64).reshape_as(base))).requires_grad_()
            for arm in c['arms']:
                raw=z[list(ix),list(jx)].detach().requires_grad_()
                sparse,_=objective(raw,keys,data,h,e,u,c,arm)
                dense,_=episode_objective(z[ih],y[ih],base[ih],torch.as_tensor(e),z[ir],y[ir],c,arm)
                ds,=torch.autograd.grad(sparse,raw)
                dd,=torch.autograd.grad(dense,z)
                padded=torch.zeros_like(dd);padded[list(ix),list(jx)]=ds
                worst_value=max(worst_value,abs(sparse.item()-dense.item()))
                worst_grad=max(worst_grad,float((padded-dd).abs().max()))
            exposure.extend(h[:,0].tolist())
        if len(set(exposure))!=len(exposure):raise ValueError('hard recording repeated')
        counts[str(r)]=len(exposure)
    if max(worst_value,worst_grad)>c['gradient_tolerance']:raise ValueError((worst_value,worst_grad))
    return dict(cases=len(c['arms'])*c['steps']*len(c['rounds']),holdout_predictions_used=False,
                unique_hard_anchors=counts,loss_max_abs_error=worst_value,gradient_max_abs_error=worst_grad,
                passed=True,panel_sha=file_hash(panel))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('config','local','output'):cli.add_argument(name,type=Path)
    args=cli.parse_args()
    c,_=load_config(args.config,args.local)
    print_report=audit(business_config(c))
    args.output.write_text(json.dumps(print_report,indent=2)+'\n')
