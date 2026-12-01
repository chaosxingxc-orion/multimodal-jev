"""Audit the initial logit credit at actual, coalesced TRAIN cells for both replay arms."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.baseline import file_hash
from tools.reports.audit_card_probability_scale import fit_bias
from tools.reports.business_routing_batch import macro, objective, selected_cells


def intercept_only(p, y, threshold):
    # Diagnostic scalar fitted and measured on the very same TRAIN replay.
    z=torch.as_tensor(p,dtype=torch.float64).logit()
    if z.shape[1]<2 or not torch.isfinite(z).all():raise ValueError('requires finite complete menus')
    truth=torch.nn.functional.one_hot(torch.as_tensor(y),z.shape[1]).to(z.dtype)
    mid=fit_bias(z.numpy())
    def score(shift):
        logit=z+shift
        prob=logit.sigmoid()
        mask=truth.bool()
        return dict(member_nll=float(torch.nn.functional.binary_cross_entropy_with_logits(
                    logit,truth,reduction='none').sum(1).mean()),mean_menu_mass=float(prob.sum(1).mean()),
                    correct=int((prob.argmax(1)==torch.as_tensor(y)).sum()),true_accept=int((prob[mask]>=threshold).sum()),
                    strongest_false_accept=int((prob.masked_fill(mask,-torch.inf).max(1).values>=threshold).sum()))
    return dict(rows=len(y),shift=mid,initial=score(0.),train_fitted=score(mid))


def audit(root):
    read = lambda path: json.loads(path.read_bytes())
    cfg = read(root/'run.json')
    panel = read(root/'panel.json')
    prep = read(root/'prepare.json')
    for name,digest in [('panel.json',cfg['panel_sha']),('panel.npz',cfg['arrays_sha'])]:
        if file_hash(root/name)!=digest or prep['files'][name]!=digest:
            raise ValueError('training panel differs from dispatch')
    fold, = cfg['rounds']
    start=panel['hold_offset']
    torch.set_num_threads(cfg['threads'])
    with np.load(root/'panel.npz',allow_pickle=False) as f:
        data={k:f[k][:start] for k in ('baseline','gold')}
        data.update({k:f[k] for k in (f'hard_{fold}',f'equity_{fold}',f'replay_{fold}')})
    summary={}
    for arm in cfg['arms']:
        counts=defaultdict(Counter)
        sums=defaultdict(list)
        for step in range(cfg['steps']):
            h,e,u=macro(data,cfg,fold,step)
            if any((x<0).any() or (x>=start).any() for x in (h,u)):
                raise ValueError('non-training role')
            keys=selected_cells(data,h,e,u)
            loc={pair:i for i,pair in enumerate(keys)}
            rows,cols=np.asarray(keys).T
            p=data['baseline'][rows,cols].astype(float)
            z=torch.tensor(p,dtype=torch.float64).logit().requires_grad_()
            total,parts=objective(z,keys,data,h,e,u,cfg,arm)
            for name,loss in {**parts,'total':total}.items():
                grad,=torch.autograd.grad(loss,z,retain_graph=True)
                g=grad.detach().numpy()
                if not np.isfinite(g).all():raise ValueError('invalid gradient')
                sums[name].append(float(g.sum()))
                delta=-p*(1-p)*g
                for role,ix in [('anchor',h[:,0]),('reverse',h[:,1]),('guard',h[:,2]),('replay',u)]:
                    y=data['gold'][ix]
                    ref=data['baseline'][ix]
                    neg=np.where(np.arange(ref.shape[1])==y[:,None],-1,ref).argmax(1)
                    correct=ref.argmax(1)==y
                    gold=np.array([delta[loc[i,j]] for i,j in zip(ix,y,strict=True)])
                    rival=np.array([delta[loc[i,j]] for i,j in zip(ix,neg,strict=True)])
                    for event,mask in [('correct',correct),('incorrect',~correct)]:
                        bucket=counts[f'{name}/{role}/{event}']
                        bucket.update(dict(n=int(mask.sum()),gold_up=int((gold[mask]>0).sum()),
                                           rival_down=int((rival[mask]<0).sum()),
                                           gap_up=int((gold[mask]>rival[mask]).sum()),
                                           gap_down=int((gold[mask]<rival[mask]).sum())))
        summary[arm]=dict(roles=counts,common_offset={name:dict(mean_derivative=float(np.mean(values)),
                            prefer_increase=int((np.asarray(values)<0).sum()),prefer_decrease=int((np.asarray(values)>0).sum()))
                            for name,values in sums.items()})
    replay=data['replay_'+str(fold)]
    bias=intercept_only(data['baseline'][replay],data['gold'][replay],panel['threshold']['threshold'])
    return dict(run=file_hash(root/'run.json'), panel=cfg['arrays_sha'],steps=cfg['steps'], replay_intercept_only=bias,
                unit='role occurrence per TRAIN macro; gradients combine duplicate cells before reading role effects',
                endpoints=summary)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    print(json.dumps(audit(cli.parse_args().root),indent=2,allow_nan=False))
