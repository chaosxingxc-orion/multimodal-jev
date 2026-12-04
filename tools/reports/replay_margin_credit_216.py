"""CPU-only frozen TRAIN score replay. Run from repository root with --base MODEL_ROOT."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


from multimodal_jev.harness_decision import decide
from multimodal_jev.harness_topk import dual_objective
from tools.reports.replay_harness_transfer import read, source


def run(base):
    cfg = read('configs/experiments/jev-216-harness-transfer-review.json')
    ref = read('experiments/results/216-harness-transfer-review.json')
    design = read('configs/experiments/jev-216-stage2-harness-v4.json')['recording_topk']
    candidate = read('configs/experiments/jev-216-stage2-harness-v5.json')['recording_topk']
    y, _, scores, panel = source(cfg, base)
    t = ref['frozen_cuts']['paired']['count']
    assert ref['source_job'] == panel['job_sha256']
    ii = np.arange(len(y))
    def view(P):
        if not np.isfinite(P).all() or not ((P > 0) & (P < 1)).all():
            raise ValueError('cannot invert saved probabilities without clipping')
        ng = P.copy()
        ng[ii, y] = -1
        top = np.argsort(-ng, kind='stable', axis=1)[:, :design['top_k']]
        z = torch.logit(torch.tensor(np.column_stack((P[ii,y], ng[ii[:,None],top])),dtype=torch.float64)).requires_grad_()
        a,b = z[:,0], z[:,1:]
        p,h = a.sigmoid(), b.amax(1).sigmoid()
        # All held-out same-label positives, including the anchor; diagnostic upper pooling scope.
        group = torch.tensor(y)
        mp = torch.stack([p[group==k].mean() if (group==k).any() else p.new_zeros(()) for k in range(P.shape[1])])[group]
        old = [dual_objective(a[i:i+1], b[i:i+1], design, 1, t) for i in ii]
        parts = torch.stack([v for v,_ in old])
        revised = torch.stack([dual_objective(a[i:i+1], b[i:i+1], candidate, 1, t)[0][4] for i in ii])
        terms = dict(select=parts[:,4],individual_margin=parts[:,2],
                     pooled_margin=(design['margin']-mp+h).clamp_min(0).square(),
                     boundary=revised,
                     current_total=torch.stack([v for _,v in old]))
        action=decide(P,t)
        state=np.where(action<0,'D',np.where(action==y,'C','W'))
        return z,terms,state,top,mp.detach().numpy()
    P=scores['paired']
    z,L,state,top,mp=view(P)
    h=P[ii,top[:,0]]
    weak=P[ii,y]<t
    M=design['margin']
    out={'policy':panel['policy'],'panel':panel['job_sha256'],'threshold':t,'n':len(y),
         'margin':M,'utility_convention':'C=+1,D=0,W=-4 (archived diagnostic cost)',
         'masked_by_mean':int(((P[ii,y]-h<M)&(mp-h>=M)).sum()),
         'individual_violations':int((P[ii,y]-h<M).sum()),
         'gradients':{},'transitions':{}}
    def arr(v):return v.detach().numpy()
    for k,v in L.items():
        g=arr(torch.autograd.grad(v.sum(),z,retain_graph=True)[0])
        # Tied max: sum across tied competitors, i.e. derivative along co-movement.
        rival=(g[:,1:]*(arr(z[:,1:])==arr(z[:,1:]).max(1,keepdims=True))).sum(1)
        pos=-g[:,0]
        out['gradients'][k]={}
        for name,mask,grad in [('wrong_execute_rival',state=='W',rival),('h_ge_99',h>=.99,rival),
                ('h_ge_90',h>=.90,rival),('weak_true',weak,pos),('true_le_10',P[ii,y]<=.1,pos)]:
            vals=grad[mask]
            out['gradients'][k][name]=dict(n=len(vals),positive=int((vals>1e-12).sum()),median=float(np.median(vals)) if len(vals) else None)
    def compare(name,old,new,mask,sign,cost):
        vals={}
        for k in L:
            improvement=sign*(arr(new[k])-arr(old[k]))[mask]
            vals[k]={'right':int((improvement>1e-12).sum()),'flat':int((abs(improvement)<=1e-12).sum()),
                     'reversed':int((improvement < -1e-12).sum()),'median_signed_delta':float(np.median(improvement)) if len(improvement) else None}
        out['transitions'][name]=dict(n=int(mask.sum()),loss=vals,hard_cost_signed_delta=cost)
    # Isolate actions on real scores. Push the sole wrong winner just below cut;
    # swap true/rival probabilities on correct rows (no invented re-scoring of other cards).
    Q=P.copy(); m=state=='W'; Q[ii[m],top[m,0]]=np.nextafter(t,0.)
    _,l2,s2,_,_=view(Q); assert (s2[m]=='D').all()
    compare('intervention_W_D',L,l2,m,-1,4)
    Q=P.copy();m=state=='C'
    Q[ii[m],y[m]],Q[ii[m],top[m,0]]=P[ii[m],top[m,0]],P[ii[m],y[m]]
    _,l2,s2,_,_=view(Q);assert (s2[m]=='W').all()
    compare('intervention_C_W',L,l2,m,1,5)
    _,l1,s1,_,_=view(scores['stage1'])
    for x,to,sign,cost in [('W','D',-1,4),('C','W',1,5)]:
        compare('observed_stage1_paired_'+x+'_'+to,l1,L,(s1==x)&(state==to),sign,cost)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.base),indent=2,allow_nan=False)+'\n')
