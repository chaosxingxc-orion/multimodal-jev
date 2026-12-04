import json
from pathlib import Path

import numpy as np
import torch
from multimodal_jev.harness_topk import audit_counts,batch_objective,COUNTERS,objective,validate

CFG=json.loads(Path('configs/experiments/jev-216-stage2-harness-v2.json').read_bytes())['recording_topk']


def test_global_replay_matches_retained_graph_even_for_top1_ties():
    n, c = 3, 68
    values=torch.zeros(n,c)
    values[:,67]=3
    values[0,0]=3
    values[2,0]=4
    gold=np.array([0,5,67])
    for k in [1,3]:
        cfg=dict(CFG,top_k=k)
        validate(cfg,c)
        w=values.clone().requires_grad_()
        calls=[]
        class Scorer:
            scored_rows=0
            def sparse(self,req):
                calls.append((torch.is_grad_enabled(),req))
                self.scored_rows+=len(req)
                return torch.stack([w[i,j] for i,j in req])
        _,loss,counts=batch_objective(Scorer(),range(c),gold,cfg,n)
        loss.backward()
        assert len(calls)==2 and not calls[0][0] and calls[1][0]
        assert all((i,y) not in calls[0][1] and calls[1][1].count((i,y))==1 for i,y in enumerate(gold))
        audit_counts(dict(anchors=n,top_k=k,candidate_width=c-1,**dict(zip(COUNTERS,counts))),cfg)
        full=values.clone().requires_grad_()
        masked=full.detach().clone()
        masked[range(n),gold]=-float('inf')
        rivals=masked.argsort(dim=1,descending=True,stable=True)[:,:k]
        _,ref=objective(full[range(n),gold],full.gather(1,rivals),full.argmax(1)==torch.tensor(gold),cfg,n)
        ref.backward()
        torch.testing.assert_close(loss,ref)
        torch.testing.assert_close(w.grad,full.grad)


def test_expected_cost_credits_execute_and_defer_in_opposite_directions():
    pos=torch.tensor([2.,0.],requires_grad=True)
    neg=torch.tensor([[.5],[2.]],requires_grad=True)
    parts,_=objective(pos,neg,torch.tensor([True,False]),CFG,2)
    parts[-1].backward()
    assert pos.grad[0]<0 and neg.grad[1,0]>0 and pos.grad[1]==neg.grad[0,0]==0
