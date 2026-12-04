import itertools
import json
from pathlib import Path

import torch

from multimodal_jev.paired_contract_credit import effective_weights, expected_regret, paired_objective

CFG = json.loads(Path('proposal/jev-216-stage2-cf-design.json').read_text())['credit']


def test_exact_joint_credit_matches_four_binary_outcomes_and_gradient_sign():
    weights=effective_weights(CFG)
    assert abs(sum(v for k,v in weights.items() if k!='rl')-.4)<1e-12 and weights['rl']==.6
    for q in (0.,.6,1.):
        x,y=torch.tensor([.2,.7],requires_grad=True).unbind()
        cost=expected_regret(x,y,q,CFG)
        expected=sum((x if a else 1-x)*(y if b else 1-y)*(a+(1-b)+q*a*(1-b))
                     for a,b in itertools.product((0,1),repeat=2))
        torch.testing.assert_close(cost,1-expected/(2+q))
        gx,gy=torch.autograd.grad(cost,(x,y))
        assert gx<0 and gy>0


def test_paired_retrieval_prefers_matching_and_masks_both_directions():
    torch.manual_seed(12)
    left=torch.eye(4)+torch.randn(4,4)*.01
    z=torch.cat([left,left.roll(1,0)]).requires_grad_()
    mask=torch.ones(4,4,dtype=torch.bool)
    mask[0,2]=mask[2,0]=False
    wrong,p=paired_objective(z,.1,mask)
    correct,_=paired_objective(torch.cat([left,left]),.1,mask)
    assert correct<wrong and not p.requires_grad and p[0,2]==p[2,0]==0
    torch.testing.assert_close(p.sum(1),torch.ones(4))
    wrong.backward()
    assert all(side.norm()>0 for side in z.grad.chunk(2))
