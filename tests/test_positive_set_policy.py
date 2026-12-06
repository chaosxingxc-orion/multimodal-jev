import json
import math
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.cartesian_harness import episode_plan, grid_logits, validate, objective
from multimodal_jev.partial_order import positive_consistency, log_success

CFG = json.loads(Path('configs/experiments/jev-217-partial-order-v2.json').read_text())['recording_topk']


def test_consistency_backpropagates_only_to_low_positives():
    z = torch.tensor([[.01,.85,.9,.95],[.6]*4],dtype=torch.double).logit().requires_grad_()
    grad, = torch.autograd.grad(positive_consistency(z).sum(),z)
    torch.testing.assert_close(grad, z.new_tensor([[-.89/4,-.05/4,0,0],[0]*4]))


def test_pl_set_probability_invariance_ties_and_severe_reversal():
    pos = torch.tensor([[0.]*4,[-60.,-43.,-71.,-55.]],dtype=torch.double,requires_grad=True)
    neg = torch.tensor([[0.]*12,[50.]*11+[30.]],dtype=torch.double,requires_grad=True)
    lp = log_success(pos,neg,1.)
    torch.testing.assert_close(lp[0],lp.new_tensor(-math.log(math.comb(16,4))))
    torch.testing.assert_close(lp,log_success(pos.flip([1]),neg.flip([1]),1.))
    a,b = torch.autograd.grad(-lp.sum(),(pos,neg))
    assert a.isfinite().all() and (a<0).all() and b.isfinite().all() and (b>0).all()


def test_only_sixteen_requested_and_margin_inside_both_denominators():
    validate(CFG,68)
    gold = np.repeat(np.arange(4),5)
    plan = episode_plan(gold,np.arange(20),4,CFG,0)
    scores = torch.randn((20,4),requires_grad=True)
    class Scorer:
        def sparse(self,req,**kw):
            assert len(req)==16 and all(r==0 or c==0 for r,c in req)
            return scores[tuple(zip(*req))]
    z,_ = grid_logits(Scorer(),range(4),[0],gold,np.array([[1,2,3]]),plan,CFG)
    parts,loss = objective(z,CFG,1)
    p = z.sigmoid()[0]
    def loss_one(g,b):
        return torch.cat(((g-CFG['margin']).reshape(1),b)).div(CFG['contrast_temperature']).log_softmax(0)[0].neg()
    expected = (loss_one(p[0],p[4:7])+torch.stack([loss_one(g,p[7:]) for g in p[:4]]).mean())/2
    torch.testing.assert_close(parts[0],expected)
    loss.backward()
    assert scores.grad.isfinite().all()
    assert objective(z[:0],CFG,1)[1].item()==0


def test_expected_policy_gradient_matches_full_enumeration():
    from itertools import permutations
    from multimodal_jev.partial_order import expected_reward_loss
    z = torch.tensor([[.1,-.8,1.3,-1.9]],dtype=torch.double,requires_grad=True)
    m, tau, alpha = 2, .75, .37
    pos, neg = z[:,:m],z[:,m:]
    loss = expected_reward_loss(pos, neg, tau, log_success(pos,neg,tau), alpha)
    reward = 0.
    for order in permutations(range(4)):
        prob = 1.
        for i,j in enumerate(order):
            prob = prob * (z[0,list(order[i:])]/tau).softmax(0)[0]
        bad = sum(order.index(j)<order.index(i) for i in range(m) for j in range(m,4))
        reward += prob*(alpha*(bad==0)+(1-alpha)*(1-bad/4))
    torch.testing.assert_close(loss[0],1-reward)
    torch.testing.assert_close(torch.autograd.grad(loss,z)[0],torch.autograd.grad(-reward,z)[0])


def test_sft_still_corrects_severe_reversal_when_reward_saturates():
    cfg=json.loads(Path('configs/experiments/jev-217-partial-order-v3.json').read_text())['recording_topk']
    validate(cfg,68)
    z=torch.tensor([[-30.]*4+[30.]+[-40.]*11],requires_grad=True)
    parts,loss=objective(z,cfg,1)
    g,=torch.autograd.grad(parts[2],z,retain_graph=True)
    assert g[0,4]>1 and (g[0,:4]<0).all() and torch.isfinite(loss)
    assert objective(z[:0],cfg,1)[1].item()==0


def test_select_bce_balanced_roles_correct_even_when_all_logits_saturate():
    cfg=json.loads(Path('configs/experiments/jev-217-partial-order-v4.json').read_text())['recording_topk']
    validate(cfg,68)
    z=torch.tensor([[-100.]*4+[100.]*12],dtype=torch.double,requires_grad=True)
    bce=objective(z,cfg,1)[0][-1]
    grad,=torch.autograd.grad(bce,z)
    torch.testing.assert_close(bce,z.new_tensor(100.))
    torch.testing.assert_close(grad,z.new_tensor([[-.5/4]*4+[.25/3]*3+[.25/9]*9]))
    assert objective(z[:0],cfg,1)[1].item()==0
