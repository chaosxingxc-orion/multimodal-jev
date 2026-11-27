import pytest
import torch
from multimodal_jev.context_tpo_membership import losses, targets, validate


def spec():
    return dict(kind='shared_membership',scope='complete_single_gold',rho=.5,
                competition_weight=.4,scale=dict(a=2.,b=-1.,reference_logit_dtype='bfloat16'))


def test_soft_reference_fixed_point_for_both_gradients_without_normalized_reference():
    s=spec();old=torch.tensor([[.5,1.,-.5]]).repeat(3,1).sigmoid()
    ys=torch.arange(3);freq=torch.tensor([.2,.7,.1])
    u=targets(old,ys,s);m=freq@u
    z=((m.logit()+1)/2).repeat(3,1).detach()
    d=torch.zeros(3,requires_grad=True);a,b=losses(z+d,u,s)
    for v in (a,b):
        assert torch.autograd.grad(freq@v,d,retain_graph=True)[0].abs().max()<1e-6
    # Rank-only can accept the wrong absolute scale; membership must penalize it.
    z0=(m.logit()+1)/2;z1=((.5*m).logit()+1)/2
    before=losses(z0[None],m[None],s);after=losses(z1[None],m[None],s)
    assert after[0]>before[0]+.01
    assert abs(float(before[1]-after[1]))<1e-6


def test_hard_labels_and_saturated_logits_do_not_nan():
    s=spec();s['rho']=1
    z=torch.tensor([[40.,-40.],[-40.,40.]],requires_grad=True)
    y=torch.tensor([[0.,1.],[1.,0.]])
    a,b=losses(z,y,s); (a+b).sum().backward()
    assert torch.isfinite(z.grad).all() and z.grad[0,1]<0
    s['scope']='open'
    with pytest.raises(ValueError): validate(s)
