import numpy as np
import torch
from multimodal_jev.dynamic_menu_reward import MenuSampler,reward_terms


def test_dynamic_pairs_follow_updated_actor_and_do_not_repeat_group():
    gold=np.repeat(np.arange(3),2)
    z=torch.tensor([[1.,2.,3.],[1.,2.,3.],[1.,2.,3.],[1.,2.,3.],[-1.,-2.,-3.],[-1.,-2.,-3.]])
    s=MenuSampler(list('abc'),gold,np.arange(6),z.sigmoid(),dict(decay=0.,temperature=.1,uniform_mix=.05,min_shared_coordinates=2,max_staleness_updates=1))
    first=s.ema.probabilities()
    s.observe(gold,-z*torch.tensor([1,1,-1,-1,-1,-1])[:,None])
    assert first[0,1]>.9 and s.ema.probabilities()[0,2]>.9
    draw=s.draw(12,2,40).reshape(-1,4)
    assert np.all(draw[:,0]!=draw[:,1]) and np.all(gold[draw[:,0]]!=gold[draw[:,2]])


def test_choice_and_select_credit_have_separate_meanings():
    p=torch.tensor([[.95,.1,.25],[.85,.2,.1],[.7,.8,.5],[.30,.9,.2]],dtype=torch.float64)
    z=p.logit().requires_grad_(); y=torch.tensor([0,0,1,1])
    cfg=dict(temperature=1.,positive_floor=.9,negative_cap=.6,margin_weight=1.,consistency_weight=1.)
    loss,t=reward_terms(z,y,cfg,dict(margin=True,consistency=True))
    torch.testing.assert_close(t['rank'],-(z.exp()[range(4),y]/z.exp().sum(1)).mean())
    assert abs(t['margin'].item()-.25/4)<1e-12 and abs(t['consistency'].item()-.01)<1e-12
    g=torch.autograd.grad(t['margin'],z,retain_graph=True)[0]
    assert g[1,0]<0 and g[2,0]>0 and not g[0].any()
    e=torch.autograd.grad(t['consistency'],z)[0];assert e[0,0]>0 and e[1,0]<0
