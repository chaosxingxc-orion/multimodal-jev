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


def test_exclusion_credit_is_directed_and_cannot_raise_comparator():
    from multimodal_jev.named_boundary import suppression_cost,boundary_cost
    off=torch.tensor([.81,.52,.45,.93,.90],requires_grad=True)
    on=torch.tensor([.52,.52,.75,.72,.81],requires_grad=True)
    positive=torch.tensor([False,False,False,True,False])
    c=suppression_cost(on,off,positive,dict(cap=.6,fraction=.5,positive_tolerance=.02))
    torch.testing.assert_close(c.detach(),torch.tensor([-.105,0,.15,.19,-.09]))
    c.sum().backward()
    assert off.grad is None and on.grad[2]>0 and on.grad[3]<0 and on.grad[4]>0
    # The off-list maximal rival and the smaller on-list breach both get credit.
    p=torch.tensor([[.80,.75,.85]],requires_grad=True)
    cost=boundary_cost(p,torch.tensor([0]),p[:,2],p[:,0],
                       torch.tensor([[False,True,False],[False]*3,[False]*3]),
                       dict(negative_cap=.6,positive_floor=.9,named_weight=.35))
    cost.backward()
    assert p.grad[0,1]>0 and p.grad[0,2]>0 and p.grad[0,0]<0


def test_audio_weights_refresh_and_keep_support():
    from multimodal_jev.named_boundary import BoundaryReplay
    edge=np.array([[False,True],[False,False]])
    p=np.array([[.95,.1],[.8,.7],[.1,.95]])
    r=BoundaryReplay([0,0,1],p,edge,dict(peer_mix=.4,uniform_audio=.5),dict(positive_floor=.9,negative_cap=.6))
    ix=np.array([0,1])
    before=r.distribution(ix,1)
    r.refresh([0,1],torch.tensor([[.1,.95],[.95,.1]]).logit())
    after=r.distribution(ix,1)
    assert before[1]>before[0]>0 and after[0]>after[1]>0
    np.testing.assert_allclose(r.competing(1,np.arange(2),np.array([1.,0])),[1.,0])


def test_true_member_edits_pull_toward_unchanged_probability_from_both_sides():
    from multimodal_jev.boundary_interventions import paired_cost,pair_summary
    cfg=dict(cap=.6,fraction=.5,positive_weight=1.,positive_tolerance=.02)
    base=torch.tensor([.9,.9,.9],requires_grad=True)
    edit=torch.tensor([.8,.95,.9],requires_grad=True)
    cost=paired_cost(edit,base,torch.ones(3,dtype=torch.bool),cfg)
    cost.sum().backward()
    torch.testing.assert_close(edit.grad,torch.tensor([-1.,1.,0.]))
    assert base.grad is None
    rows=[[0,1,2,'temp',False,.59,.6],[1,1,2,'temp',False,.60,.55]]
    s=pair_summary(rows,.60,.02)['temp_wrong']
    assert s['rescued']==s['introduced']==s['at_risk']==1


def test_edited_select_targets_new_card_even_when_both_probabilities_are_low():
    from multimodal_jev.boundary_interventions import edited_select_cost,Interventions
    for listed in (False,True):
        z=torch.logit(torch.tensor([.7,.95])).requires_grad_()
        orig=z.detach().sigmoid().requires_grad_()
        on,off=(orig,z.sigmoid()) if listed else (z.sigmoid(),orig)
        loss=edited_select_cost(z,on,off,torch.ones(2,dtype=torch.bool),
            dict(cap=.6,fraction=.5,positive_tolerance=.02),dict(positive_floor=.9,margin_weight=1.))
        torch.testing.assert_close(loss,torch.tensor([.2,0.]))
        loss.sum().backward()
        assert z.grad[0]<0 and z.grad[1]==0
    bank={k:dict(active_peers=[],supported=True) for k in 'abc'}
    ops=Interventions(list('abc'),bank,np.zeros((3,3),bool),None,None,None,.6)
    for prob,n in ((.6,0),(.601,2)):
        cases=ops.cases(0,[0,1,2],np.array([.9,prob,.4],dtype=np.float32),{1:[1]},True)
        assert len(cases)==n
        if n:assert cases[1]==(1,1,0,'temp',True)


def test_full_anchor_order_keeps_each_audio_once_with_dynamic_partners():
    from multimodal_jev.dynamic_menu_reward import MenuSampler
    y=np.repeat(np.arange(3),3)
    s=MenuSampler(list('abc'),y,np.arange(9),np.tile([.3,.6,.8],(9,1)),dict(decay=.8,temperature=.5,uniform_mix=.1,min_shared_coordinates=2,max_staleness_updates=1))
    perm=np.random.default_rng(33).permutation(len(y))
    draws=[]
    for j in range(0,len(y),4):
        part=perm[j:j+4];r=s.draw(33,j,4,np.resize(part,4)).reshape(-1,4)
        draws.extend(r[:len(part),0])
        assert np.all(y[r[:,0]]!=y[r[:,2]]) and np.all(r[:,0]!=r[:,1])
    assert list(perm)==draws
