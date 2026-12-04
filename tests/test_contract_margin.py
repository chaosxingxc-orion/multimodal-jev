import numpy as np
import torch

from multimodal_jev.contract_margin import Episode, Sampler, cf_pairs, choose, losses, main_pairs
from tools.reports.contract_margin_worker import control_text


def test_margin_violations_do_not_cancel_and_cf_control_is_detached():
    e = Episode(0,0,[1,2],[(3,1)],[1,2],{1:3})
    z = {pair: torch.tensor(.0,requires_grad=True) for pair in main_pairs(e)+cf_pairs(e,1)}
    z[1,0] = torch.tensor(-2.,requires_grad=True)
    z[2,0] = torch.tensor(5.,requires_grad=True)
    z[0,1] = torch.tensor(1.,requires_grad=True)
    z[0,(1,0)] = torch.tensor(-1.,requires_grad=True)
    parts = losses(e,z,[1],1,dict(probability_margin=.3,cf_ceiling=.6))
    parts[2].backward(retain_graph=True)
    assert z[0,0].grad<0 and z[0,1].grad>0
    parts[3].backward(retain_graph=True)
    assert z[1,0].grad<0 and z[2,0].grad==0 and z[3,0].grad>0
    parts[-1].backward()
    assert z[0,(1,0)].grad is None and z[3,(1,0)].grad is None and z[3,1].grad<0
    hard,cf,_ = choose(e,torch.tensor([0.,2.]),1,{(1,0):True})
    assert hard==[2] and cf is None


def test_sampler_directions_and_missing_small_class():
    g=np.repeat(np.arange(4),5)
    scores=np.full((20,4),.01);scores[g==1,0]=.99;scores[0]=[.99,.1,.6,.7]
    s=Sampler(scores,g,np.arange(20),np.arange(20),dict(ema_decay=.5,ema_temperature=.1,
        positive_audio=3,negative_audio=3,candidate_cards=3,hard_cards=1,
        hard_audio_fraction=1.,audio_shortlist=2))
    e=s.draw(0,4,0)
    assert e.candidates==[3,2,1] and len(set([e.anchor,*e.positives]))==4
    assert all(g[u]==e.gold for u in e.positives)
    assert len({b for _,b in e.rivals})==3 and all(g[u]==b!=e.gold for u,b in e.rivals)
    before=s.ema.copy()
    s.update([(0,[1,3],[.99,.01],1)])
    assert s.ema[1,0]==before[1,0] and s.ema[0,1]>before[0,1]
    assert s.draw(0,4,1).candidates[0]==1
    r=dict(text='Original. Exclude requests whose actual intent is a, b.',excludes=['a','b'])
    assert control_text(r,'a')=='Original. Exclude requests whose actual intent is b.'


def test_matched_proposal_uses_true_class_neighbors_even_on_first_visit():
    from multimodal_jev.matched_retrieval import MatchedRetrieval
    import pytest
    # Wrong scores favor 3; the positive-pair geometry says class 1 is closest to 0.
    values = np.array([[1.,0], [.99,.1], [-1.,0], [0.,1]])
    counts = np.array([9,2,1,3])
    geometry = MatchedRetrieval(values*counts[:,None],counts,decay=.5,centered=False,reference_counts=counts)
    gold = np.repeat(np.arange(4),3)
    cfg=dict(ema_decay=.5,ema_temperature=.1,positive_audio=1,negative_audio=1,
             candidate_cards=2,hard_cards=1,hard_audio_fraction=0.,audio_shortlist=1,
             matched_retrieval=dict(weights=[0,1,0],prior_strength=32))
    sampler=Sampler(np.tile([0,.1,.5,.8],(12,1)),gold,np.arange(12),np.arange(12),cfg,prototype=geometry)
    assert sampler.draw(0,42,0).candidates == [1,3]
    with pytest.raises(ValueError,match='wrong-card'):
        sampler.update([(0,[1,2],[1,1],1)])
    before=geometry.values.copy()
    sums=np.zeros_like(values); sums[0]=[0,9]
    geometry.update(sums,np.array([9,0,0,0]))
    np.testing.assert_allclose(geometry.values[0],[.5,.5])
    np.testing.assert_array_equal(geometry.values[1:],before[1:])
