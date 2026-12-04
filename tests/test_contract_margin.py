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
