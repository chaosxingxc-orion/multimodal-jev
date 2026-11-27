import pytest
import torch
from multimodal_jev.decision_policy_reward import compile_target, gap, observed, verify_observations


def test_reward_is_worst_expected_discrete_pair_and_spares_positives():
    p=torch.tensor([[.90,.89,.86,.20],[.82,.72,.95,.24]],dtype=torch.double)
    g=torch.tensor([0,2])
    z=p.logit().float()
    target,changed=compile_target(z,g,.1)
    t=target.sigmoid()
    assert changed.tolist()==[[False,True,True,False],[False,False,False,False]]
    assert torch.equal(z[~changed],target[~changed])
    assert (gap(t,g)>=.1-1e-6).all()
    for i in range(2):
        y=t[i,g[i]]
        utility=min(y*(1-w)-(1-y)*w for j,w in enumerate(t[i]) if j!=g[i])
        assert abs(gap(t,g)[i]-utility)<1e-6
    with pytest.raises(ValueError):
        compile_target(torch.tensor([[-10.,0.]]),torch.tensor([0]),.1)


def test_finite_gate_rejects_hidden_regression_and_noop():
    old=torch.tensor([[.4,.6],[.6,.4],[.7,.3],[.8,.2]])
    new=torch.tensor([[.8,.2],[.59,.41],[.7,.3],[.8,.2]])
    gold=torch.zeros(4,dtype=torch.long); replay=torch.tensor([False,True,False,True])
    def check(p): return verify_observations([observed(old,p,gold,replay,1e-6)],4,1e-6)
    assert check(new)['fixed']==1
    with pytest.raises(ValueError): check(old)
    new[1]=torch.tensor([.49,.51])
    with pytest.raises(ValueError): check(new)
