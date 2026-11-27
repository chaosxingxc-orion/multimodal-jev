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


def test_reference_projection_interior_competitors_and_box_limit():
    from multimodal_jev.decision_policy_reward import reference_margin_target
    g=torch.tensor([0,2,1])
    p=torch.tensor([[.80,.91,.90,.22],[.10,.15,.70,.58],[.998,.9998,.96,.19]], dtype=torch.double)
    z=reference_margin_target(p,g,.1,1e-6)
    q=z.sigmoid().double()
    # Interior KKT: total uplift equals the total decreases of binding rivals.
    assert abs(float(q[0,0]-p[0,0]-(p[0,1:]-q[0,1:]).sum())) < 5e-7
    assert abs(float(q[0,3]-p[0,3])) < 1e-7
    torch.testing.assert_close(q[1],p[1],atol=1e-6,rtol=0)
    assert q[2,1] <= 1-1e-6+1e-7
    assert (gap(z.sigmoid(),g)>=.1).all()


def test_aggregate_gain_cannot_hide_an_empty_or_unimproved_error_stratum():
    from multimodal_jev.decision_coverage_gate import assess
    p=torch.tensor([[.4,.6,.1,.2],[.3,.9,.7,.8],[.8,.1,.1,.1],[.5,.5,.1,.2]])
    q=p.clone();q[0,0]=.9
    gold=torch.zeros(4,dtype=torch.long); replay=torch.tensor([False,False,True,False])
    r=assess(p,q,gold,torch.ones_like(replay),replay,1e-6)
    assert not r['passed'] and r['aggregate']['fixed']==1
    assert r['cohorts']['error_other']['n']==0 and not r['cohorts']['rank4plus']['passed']
