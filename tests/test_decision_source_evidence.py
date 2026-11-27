import numpy as np
import pytest
from scipy.special import expit
from multimodal_jev.decision_interaction import interaction_target
from tools.reports.decision_source_evidence import components,compare_pair


def test_real_synthetic_text_aliases_and_native_aliases_do_not_cross_panels():
    data={u:dict(intent='x',group=u,audio_sha256=u) for u in 'abcd'}
    annotations={'a':{('one','1','x')},'b':{('one','2','x')},
                 'c':{('two','2','x')},'d':{('three','3','x')}}
    sets=components(data,annotations)
    assert sets['a']==sets['c']!=sets['d']
    annotations['a']={('one','1','z')}
    with pytest.raises(ValueError):components(data,annotations)


def test_reciprocal_errors_need_interaction_and_all_competitors_still_matter():
    x=np.array([[1.2,1.8,1.78,.2]])
    y=np.array([[1.7,1.3,.3,.4]])
    g=np.array([0]);j=np.array([1])
    d=compare_pair(x[0],y[0],0,1)[-1]
    assert d<0
    # Opposing gold labels defeat any additive per-audio/per-card adjustment of D.
    b=np.array([3.,-1.,.2,0.])
    assert compare_pair(x[0]+2+b,y[0]-1+b,0,1)[-1]==pytest.approx(d)
    xx,yy,t=interaction_target(x,y,g,j,.1,1e-7)
    np.testing.assert_allclose((xx-x)+(yy-y),0,atol=1e-12)
    assert (expit(xx[0,0])-expit(xx[0,1])>=.1 and expit(yy[0,1])-expit(yy[0,0])>=.1)
    assert min(expit(x[0,0]+t[0]-1e-6)-expit(x[0,1]-t[0]+1e-6),
               expit(y[0,1]+t[0]-1e-6)-expit(y[0,0]-t[0]+1e-6))<.1
    assert expit(xx[0,0])-expit(xx[0,2])<.1


def test_coupled_target_floor_bound_with_reused_negative_and_saturated_positive():
    from multimodal_jev.decision_interaction import close_membership_edges
    p=np.array([[.9999995,.11],[.95,.24],[.99,.88],[.07,.9]])
    g=np.array([0,0,1,1]);pr=np.array([0,1,2,0]);nr=np.array([2,2,0,3])
    q,lower=close_membership_edges(p,g,pr,nr,.1,1e-6)
    assert (q[pr,g[pr]]-q[nr,g[pr]]>=.1-1e-12).all()
    assert np.abs(q-p).max()==pytest.approx(lower.max())
    assert q[0,0]==p[0,0] and q[3,1]==p[3,1]
    with pytest.raises(ValueError):close_membership_edges(p,g,np.array([0]),np.array([1]),.1,1e-6)


def test_ray_requires_one_common_scale_for_all_rivals_and_checks_protected_rows():
    from tools.reports.review_decision_update_ray import crossing
    # An old winner is overtaken before the original blocker is cleared.
    assert crossing([-2., 1.], [1., -1.]) is None
    assert crossing([-1., 2.], [1., -1.]) == (1., 2.)
    assert crossing([-1., 2.], [0., 1.]) is None
    # An equality at the crossing is not a strict win.
    assert crossing([-1., 1.], [1., -1.]) is None


def test_frozen_loss_delta_matches_actual_kernel_and_tied_rival_direction():
    import torch
    from scipy.special import logit
    from tools.reports.review_decision_update_ray import objective_changes
    from multimodal_jev.context_tpo_rewards import projection
    from multimodal_jev.context_tpo_probability_gap import probability_gap
    p=np.array([[.7,.8,.8],[.73,.72,.22]])
    q=np.array([[.85,.70,.70],[.86,.68,.22]])
    new=np.array([[.60,.81,.70],[.71,.77,.25]])
    g=np.array([0,0]);m=.1;w=1/3
    def measure(raw):
        l,t=[torch.tensor(logit(v),dtype=torch.float32) for v in (raw,q)]
        hinge=probability_gap(l,t,torch.tensor(g),torch.tensor([1,1]),torch.tensor([True,True]),
                              {'margin':m,'weight':w,'gate':'strict_target_top1'})[0]
        return float((projection(l,t)+hinge).mean())
    report=objective_changes(p,new,q,g,m,w)
    assert report['total_mean']==pytest.approx(measure(new)-measure(p),abs=2e-7)
    # Differentiate the analytic change rather than a rounded FP32 operator near a tie.
    h=1e-5
    step=expit(logit(p)+h*(logit(new)-logit(p)))
    tiny=objective_changes(p,step,q,g,m,w)
    assert tiny['total_mean']/h==pytest.approx(report['loss_right_derivative_mean'],abs=1e-6)
