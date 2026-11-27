import numpy as np
import pytest
import torch

from tools.reports.review_decision_population import derivatives, fixed_schedule_weights, bias_only_control


def test_per_update_weights_match_normalization_with_unequal_buckets_and_padding():
    def batch(ids, extra, bucket):
        return dict(slots=[dict(id=i,weight=1,padding=False) for i in ids]+
                    [dict(id=i,weight=0,padding=True) for i in extra],real=len(ids),bucket=bucket)
    batches=[batch(['a','b','c'],['a'],0),batch(['d'],['b'],1)]
    index=dict(a=0,b=1,c=2,d=3)
    w,k=fixed_schedule_weights(batches,index)
    np.testing.assert_allclose(w,[1/6,1/6,1/6,1/2])
    assert w@np.array([1,2,6,5])==pytest.approx((3.+5.)/2)
    with pytest.raises(ValueError):fixed_schedule_weights(batches[:-1],index)


def test_fixed_reference_derivatives_match_autograd_and_shift_preserves_ranking():
    p=torch.tensor([[.75,.80,.80],[.94,.70,.87],[.92,.87,.89]],dtype=torch.float64)
    z=p.logit();t=torch.tensor([[.9,.75,.8],[.94,.70,.82],[.94,.80,.84]],dtype=z.dtype).logit()
    g=torch.zeros(3,dtype=torch.long);spec={'margin':.1,'weight':1/3}
    b=torch.zeros((),dtype=z.dtype,requires_grad=True);a=torch.ones((),dtype=z.dtype,requires_grad=True)
    v=z*a+b;s=v.sigmoid();target=t.sigmoid()
    loss=(torch.nn.functional.softplus(v)-target*v).mean(-1)+(spec['margin']-s[:,0]+s[:,1:].max(-1).values).relu()*spec['weight']
    weights=torch.tensor([.4,.1,.5],dtype=z.dtype)
    actual=torch.autograd.grad((weights*loss).sum(),[b,a])
    expected=derivatives(z,t,g,spec)
    np.testing.assert_allclose([w.item() for w in actual],[weights.numpy()@q for q in expected],rtol=1e-9,atol=1e-12)
    control=bias_only_control(z.numpy(),target.numpy(),g.numpy(),weights.numpy(),.1,1/3)
    assert control['after']['kl']<=control['before']['kl'] and control['rankings_changed']==0
