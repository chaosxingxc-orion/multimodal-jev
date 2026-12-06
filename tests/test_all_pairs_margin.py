import json
from pathlib import Path

import pytest
import torch

from multimodal_jev.cartesian_harness import active_terms, objective, validate
from multimodal_jev.partial_order import all_pairs_margin, margin_hits


CFG = json.loads(Path('configs/experiments/jev-217-joint-template-v2-all-pairs.json').read_text())['recording_topk']


def test_margin_identifies_probability_violations_even_at_saturation():
    axis = torch.tensor([-1000., -10., -1., 0., 1., 10., 1000.], dtype=torch.double)
    u, v = (t.reshape(-1,1).clone().requires_grad_() for t in torch.meshgrid(axis, axis, indexing='ij'))
    losses = all_pairs_margin(u, v, .3)
    active = (u.sigmoid()-v.sigmoid() < .3).flatten()
    assert torch.equal(losses > 0, active)
    gu, gv = (g.flatten() for g in torch.autograd.grad(losses.sum(), (u,v)))
    assert torch.isfinite(losses).all() and (gu <= 0).all() and (gv >= 0).all()
    assert ((gv-gu)[active] >= 1-1e-10).all()
    assert (gu[~active] == 0).all() and (gv[~active] == 0).all()


def test_cross_axis_credit_and_global_denominator_in_joint_trainer():
    validate(CFG,68)
    # Only the weakest non-anchor positive vs the first two wrong cards violates.
    p = [.99,.8,.99,.99,.65,.55]+[.1]*10
    z = torch.tensor([p,[.99]*4+[.1]*12], dtype=torch.double).logit().requires_grad_()
    parts, loss = objective(z, CFG, 2, template_loss=z.new_tensor(0.))
    terms = dict(zip(active_terms(CFG),parts,strict=True))
    assert margin_hits(z[:,:4],z[:,4:],.3).tolist() == [94,1]
    singles = sum(all_pairs_margin(z[:1,1:2], z[:1,i:i+1], .3) for i in (4,5))
    torch.testing.assert_close(terms['all_pairs_margin'], singles.squeeze()/96)
    g, = torch.autograd.grad(terms['all_pairs_margin'], z, retain_graph=True)
    assert g[0,1]<0 and (g[0,4:6]>0).all() and torch.count_nonzero(g)==3
    torch.testing.assert_close(loss,sum(CFG['weights'][k]*v for k,v in terms.items()))
    plain = dict(CFG,margin=.1)
    assert objective(z,plain,2,template_loss=z.new_tensor(0.))[0][0] == terms['contrast']
    assert torch.isfinite(torch.autograd.grad(loss,z)[0]).all()
    assert margin_hits(z[:0,:4],z[:0,4:],.3).tolist()==[0,0]
    with pytest.raises(ValueError):
        validate(dict(CFG,probability_deficit_logit_scale=1.),68)


def test_ablation_preserves_gradient_of_every_unedited_term():
    parent = json.loads(Path('configs/experiments/jev-217-joint-template-v3-joint-exclusion-micro96-formal.json').read_text())['recording_topk']
    plain = json.loads(Path('configs/experiments/jev-217-no-cf-micro96-formal.json').read_text())['recording_topk']
    validate(plain,68)
    z = torch.linspace(-2,2,32,dtype=torch.double).reshape(2,16).requires_grad_()
    edit = z.square().mean()
    _,old = objective(z,parent,2,template_loss=edit)
    _,new = objective(z,plain,2)
    torch.testing.assert_close(old-new,parent['weights']['paired_template']*edit)
    grads=[torch.autograd.grad(t,z,retain_graph=True)[0] for t in (old,new,edit)]
    torch.testing.assert_close(grads[0]-grads[1],parent['weights']['paired_template']*grads[2])
    with pytest.raises(ValueError):
        objective(z,plain,2,template_loss=edit)
