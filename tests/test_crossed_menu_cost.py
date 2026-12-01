import pytest
import torch

from multimodal_jev.positive_select_objective import crossed_margin_cost


def extra(z, scope):
    cfg = dict(false_accept_probability=.8, false_accept_weight=1., probability_margin=.3)
    labels = torch.tensor([[0, 1]])
    options = dict(audio_swap=True, false_accept_scope=scope)
    return (crossed_margin_cost(z, labels, cfg, dict(options, false_accept_cost=True))
            - crossed_margin_cost(z, labels, cfg, dict(options, false_accept_cost=False)))


def test_gold_never_penalized_and_inactive_rows_have_zero_subgradient():
    p = torch.tensor([[[.99,.2,.1], [.3,.99,.12]]],dtype=torch.float64)
    z = p.logit().requires_grad_()
    value = extra(z, 'menu_exceedances')
    assert value.item() == 0.
    assert torch.equal(torch.autograd.grad(value,z)[0], torch.zeros_like(z))


def test_single_violation_preserves_old_cost_and_gradient_then_new_rival_gets_credit():
    p = torch.tensor([[[.99,.95,.1], [.96,.99,.12]]],dtype=torch.float64)
    z = p.logit().requires_grad_()
    a,b = (extra(z, mode) for mode in ('menu_exceedances','crossed_cells'))
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(torch.autograd.grad(a,z)[0],torch.autograd.grad(b,z)[0])
    p[0,0,2] = .999
    z = p.logit().requires_grad_()
    new = torch.autograd.grad(extra(z,'menu_exceedances'),z)[0]
    old = torch.autograd.grad(extra(z,'crossed_cells'),z)[0]
    assert old[0,0,2] == 0 and new[0,0,2] > 0
    assert new[0,0,1] > 0 and new[0,0,0] == 0
    assert float(torch.linalg.vector_norm(new[0,0])) <= .5
    with pytest.raises(ValueError):
        extra(z,'bad-scope')
