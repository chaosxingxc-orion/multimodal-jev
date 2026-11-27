import torch

from multimodal_jev.tpo_decision_gap import comparison_regret, menu_regret


def test_misorder_signal_and_bias_invariance():
    h = torch.tensor([[0., 0., -1.], [-3., 4., 1.]], dtype=torch.double, requires_grad=True)
    u = torch.tensor([[.55, .45, .1], [.56, .1, .43]], dtype=torch.double)
    gold = torch.zeros(2, dtype=torch.long)
    value = menu_regret(h, u, gold)
    assert torch.allclose(menu_regret(h + 13.5, u, gold), value)
    grad, = torch.autograd.grad(value.sum(), h)
    assert (grad[:, 0] <= -.05 + 1e-12).all()
    assert torch.allclose(grad.sum(1), torch.zeros(2, dtype=torch.double))
    assert torch.autograd.gradcheck(lambda x: menu_regret(x, u, gold), (h,))


def test_target_compatibility_and_saturated_or_absent_evidence():
    p = torch.tensor([.55, .93, 1., 0.], dtype=torch.double)
    n = torch.tensor([.45, .25, 1., 0.], dtype=torch.double)
    gap = torch.tensor([1., 6., -9., 2.], dtype=torch.double, requires_grad=True)
    value = comparison_regret(gap, p, n)
    assert torch.equal(value, torch.zeros_like(value))
    assert torch.equal(torch.autograd.grad(value.sum(), gap)[0], torch.zeros_like(gap))
    h = torch.tensor([[.55, .3, .45], [.77, .1, .2]], dtype=torch.double)
    assert menu_regret(h.logit(), h, torch.tensor([0, 0])).abs().max() < 1e-12


def test_every_remaining_rival_can_take_over_and_ties_split_credit():
    u = torch.tensor([[.6, .35, .3]])
    h = torch.tensor([[0., 1., 1.]], requires_grad=True)
    loss = menu_regret(h, u, torch.tensor([0]))
    grad, = torch.autograd.grad(loss, h)
    assert grad[0, 1] == grad[0, 2] > 0
    assert menu_regret(torch.tensor([[0., -3., 1.]]), u, torch.tensor([0])).allclose(loss)


def test_normalized_risk_bounds_full_menu_failure_without_killing_training_signal():
    from multimodal_jev.tpo_decision_gap import normalized_menu_regret, repair_certificate
    h = torch.tensor([[-1., 2., 0.], [.5, .5, .1], [1.1, 1., .2], [8., 0., 1.]],
                     dtype=torch.double, requires_grad=True)
    u = torch.tensor([[.7, .25, .4]], dtype=torch.double).expand_as(h)
    gold = torch.zeros(4, dtype=torch.long)
    cost = normalized_menu_regret(h, u, gold)
    cert = repair_certificate(h, u, gold)
    failure = h[:, 0] <= h[:, 1:].amax(1)
    assert torch.all(cert + 1e-12 >= failure.double())
    assert cost[0] > cost[1] and torch.isclose(cost[1], torch.tensor(1., dtype=torch.double))
    assert 1 > cert[2] > cert[3] == 0
    assert torch.autograd.grad(cost.sum(), h)[0][0,0] < 0

def test_probability_ray_accounts_for_swapping_competitor_and_probability_support():
    from tools.reports.census_stage2_endpoint_errors import ray_class
    assert ray_class([.25, .75], [.5, .5], 0) == 'feasible_only_after_endpoint'
    assert ray_class([.25, .75], [.5, .875], 0) == 'outside_probability_range'
    assert ray_class([.25, .75, 0], [.5, .625, .625], 0) == 'incompatible_rivals'
    assert ray_class([.5, .625, 0], [.5, .25, .75], 0) == 'feasible_only_before_endpoint'
    assert ray_class([.5, .625], [.25, .625], 0) == 'no_gain_against_an_initial_leader_or_tie'
    assert ray_class([.5, .5], [.75, .25], 0) is None

def test_endpoint_gate_does_not_trade_false_acceptance_for_repair_or_count_ties():
    from tools.reports.verify_stage2_endpoint_population import measure
    gold = torch.tensor([0,0,0,0])
    def scored(rows):
        return torch.tensor(rows,dtype=torch.float).sigmoid().double()
    source = scored([[-1,1],[-1,1],[1,-1],[0,0]])
    candidate = scored([[1,-1],[1,1],[-1,1],[1,-1]])
    cfg = dict(strict_repair_goal=.5, minimum_target_probability_gap=.1,
               positive_brier_tolerance=1.,negative_brier_tolerance=1.,probability_bin_edges=[0.,.5,1.])
    report = measure(source,candidate,gold,dict(a=1.,b=0.),cfg)
    assert report['transition_counts']['wrong'] == {'wrong':0,'tie':1,'correct':1}
    assert report['transition_counts']['tie']['correct'] == 1
    assert report['gates']['strict_repairs'] and not report['gates']['previously_correct_protection']
    assert not report['all_source_gates_pass'] and report['failure_rate_bound_with_rounding'] >= .5
