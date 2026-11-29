import itertools
import json
from pathlib import Path

import pytest
import torch

from multimodal_jev.context_counterfactual_rl import PairReward, expected_pair_reward, mixed_actor_terms


CONFIG = Path(__file__).parents[1] / 'configs/experiments/JEV-213-stage2-counterfactual-rl-v1.json'
SPEC = PairReward(**json.loads(CONFIG.read_text())['reward'])


@pytest.mark.parametrize('ys', list(itertools.product((False, True), repeat=2)))
def test_expected_value_and_policy_gradient_against_all_four_actions(ys):
    z = torch.tensor([[1.3, -1.8]], dtype=torch.float64, requires_grad=True)
    r = z.detach().clone().requires_grad_()
    y = torch.tensor([ys])
    loss, metrics = expected_pair_reward(z, r, y, SPEC)
    p = z.detach().sigmoid()[0]
    exact, gradient = 0., torch.zeros_like(p)
    for action in itertools.product((False, True), repeat=2):
        a = torch.tensor(action)
        pi = torch.where(a, p, 1-p).prod()
        correct = (a == y[0]).double()
        reward = SPEC.member * correct.mean() + SPEC.both * correct.prod()
        exact += pi * reward
        gradient += pi * reward * (a.double() - p)
    torch.testing.assert_close(loss[0], -exact)
    loss.sum().backward()
    torch.testing.assert_close(z.grad[0], -gradient)
    assert r.grad is None and metrics['both_correct'].item() > 0
    assert torch.equal(z.grad[0] < 0, y[0])


def test_swapping_action_direction_or_holding_both_wrong_is_not_rewarded():
    for ys in ([True, False], [False, False]):
        y = torch.tensor([ys])
        left = (2*y.double()-1)*10
        _, good = expected_pair_reward(left, left, y, SPEC)
        _, wrong = expected_pair_reward(-left, -left, y, SPEC)
        assert good['both_correct'] > .99 and wrong['both_correct'] < .001


def test_split_updates_masks_and_disabled_branch():
    z = torch.tensor([[1., -.4], [.8, -.2], [float('nan'), 0.]])
    r = z.detach().clone()
    y = torch.tensor([[False, True], [True, True], [False, False]])
    a = torch.tensor([.7, .3, 100.])
    mask = torch.tensor([True, True, False])
    cf = torch.tensor([False, True, False])
    def part(ix, weight):
        return mixed_actor_terms(a[ix], mask[ix], z[ix], r[ix], y[ix], cf[ix], SPEC, weight, (2, 1))
    torch.testing.assert_close(part(slice(None), .4), part(slice(1), .4) + part(slice(1, None), .4))
    torch.testing.assert_close(part(slice(None), 0.), torch.tensor(.5))
    with pytest.raises(ValueError):
        expected_pair_reward(z, r, y, SPEC)


def test_regularizer_is_actor_to_frozen_reference_not_an_extra_target():
    z = torch.tensor([[2., -3.]], dtype=torch.float64, requires_grad=True)
    r = torch.tensor([[.2, .7]], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([[True, False]])
    loss, _ = expected_pair_reward(z, r, y, SPEC)
    unregularized, _ = expected_pair_reward(z, r, y, PairReward(SPEC.member, SPEC.both, 0))
    delta_grad, = torch.autograd.grad((loss-unregularized).sum(), z)
    p = z.detach().sigmoid()
    torch.testing.assert_close(delta_grad, SPEC.reference_kl / 2 * p * (1-p) * (z.detach()-r.detach()))


def test_two_draw_brier_credit_by_exhaustive_actions():
    # Independent draws in each world grant the secondary reward if either draw is correct.
    y = torch.tensor([[False, True]])
    z = torch.tensor([[3., -2.]], dtype=torch.double, requires_grad=True)
    settings = PairReward(member=.8, both=0., reference_kl=0., brier=.2)
    loss, _ = expected_pair_reward(z, z.detach(), y, settings)
    p = z.sigmoid().view(2)
    exact = 0.
    for action in itertools.product((False, True), repeat=4):
        a = torch.tensor(action).view(2,2)
        correct = a == y.T
        weight = torch.where(a, p[:,None], 1-p[:,None]).prod()
        exact += weight*(settings.member*correct[:,0].double().mean()
                         + settings.brier*correct.any(-1).double().mean())
    torch.testing.assert_close(loss[0], -exact)
    torch.testing.assert_close(torch.autograd.grad(loss.sum(), z)[0],torch.autograd.grad(-exact, z)[0])


def test_unique_anchor_weight_when_one_audio_has_many_versions():
    z = torch.tensor([[.2, -.4], [2., -1.]], dtype=torch.double, requires_grad=True)
    y = torch.tensor([[True, False], [False, True]])
    base = torch.tensor([1.], dtype=torch.double)
    def calc(ix, counts):
        return mixed_actor_terms(base, torch.ones(1,dtype=torch.bool), z[ix], z[ix].detach(),
                                 y[ix],torch.ones(len(ix),dtype=torch.bool), SPEC, .2,(1,2),
                                 groups_per_anchor=torch.tensor(counts))
    left = calc([0,1], [1,1])
    duplicated = calc([0,0,0,1], [3,3,3,1])
    torch.testing.assert_close(left, duplicated)
    torch.testing.assert_close(torch.autograd.grad(left,z)[0], torch.autograd.grad(duplicated,z)[0])
    with pytest.raises(ValueError):
        calc([0,1], [0,1])


def test_v2_config_consumes_evidence_and_weights_each_branch_once():
    import hashlib
    from multimodal_jev.context_counterfactual_rl import configured_anchor_loss
    root = CONFIG.parents[2]
    cfg = json.loads((CONFIG.parent/'JEV-213-stage2-counterfactual-rl-v2.json').read_bytes())
    raw = (root/cfg['credit_evidence']['report']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == cfg['credit_evidence']['sha256']
    evidence = json.loads(raw)
    assert cfg['actor_mixture']['counterfactual_loss_weight'] == evidence['cf_weight']
    assert all(cfg['reward'][k] == evidence['selected'][k] for k in ('member','both','brier'))
    z = torch.tensor([[.7, -1.]])
    mask = torch.tensor([True])
    y = torch.tensor([[False,True]])
    spec = PairReward(**cfg['reward'])
    l,_ = expected_pair_reward(z, z, y, spec)
    got = configured_anchor_loss(cfg, torch.tensor([2.]),mask,z,z,y,mask,(1,1),torch.tensor([1]))
    torch.testing.assert_close(got, (2*cfg['actor_mixture']['ordinary_loss_weight']
                                    + evidence['cf_weight']*l).squeeze())
