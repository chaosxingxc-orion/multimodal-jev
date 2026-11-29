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
