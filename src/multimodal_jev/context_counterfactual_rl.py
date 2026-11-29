"""Exact expected reward of two independent single-card Bernoulli decisions."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class PairReward:
    member: float
    both: float
    reference_kl: float
    brier: float = 0.0

    def __post_init__(self):
        if (not all(type(x) in (int, float) and math.isfinite(x) for x in vars(self).values())
                or self.member <= 0 or min(self.both, self.reference_kl, self.brier) < 0):
            raise ValueError("invalid pair reward weights")


def expected_pair_reward(logits, reference_logits, outcomes, settings):
    """One loss per audited pair, before real-group masking and DP reduction.

    Columns are two rules for the SAME audio. Unknown outcomes must not be filled
    with false. References are logits on those exact two inputs, detached.
    """
    if (logits.ndim != 2 or logits.shape[1] != 2 or reference_logits.shape != logits.shape
            or outcomes.shape != logits.shape or not logits.is_floating_point()
            or not reference_logits.is_floating_point() or outcomes.dtype != torch.bool
            or logits.device != outcomes.device or logits.device != reference_logits.device):
        raise ValueError("expected paired logits, matching reference and complete boolean outcomes")
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    z = logits.to(dtype)
    ref = reference_logits.detach().to(dtype)
    # logsigmoid(-z) is stable even when sigmoid(z) rounds to one.
    if not (torch.isfinite(z).all() and torch.isfinite(ref).all()):
        raise ValueError("expected finite actor and reference")
    s = torch.where(outcomes, z, -z).sigmoid()
    # Closed-form sum over 00, 01, 10, 11, not four additional forwards.
    member = s.mean(-1)
    joint = s.prod(-1)
    # For each world, two independent actions: reward one unless BOTH miss.
    # 1 - (1-s)^2 = s(2-s); evaluate without cancellation or extra forwards.
    brier_skill = (s * (2 - s)).mean(-1)
    reward = settings.member * member + settings.both * joint + settings.brier * brier_skill
    kl = (z.sigmoid() * (F.logsigmoid(z) - F.logsigmoid(ref))
          + (-z).sigmoid() * (F.logsigmoid(-z) - F.logsigmoid(-ref))).mean(-1)
    return -reward + settings.reference_kl * kl, {
        "expected_reward": reward.detach(), "member_correct": member.detach(),
        "both_correct": joint.detach(), "brier_utility": brier_skill.detach(), "reference_kl": kl.detach(),
    }


def mixed_actor_terms(ordinary_loss, ordinary_mask, pair_logits, reference_logits,
                      outcomes, pair_mask, settings, pair_weight, global_counts, *,
                      groups_per_anchor=None):
    """Local numerators over global A/CF counts; sum microbatches/ranks once.

    Caller compensates DDP gradient averaging exactly once, as in the A actor.
    Only admitted visible pairs are evaluated. Masked rows may be unknown.
    """
    if (ordinary_loss.ndim != 1 or ordinary_mask.shape != ordinary_loss.shape
            or ordinary_mask.dtype != torch.bool or pair_mask.dtype != torch.bool
            or pair_mask.shape != (len(pair_logits),) or type(pair_weight) not in (int, float)
            or not math.isfinite(pair_weight) or pair_weight < 0
            or len(global_counts) != 2 or any(type(n) != int or n < 0 for n in global_counts)):
        raise ValueError("invalid masks, group counts or mixture weight")
    a, c = global_counts
    if groups_per_anchor is None:
        mass = pair_mask.sum().item()
        inverse = None
    else:
        # Counts come from the complete logical update, not this rank/microbatch.
        # c then means unique admitted anchors, not the number of groups.
        if (groups_per_anchor.shape != pair_mask.shape or groups_per_anchor.device != pair_mask.device
                or groups_per_anchor.dtype != torch.long or (groups_per_anchor[pair_mask] < 1).any()):
            raise ValueError("invalid global group multiplicities")
        inverse = groups_per_anchor[pair_mask].double().reciprocal()
        mass = inverse.sum().item()
    if ordinary_mask.sum().item() > a or mass > c + 1e-10 * max(1, c) or not a:
        raise ValueError("invalid global denominators")
    ordinary = ordinary_loss[ordinary_mask].sum() / a
    if not pair_weight or not c or not pair_mask.any():
        return ordinary
    losses, _ = expected_pair_reward(pair_logits[pair_mask], reference_logits[pair_mask],
                                     outcomes[pair_mask], settings)
    if inverse is not None:
        losses = losses * inverse.to(losses)
    return ordinary + (pair_weight / c) * losses.sum()


def configured_anchor_loss(config, ordinary_loss, ordinary_mask, pair_logits,
                           reference_logits, outcomes, pair_mask, global_anchor_counts,
                           groups_per_anchor):
    """Configured v2 contribution. Both global denominators count unique audio anchors."""
    if (config['schema'] != 'jev-stage2-counterfactual-reward-candidate-v2'
            or config['actor_normalization'] != 'global_unique_anchors_per_branch'
            or groups_per_anchor is None):
        raise ValueError("v2 requires global unique-anchor normalization")
    mixture = config['actor_mixture']
    weight = mixture['ordinary_loss_weight']
    if type(weight) not in (int, float) or not math.isfinite(weight) or weight <= 0:
        raise ValueError("invalid ordinary loss weight")
    return mixed_actor_terms(weight * ordinary_loss, ordinary_mask, pair_logits, reference_logits,
                             outcomes, pair_mask, PairReward(**config['reward']),
                             mixture['counterfactual_loss_weight'], global_anchor_counts,
                             groups_per_anchor=groups_per_anchor)
