"""Decision utility on frozen membership targets for trusted single-gold supervision."""
import torch
from torch.nn import functional as F


def comparison_regret(gap, positive, negative):
    """One-sided log-score regret. Targets are probabilities, gap is in log odds."""
    positive, negative = positive.detach(), negative.detach()
    win = positive * (1 - negative)
    lose = negative * (1 - positive)
    mass = win + lose
    safe_mass = torch.where(mass > 0, mass, torch.ones_like(mass))
    entropy_term = torch.xlogy(win, win / safe_mass) + torch.xlogy(lose, lose / safe_mass)
    regret = entropy_term - win * F.logsigmoid(gap) - lose * F.logsigmoid(-gap)
    # If the requested odds have already been attained, do not pull them back.
    return torch.where(mass * gap.sigmoid() < win, regret.clamp_min(0), torch.zeros_like(gap))


def menu_regret(log_odds, target, gold):
    """The live strongest rival may change; the frozen soft target stays fixed."""
    gold_col = gold[:, None]
    others = F.one_hot(gold, log_odds.shape[-1]).bool()
    gap = (log_odds.gather(1, gold_col).squeeze(1)
           - log_odds.masked_fill(others, -torch.inf).amax(1))
    positive = target.gather(1, gold_col).squeeze(1)
    negative = target.masked_fill(others, -torch.inf).amax(1)
    return comparison_regret(gap, positive, negative)


def normalized_menu_regret(log_odds, target, gold):
    """Differentiable menu penalty per hard row. Normalize by its frozen decision-boundary cost."""
    positive = target.gather(1, gold[:, None]).squeeze(1)
    negative = target.masked_fill(F.one_hot(gold, target.shape[-1]).bool(), -torch.inf).amax(1)
    if not (positive > negative).all():
        raise ValueError('strict target margins required for a repair certificate')
    bound = comparison_regret(torch.zeros_like(positive), positive, negative)
    if not torch.isfinite(bound).all() or not (bound > 0).all():
        raise ValueError('boundary regret not numerically resolved')
    return menu_regret(log_odds, target, gold) / bound


def repair_certificate(log_odds, target, gold):
    """Tighter reporting bound. Keep the unclipped loss for optimization."""
    return normalized_menu_regret(log_odds, target, gold).clamp(max=1)


def graph_regret(log_odds, target, gold, anchors, partners):
    """Both same-card audio comparisons for each indexed edge; no extra member exposure."""
    a, b = gold[anchors], gold[partners]
    pos = torch.stack((log_odds[anchors, a], log_odds[partners, b]), 1)
    neg = torch.stack((log_odds[partners, a], log_odds[anchors, b]), 1)
    p = torch.stack((target[anchors, a], target[partners, b]), 1)
    n = torch.stack((target[partners, a], target[anchors, b]), 1)
    return comparison_regret(pos - neg, p, n)
