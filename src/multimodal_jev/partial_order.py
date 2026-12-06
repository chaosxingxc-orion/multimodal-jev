"""Anchor-centred episodes. The top set is observed; its internal order is latent."""
from itertools import permutations
from functools import lru_cache
import math

import torch
import torch.nn.functional as F


def positive_consistency(pos):
    """One-sided KL(Ber(t) || Ber(p)); the second strongest positive sets t."""
    teacher = pos.detach().topk(2, dim=1).values[:, 1:2]
    t = teacher.sigmoid()
    # Difference of cross entropies; finite even when sigmoid rounds to 0 or 1.
    kl = t * (F.softplus(-pos) - F.softplus(-teacher)) + (
        1 - t) * (F.softplus(pos) - F.softplus(teacher))
    return torch.where(pos < teacher, kl, 0.).mean(1)


@lru_cache(maxsize=8)
def _orders(n, device):
    return torch.tensor(list(permutations(range(n))), device=device)


def log_success(pos, neg, temperature):
    """Exact PL mass of the unordered positive prefix; marginalise the whole tail."""
    a, b = pos / temperature, neg / temperature
    perm = a[:, _orders(a.shape[1], a.device)]
    # At each draw, all negatives and the not-yet-chosen positives remain.
    rest = torch.logcumsumexp(perm.flip([-1]), dim=-1).flip([-1])
    den = torch.logaddexp(rest, b.logsumexp(1)[:, None, None])
    return (perm - den).sum(-1).logsumexp(1)


def expected_reward_loss(pos, neg, temp, log_q, alpha):
    """1 - E[R | nominated group]; use complementary probabilities near success."""
    pair_error = ((neg[:, None, :] - pos[:, :, None]) / temp).sigmoid().mean((1, 2))
    return alpha * (-log_q.expm1()) + (1 - alpha) * pair_error


def logit_margin_nce(good, bad, margin, temperature, penalty):
    """Local softmax on raw logits. Only the margin deficit uses probabilities."""
    good, bad = good.unsqueeze(-1), bad.unsqueeze(1)
    deficit = F.relu(margin - (good.sigmoid() - bad.sigmoid()))
    delta = (bad - good + penalty * deficit) / temperature
    return F.softplus(delta.logsumexp(-1))


def all_pairs_margin(pos, neg, margin):
    """Per-anchor mean over every positive × negative, including satisfied pairs."""
    # sigmoid(u)-sigmoid(v) >= m iff m*exp(-u)+(1+m)*exp(v-u)+m*exp(v) <= 1-m.
    u, v = pos.unsqueeze(2), neg.unsqueeze(1)
    a, b, c = torch.broadcast_tensors(math.log(margin)-u, math.log1p(margin)+v-u,
                                       math.log(margin)+v)
    excess = torch.stack((a,b,c), dim=-1).logsumexp(-1) - math.log1p(-margin)
    return excess.relu().mean((1,2))


@torch.no_grad()
def margin_hits(pos, neg, margin):
    """Counts on deployed probabilities, not the training surrogate."""
    hits = pos.sigmoid().unsqueeze(2) - neg.sigmoid().unsqueeze(1) >= margin
    return torch.stack((hits.sum(), hits.flatten(1).all(1).sum()))


def components(z, cfg):
    m, k = cfg['anchor_only_recordings_per_label'], cfg['top_k']
    pos, cards, audio = z.split([m, k, (m - 1) * k], dim=1)
    p = pos.sigmoid()
    margin, temp = cfg['margin'], cfg['contrast_temperature']
    def nce(good, bad):
        return F.softplus(((bad.sigmoid() + margin) / temp).logsumexp(1, keepdim=True) - good / temp)
    independent_margin = cfg.get('margin_mode') == 'all_pairs_log_hinge'
    if independent_margin:
        def raw_nce(good, bad):
            return F.softplus((bad/temp).logsumexp(1,keepdim=True) - good/temp)
        contrast = (raw_nce(pos[:, :1], cards)[:, 0] + raw_nce(pos, audio).mean(1)) / 2
    elif cfg.get('contrast_space', 'legacy_probability') == 'raw_logits':
        args = margin, temp, cfg['probability_deficit_logit_scale']
        contrast = (logit_margin_nce(pos[:, :1], cards, *args)[:, 0]
                    + logit_margin_nce(pos, audio, *args).mean(1)) / 2
    elif cfg.get('contrast_space', 'legacy_probability') == 'legacy_probability':
        contrast = (nce(p[:, :1], cards)[:, 0] + nce(p, audio).mean(1)) / 2
    else:
        raise ValueError('unknown contrast_space')
    neg = torch.cat([cards, audio], 1)
    temp = cfg['rank_temperature']
    log_q = log_success(pos, neg, temp)
    terms = contrast, positive_consistency(pos), -log_q
    if cfg['training_credit'] == 'expected_partial_order_pl':
        terms = *terms, expected_reward_loss(pos, neg, temp, log_q, cfg['complete_reward_share'])
        if 'select_role_weights' in cfg:
            w = cfg['select_role_weights']
            # Each sampled role has its own denominator, independent of top_k.
            absolute = (w['positive'] * F.softplus(-pos).mean(1)
                        + w['wrong_card'] * F.softplus(cards).mean(1)
                        + w['wrong_audio'] * F.softplus(audio).mean(1))
            terms = *terms, absolute
            if independent_margin:
                return *terms, all_pairs_margin(pos, neg, margin)
    return terms
