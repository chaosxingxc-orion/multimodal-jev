"""Cross-view card retrieval and exact expected return for a pair of binary decisions."""
import math

import torch
import torch.nn.functional as F


SUPERVISED = ('positive', 'negative', 'card_gap', 'audio_gap', 'consistency', 'protection', 'text')
TERMS = (*SUPERVISED, 'rl')


def effective_weights(cfg):
    mix = cfg['mix']
    if (set(mix) != {'supervised', 'rl'} or not all(math.isfinite(v) and v > 0 for v in mix.values())
            or not math.isclose(sum(mix.values()), 1.)):
        raise ValueError('invalid supervised/RL credit')
    weights = cfg['supervised']
    if set(weights) != set(SUPERVISED) or not all(math.isfinite(v) and v > 0 for v in weights.values()):
        raise ValueError('invalid within-group credit')
    return {**{k: mix['supervised'] * weights[k] / sum(weights.values()) for k in SUPERVISED},
            'rl': mix['rl']}


def paired_objective(vectors, temperature, valid):
    u, v = vectors.float().chunk(2)
    if temperature <= 0 or valid.shape != (len(u), len(v)) or not valid.diagonal().all():
        raise ValueError('invalid full-menu mask or temperature')
    scores = (F.normalize(u) @ F.normalize(v).T / temperature).masked_fill(~valid, -torch.inf)
    forward, reverse = scores.log_softmax(1), scores.T.log_softmax(1)
    loss = -(forward.diagonal() + reverse.diagonal()).mean() / 2
    return loss, (forward.detach().exp() + reverse.detach().exp()) / 2


def expected_regret(x, y, q, cfg):
    a, b, g = (cfg[k] for k in ('positive', 'reject', 'reference_weighted_joint'))
    # 1 - normalized expected reward, using the complementary event directly.
    return (a*(1-x) + b*y + g*q*((1-x)+x*y)) / (a+b+g*q)


def anchor_terms(e, scores, hard, edits, cfg):
    """edits holds ((anchor,A0), (anchor,A1), (witness,A0), (witness,A1), frozen q)."""
    x, y = e.anchor, e.gold
    pos = [(x,y), *((v,y) for v in e.positives), *((v,b) for v,b in e.rivals)]
    negatives = [*((x,b) for b in hard), *(k for v,b in e.rivals for k in ((v,y),(x,b)))]
    pos.extend(ap for _,ap,_,_,_ in edits)
    negatives.extend(bn for _,_,_,bn,_ in edits)
    def stack(keys):
        return torch.stack([scores[k].float() for k in dict.fromkeys(keys)])
    plus, minus = stack(pos), stack(negatives)
    zero = plus.new_zeros(())
    def mean(terms):
        return torch.stack(terms).mean() if terms else zero
    def gap(positive, negative):
        return (cfg['probability_margin']-positive+negative.max()).relu().square().mean()
    rivals = list(dict.fromkeys([*hard, *(b for _,b in e.rivals)]))
    card = [gap(plus[0].sigmoid(), stack([(x,b) for b in rivals]).sigmoid())]
    audio = []
    matched = stack([(x,y), *((v,y) for v in e.positives)])
    if e.rivals:
        audio.append(gap(matched.sigmoid(), stack([(v,y) for v,_ in e.rivals]).sigmoid()))
    for v,b in e.rivals:
        good = scores[v,b].float().sigmoid()
        card.append(gap(good, scores[v,y].float().sigmoid()))
        audio.append(gap(good, scores[x,b].float().sigmoid()))
    protection, rl = [], []
    for a0,a1,b0,b1,q in edits:
        pa0,pa1,pb0,pb1 = [scores[k].float().sigmoid() for k in (a0,a1,b0,b1)]
        protection.append((pa0.detach()-pa1).relu().square())
        audio.append(gap(pa1,pb1))
        rl.append(expected_regret(pa1,pb1,q,cfg))
    target = matched.detach().max()
    consistency = (target.sigmoid()*(F.logsigmoid(target)-F.logsigmoid(matched))
                   + (-target).sigmoid()*(F.logsigmoid(-target)-F.logsigmoid(-matched))).mean()
    return torch.stack([F.softplus(-plus).mean(), F.softplus(minus).mean(), mean(card),
                        mean(audio), consistency, mean(protection), zero, mean(rl)])
