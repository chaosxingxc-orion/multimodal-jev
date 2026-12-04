"""Source-only instance proposals and directed class confusion for contract Select."""
from .matched_retrieval import class_log_prior, proposal_score, wrong_ranks
from bisect import bisect_left
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
import torch.nn.functional as F


TERMS = ('positive', 'negative', 'card_gap', 'audio_gap', 'consistency', 'counterfactual')


@dataclass
class Episode:
    anchor: int
    gold: int
    positives: list
    rivals: list            # (recording, gold of that recording)
    candidates: list
    witnesses: dict         # candidate -> true recording for edited-card protection


class Sampler:
    def __init__(self, scores, gold, groups, hashes, config, *, prototype=None):
        self.scores, self.gold = scores, gold
        self.groups, self.hashes = groups, hashes
        self.cfg = config
        self.members = [np.flatnonzero(gold == k) for k in range(scores.shape[1])]
        self.present = np.array([len(rows) > 0 for rows in self.members])
        self.prototype = prototype
        if ('matched_retrieval' in config) != (prototype is not None):
            raise ValueError('matched sampler requires its bound prototype')
        if prototype is None:
            self.ema = np.stack([scores[rows].mean(0) if len(rows) else np.zeros(scores.shape[1])
                                 for rows in self.members]).astype(np.float64)
        else:
            self.instance = wrong_ranks(scores, gold)
            winners = np.argsort(self.instance, axis=1)[:, :config['hard_cards']]
            counts = np.zeros((scores.shape[1], scores.shape[1]))
            np.add.at(counts,(gold[:,None],winners),1)
            self.log_prior = class_log_prior(counts,np.bincount(gold,minlength=len(counts)),
                                             config['matched_retrieval']['prior_strength'])
        self.history = {}

    def update(self, observations):
        if self.prototype is not None:
            raise ValueError("wrong-card scores cannot update matched prototypes")
        sums = np.zeros_like(self.ema)
        counts = np.zeros_like(sums)
        for uid, cards, probs, step in observations:
            y = self.gold[uid]
            sums[y, cards] += probs
            counts[y, cards] += 1
            self.history[uid] = (step, sorted(zip(cards, probs), key=lambda x: (-x[1], x[0])))
        seen = counts > 0
        rate = 1 - self.cfg['ema_decay']
        self.ema[seen] += rate * (sums[seen] / counts[seen] - self.ema[seen])

    def draw(self, uid, seed, epoch):
        rng = np.random.default_rng([seed, epoch, uid])
        cfg = self.cfg
        y = int(self.gold[uid])
        order = np.argsort(-self.scores[uid], kind='stable').tolist()
        if self.prototype is not None:
            score = proposal_score(self.instance[uid], self.prototype.similarity[y], self.log_prior[y],
                                   cfg['matched_retrieval']['weights'])
            order = np.argsort(-score,kind='stable').tolist()
        elif uid in self.history:
            _, recent = self.history[uid]
            # Retain current winners and refresh the remainder from the class proposal.
            order = list(dict.fromkeys([*(k for k,_ in recent[:cfg['hard_cards']]),
                                        *np.argsort(-self.ema[y],kind='stable').tolist(), *order]))
        candidates = [k for k in order if k != y][:cfg['candidate_cards']]
        used = {self.hashes[uid]}
        seen_groups = {self.groups[uid]}

        def take(label, focus=None):
            rows = self.members[label]
            if not len(rows):
                return None
            # Prefer distinct groups; rare classes can fall back to distinct audio.
            pool = rows[~np.isin(self.groups[rows], list(seen_groups))]
            if not len(pool):
                pool = rows
            pool = pool[~np.isin(self.hashes[pool],list(used))]
            if not len(pool):
                return None
            if focus is not None and rng.random() < cfg['hard_audio_fraction']:
                top = min(len(pool), cfg['audio_shortlist'])
                pool = pool[np.argsort(-self.scores[pool,focus],kind='stable')[:top]]
            row = int(rng.choice(pool))
            used.add(self.hashes[row])
            seen_groups.add(self.groups[row])
            return row

        positives = [u for _ in range(cfg['positive_audio']) if (u := take(y)) is not None]
        # Incoming: true class B, erroneous acceptance of the anchor card A.
        classes = np.flatnonzero(self.present & (np.arange(len(self.members)) != y))
        sim = self.ema[classes,y] if self.prototype is None else self.prototype.similarity[y,classes]
        z = sim / cfg['ema_temperature']
        weights = np.exp(z-z.max())
        draws = rng.choice(classes, size=min(len(classes),cfg['negative_audio']),
                           replace=False,p=weights/weights.sum())
        rivals = [(u,int(b)) for b in draws if (u := take(b, y)) is not None]
        witnesses = {b:u for u,b in rivals}
        for b in candidates:
            if b not in witnesses and (u := take(b)) is not None:
                witnesses[b] = u
        return Episode(uid,y,positives,rivals,candidates,witnesses)


def main_pairs(e):
    x,y = e.anchor,e.gold
    return list(dict.fromkeys([(x,y), *((u,y) for u in e.positives),
                               *((x,b) for b in e.candidates),
                               *(pair for u,b in e.rivals for pair in ((u,b),(u,y),(x,b)))]))


def choose(e, values, count, edits):
    probs = values.detach().float().sigmoid().cpu().tolist()
    order = sorted(zip(e.candidates,probs), key=lambda k:(-k[1],k[0]))
    hard = [b for b,_ in order[:count]]
    cf = next((b for b in hard if (b,e.gold) in edits and b in e.witnesses),None)
    return hard,cf,probs


def cf_pairs(e, b):
    if b is None:
        return []
    # B's full card explicitly excludes A. Intervene on that clause alone.
    return [(e.anchor,(b,e.gold)), (e.witnesses[b],b), (e.witnesses[b],(b,e.gold))]


def losses(e, logits, hard, cf, cfg):
    x,y = e.anchor,e.gold
    pos = list(dict.fromkeys([(x,y), *((u,y) for u in e.positives), *((u,b) for u,b in e.rivals)]))
    neg = list(dict.fromkeys([*((x,b) for b in hard), *(pair for u,b in e.rivals for pair in ((u,y),(x,b)))]))
    stack = lambda keys: torch.stack([logits[k].float() for k in keys])
    plus,minus = stack(pos),stack(neg)
    zero = plus.new_zeros(())
    def gap(good, bad):
        return (cfg['probability_margin']-good.sigmoid()+bad.sigmoid().amax()).relu().square().mean()
    card = [gap(plus[:1],stack([(x,b) for b in set(hard).union(b for _,b in e.rivals)]))]
    card += [gap(stack([(u,b)]),stack([(u,y)])) for u,b in e.rivals]
    audio = []
    a_pos = stack([(u,y) for u in [x,*e.positives]])
    if e.rivals:
        audio.append(gap(a_pos,stack([(u,y) for u,_ in e.rivals])))
        audio.extend(gap(stack([(u,b)]),stack([(x,b)])) for u,b in e.rivals)
    teacher = a_pos.detach().max()
    q = teacher.sigmoid()
    consistency = (q*(F.logsigmoid(teacher)-F.logsigmoid(a_pos)) +
                   (1-q)*(F.logsigmoid(-teacher)-F.logsigmoid(-a_pos))).mean()
    counterfactual = zero
    if cf is not None:
        without, true_full, true_without = [logits[k].float() for k in cf_pairs(e,cf)]
        edited = logits[x,cf].float().sigmoid()
        target = torch.minimum(without.detach().sigmoid(),edited.new_tensor(cfg['cf_ceiling']))
        protect = (true_without.detach().sigmoid()-true_full.sigmoid()).relu().square()
        counterfactual = (edited-target).relu().square() + F.softplus(-true_full) + protect
    return torch.stack((F.softplus(-plus).mean(),F.softplus(minus).mean(),torch.stack(card).mean(),
                        torch.stack(audio).mean() if audio else zero,consistency,counterfactual))


def bucket_stream(order, draw, length, bounds, micros, world, limit):
    pools = [[] for _ in micros]
    for uid in order:
        e = draw(int(uid))
        size = length(e)
        if size > limit:
            raise ValueError('episode exceeds context limit')
        bucket = bisect_left(bounds,size)
        pools[bucket].append(e)
        if len(pools[bucket]) == micros[bucket]*world:
            batch,pools[bucket] = pools[bucket],[]
            yield bucket,batch
    for bucket, batch in enumerate(pools):
        if batch:
            yield bucket,batch


def roster_digest(ids):
    return sha256('\n'.join(sorted(ids)).encode()).hexdigest()


def validate(cfg):
    for k in ('hard_cards','candidate_cards','positive_audio','negative_audio','audio_shortlist',
              'audit_one_in','forward_row_cap'):
        if type(cfg[k]) is not int or cfg[k]<1:
            raise ValueError(f'invalid count: {k}')
    if not (cfg['hard_cards']<=cfg['candidate_cards'] and 0<=cfg['ema_decay']<1
            and np.isfinite(cfg['ema_temperature']) and cfg['ema_temperature']>0
            and 0<=cfg['hard_audio_fraction']<=1 and 0<cfg['probability_margin']<1
            and 0<cfg['cf_ceiling']<1 and set(cfg['weights'])==set(TERMS)
            and all(np.isfinite(w) and w>0 for w in cfg['weights'].values())):
        raise ValueError('invalid margin sampling or objective configuration')
    if 'matched_retrieval' in cfg:
        m = cfg['matched_retrieval']
        if (type(m['mass_decay']) is not bool or type(m['centered']) is not bool
                or not 0 <= m['decay'] < 1 or not np.isfinite(m['prior_strength']) or m['prior_strength']<=0
                or len(m['seed_sha256'])!=64 or cfg['hard_cards']!=3):
            raise ValueError('invalid matched retrieval contract')
        proposal_score(np.ones(2),np.arange(2),np.zeros(2),m['weights'])
