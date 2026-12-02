"""Sample same-label audio pairs and competing classes from current actor prototypes."""
import numpy as np
import torch
from torch.nn import functional as F

from .named_boundary import boundary_cost
from .class_logit_ema import ClassLogitEMA


class MenuSampler:
    def __init__(self, labels, y, groups, probabilities, config, replay=None):
        self.replay=replay
        self.ema = ClassLogitEMA(labels, **config)
        self.y = np.asarray(y)
        self.groups = np.asarray(groups)
        self.pool = {int(c):np.flatnonzero(self.y == c) for c in np.unique(self.y)}
        self.classes = np.array([c for c, ix in self.pool.items() if len(set(self.groups[ix])) > 1])
        if len(self.classes)<2: raise ValueError('need two classes with distinct recording groups')
        raw = torch.as_tensor(probabilities,dtype=torch.float64).logit()
        self.observe(self.y,raw)

    def observe(self, gold, logits):
        k=len(self.ema.labels)
        z=logits.detach().cpu().double()
        y=torch.as_tensor(gold,dtype=torch.long,device='cpu')
        if z.shape!=(len(y),k) or not torch.isfinite(z).all():raise ValueError('incomplete observed menu')
        sums=torch.zeros((k,k),dtype=torch.float64).index_add_(0,y,z)
        counts=torch.bincount(y,minlength=k)[:,None].expand(k,k)
        self.ema.update(sums,counts)

    def draw(self, seed, step, size, anchors=None):
        rng=np.random.default_rng(np.random.SeedSequence([seed,step]))
        q=self.ema.probabilities()
        result=[]
        for j in range(size):
            a=int(rng.choice(self.classes) if anchors is None else self.y[anchors[j]])
            weights=q[a,self.classes]
            b=int(rng.choice(self.classes,p=(self.replay.competing(a,self.classes,weights)
                                      if self.replay else weights/weights.sum())))
            for c in (a,b):
                ix=self.pool[c]
                left=anchors[j] if anchors is not None and c==a else rng.choice(ix)
                eligible=ix[self.groups[ix]!=self.groups[left]]
                right=rng.choice(eligible,p=self.replay.distribution(eligible,b if c==a else a) if self.replay else None)
                result.extend((left,right))
        return np.asarray(result,dtype=np.int64)


def true_select_shortfall(prob,cfg):
    return (cfg["positive_floor"]-prob).relu()


def reward_terms(z,y,cfg,arm,edge=None):
    if z.ndim!=2 or len(z)%4 or y.shape!=(len(z),):raise ValueError('expected two paired classes per episode')
    ys=y.reshape(-1,4)
    if not ((ys[:,0]==ys[:,1])&(ys[:,2]==ys[:,3])&(ys[:,0]!=ys[:,2])).all():
        raise ValueError('incorrect pair labels')
    terms={key:value.mean() for key,value in menu_row_terms(z,y,cfg,arm,edge).items()}
    if arm['consistency']:
        truth=z.sigmoid().gather(1,y[:,None]).flatten()
        terms['consistency']=cfg['consistency_weight']*(truth[::2]-truth[1::2]).square().mean()
    return sum(terms.values()),terms


def menu_row_terms(z,y,cfg,arm,edge=None):
    """Independent row terms of the complete-menu objective, before any reduction."""
    p=z.sigmoid()
    truth=p.gather(1,y[:,None]).flatten()
    q=(z/cfg['temperature']).softmax(-1).gather(1,y[:,None]).flatten()
    terms={'rank':-q}
    if arm['margin']:
        wrong=p.masked_fill(F.one_hot(y,z.shape[1]).bool(),-torch.inf).amax(-1)
        cost=(wrong-cfg['negative_cap']).relu()
        if arm.get('named_boundary'):
            if edge is None:raise ValueError('missing directed exclusions')
            cost=boundary_cost(p,y,wrong,truth,edge,cfg)
        terms['margin']=cfg['margin_weight']*(true_select_shortfall(truth,cfg)+cost)
    return terms
