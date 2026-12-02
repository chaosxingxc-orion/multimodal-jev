"""Source-only paired interventions; one immutable original menu per audio."""
from functools import lru_cache
import numpy as np
import torch
from .named_boundary import control_tile, suppression_cost


class Interventions:
    def __init__(self, labels, bank, edges, tokenizer, tiles, question, hard_cap=None):
        self.hard_cap=hard_cap
        self.labels=labels; self.bank=bank; self.edges=edges
        self.tokenizer=tokenizer; self.tiles=tiles; self.question=question
        self.edited=lru_cache(maxsize=None)(self._edited)

    def _edited(self,owner,peer,kind):
        name=self.labels[peer]
        clause=' Distinguish from '+name.replace('_',' ')+': '+self.bank[name]['membership']
        if kind=='listed':
            return control_tile(self.tokenizer,self.tiles[owner],clause)
        anchor='\n'+self.question
        return control_tile(self.tokenizer,self.tiles[owner],anchor,clause+anchor)

    def cases(self,i,y,scores,pool,include_temp):
        """(original row, owner, peer, intervention, true-member guard)."""
        label=int(y[i]);obs=[]
        for o in np.flatnonzero(self.edges[label]):
            if self.hard_cap is not None:
                pos=pool.get(int(o),())
                if not len(pos):continue
                obs.append((int(pos[i%len(pos)]),o,label,'listed',True))
            obs.append((i,o,label,'listed',False))
        for peer in np.flatnonzero(self.edges[:,label]):
            obs.append((i,label,peer,'listed',True))
        if include_temp:
            owner=int(np.where(np.arange(len(scores))!=label,scores,-np.inf).argmax())
            if self.hard_cap is not None:
                if np.any((scores<0)|(scores>1)) or not np.isfinite(scores).all():raise ValueError('probabilities required')
                if not (scores[owner]>np.asarray(self.hard_cap,dtype=scores.dtype)) or not len(pool.get(owner,())):return obs
            a,b=self.labels[owner],self.labels[label]
            if b not in self.bank[a]['active_peers'] and self.bank[a]['supported'] and self.bank[b]['supported']:
                obs.append((i,owner,label,'temp',False))
                pos=pool.get(owner,())
                if len(pos):obs.append((int(pos[i%len(pos)]),owner,label,'temp',True))
        return obs


def paired_cost(on,off,positive,cfg):
    """Absolute positive displacement, both signs; no-clause probability is the comparator."""
    neg=suppression_cost(on,off,torch.zeros_like(positive),cfg)
    pos=cfg['positive_weight']*(on-off.detach()).abs()
    return torch.where(positive,pos,neg)


def pair_summary(rows,cap,tol):
    out={}
    for kind in ('listed','temp'):
        for pos in (False,True):
            sel=[v for v in rows if v[3:5]==[kind,pos]]
            p=np.array([v[5:] for v in sel],float).reshape(-1,2)
            on,off=p.T
            out[kind+('_true' if pos else '_wrong')]=dict(
                count=len(sel),absolute_mean=float(np.abs(on-off).mean()) if len(sel) else None,
                absolute_p90=float(np.quantile(np.abs(on-off),.9)) if len(sel) else None,
                shifted=int((np.abs(on-off)>tol).sum()),at_risk=int((off>=cap).sum()),
                rescued=int(((off>=cap)&(on<cap)).sum()),introduced=int(((off<cap)&(on>=cap)).sum()),
                strictly_suppressed_safe=int(((on<off)&(on<cap)).sum()))
    return out

def edited_select_cost(edited_logits,on,off,positive,suppression,select):
    """Gold audio of the edited card uses the ordinary positive Select target."""
    from .dynamic_menu_reward import true_select_shortfall
    pos=select['margin_weight']*true_select_shortfall(edited_logits.sigmoid(),select)
    neg=suppression_cost(on,off,torch.zeros_like(positive),suppression)
    return torch.where(positive,pos,neg)


def sampled_rivals(effects, row, gold, probabilities, positive_pool, rng):
    """A listed global winner consumes the only slot, even when other rivals exceed the cap."""
    p = np.asarray(probabilities)
    y = int(gold[row])
    if (p.shape != (len(effects.labels),) or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any() or effects.hard_cap is None):
        raise ValueError('complete current actor probabilities required')
    candidates = [o for o in range(len(p)) if o != y]
    strongest = max(candidates, key=p.__getitem__)  # stable original menu order on ties
    name = effects.labels[y]
    strongest_card = effects.bank[effects.labels[strongest]]
    if name in strongest_card['active_peers']:
        picks = [(strongest, 'listed')] if effects.edges[y, strongest] and len(positive_pool.get(strongest, ())) else []
    else:
        listed = [int(o) for o in np.flatnonzero(effects.edges[y]) if len(positive_pool.get(o, ()))]
        picks = [(int(rng.choice(listed)), 'listed')] if listed else []
        if (p[strongest] > np.asarray(effects.hard_cap, dtype=p.dtype)
                and strongest_card['supported'] and effects.bank[name]['supported']
                and len(positive_pool.get(strongest, ()))):
            picks.append((strongest, 'temp'))
    return [(o, y, kind, int(rng.choice(positive_pool[o]))) for o, kind in picks]
