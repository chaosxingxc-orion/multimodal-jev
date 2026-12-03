"""Directed exclusions for a verified, closed, single-label menu."""
import numpy as np
import torch


def named_edges(bank, labels):
    if (bank['schema']!='jev-slurp-membership-boundaries-v1' or bank['label_order']!=list(labels)
            or set(bank['cards'])!=set(labels) or len(set(labels))!=len(labels)):
        raise ValueError('semantic bank differs from menu')
    edge=np.zeros((len(labels),len(labels)),dtype=bool)
    for owner,card in bank['cards'].items():
        peers=card['active_peers']
        if len(set(peers))!=len(peers):raise ValueError('duplicate peer')
        for peer in peers:
            if (peer==owner or peer not in bank['cards'] or not card['contrast_support'][peer]['admitted']):
                raise ValueError('unsupported directed exclusion')
            if not (card['supported'] and bank['cards'][peer]['supported']):continue
            edge[labels.index(peer),labels.index(owner)]=True
    return edge  # indexed [true audio label, card which explicitly excludes it]


class BoundaryReplay:
    def __init__(self,y,p,edge,settings,reward):
        self.y=np.array(y,copy=True)
        self.p=np.array(p,dtype=float,copy=True)
        self.edge=np.array(edge,copy=True)
        self.cfg=settings
        self.floor,self.cap=reward['positive_floor'],reward['negative_cap']
        if (self.p.shape!=(len(y),len(edge)) or self.edge.shape!=(len(edge),len(edge))
                or not np.isfinite(self.p).all() or np.any((self.p<0)|(self.p>1))
                or not 0<=self.cfg['peer_mix']<1 or not 0<self.cfg['uniform_audio']<=1
                or not 0<self.cap<self.floor<1):
            raise ValueError('invalid boundary sampling configuration')
        self._columns = np.arange(self.p.shape[1])
        self._truth, self._risk = self._row_risk(self.p, self.y)

    def _row_risk(self, probabilities, labels):
        truth = probabilities[np.arange(len(labels)), labels]
        wrong = np.where(self._columns != labels[:, None], probabilities, -1).max(1)
        return truth, np.maximum(self.floor-truth, 0) + np.maximum(wrong-self.cap, 0)

    def competing(self,owner,classes,weights):
        prior=weights/weights.sum()
        # Give eligible named source classes equal explicit mass. Keep the EMA exploration tail.
        peers=self.edge[classes,owner]
        if not peers.any():return prior
        mix=self.cfg['peer_mix']
        return (1-mix)*prior+mix*peers/peers.sum()

    def distribution(self,ix,owner):
        truth = self._truth[ix]
        competing = self.p[ix, owner]
        applies = self.edge[self.y[ix], owner]
        risk = self._risk[ix] + applies * (np.maximum(competing-self.cap, 0) +
                                          np.maximum(self.floor-self.cap-truth+competing, 0))
        if not risk.any():return np.full(len(ix),1/len(ix))
        mix=self.cfg['uniform_audio']
        return mix/len(ix)+(1-mix)*risk/risk.sum()

    def refresh(self,indices,logits):
        # Duplicate draws under replacement: use the mean new posterior at that row.
        idx,inv=np.unique(indices,return_inverse=True)
        p=logits.detach().cpu().double().sigmoid().numpy()
        if p.shape!=(len(indices),self.p.shape[1]) or not np.isfinite(p).all():raise ValueError('incomplete actor observations')
        sums=np.zeros((len(idx),p.shape[1]))
        np.add.at(sums,inv,p)
        updated = sums / np.bincount(inv)[:, None]
        self.p[idx] = updated
        self._truth[idx], self._risk[idx] = self._row_risk(updated, self.y[idx])


def boundary_cost(p,y,wrong,truth,mask,cfg):
    """Replace part of worst-rival credit only on rows with explicit exclusions."""
    cap=cfg['negative_cap']
    gap=cfg['positive_floor']-cap
    w=cfg['named_weight']
    if not 0<w<1 or not 0<cap<cfg['positive_floor']<1:raise ValueError('invalid named boundary budget')
    active=mask[y]
    absolute=(p-cap).relu()
    relative=(gap-truth[:,None]+p).relu()
    named=((absolute+relative)*0.5*active).sum(1)/active.sum(1).clamp_min(1)
    ordinary=(wrong-cap).relu()
    return torch.where(active.any(1),(1-w)*ordinary+w*named,ordinary)


def control_tile(tokenizer,tile,clause,replacement=""):
    """Remove exactly one verified clause. All other text and the post-audio suffix are fixed."""
    prefix,suffix=tile
    text=tokenizer.decode(prefix.tolist(),skip_special_tokens=False,clean_up_tokenization_spaces=False)
    def encode(s):return tokenizer.encode(s,add_special_tokens=False)
    if encode(text)!=prefix.tolist() or text.count(clause)!=1 or (replacement and (replacement in text or replacement==clause)):
        raise ValueError('counterfactual prefix does not match frozen rule tokens')
    return torch.tensor(encode(text.replace(clause,replacement,1))),suffix


def suppression_cost(on,off,positive,cfg):
    """Reward is the negative of the signed cost. The no-clause comparator receives no gradient."""
    rho,tol,cap=cfg['fraction'],cfg['positive_tolerance'],cfg['cap']
    if not 0<rho<=1 or not 0<=tol<1 or not 0<cap<1:raise ValueError('invalid suppression target')
    control=off.detach()
    # Credit only reduction of counterfactual false acceptance. No gain below the cap.
    excess=(control-cap).relu()
    remaining=(on-cap).relu()
    # Signed cost: negative on useful suppression, positive on newly introduced errors.
    # Cap the gain at rho of the old excess; Select still penalizes any remaining breach.
    negative=torch.maximum(remaining-excess,-rho*excess)
    return torch.where(positive,(control-tol-on).relu(),negative)
