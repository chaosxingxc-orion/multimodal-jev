"""CPU diagnostic for a zero-sum change of an audio-card score interaction."""
import numpy as np
from scipy.special import expit


def interaction_target(x, y, gold, rival, margin, epsilon):
    """Smallest nonnegative per-pair logit shift reaching *both* binary margins.

    Positive corners gain t, negative corners lose t; the other logits stay fixed.
    No label offsets, row offsets or model parameter updates are fitted here.
    """
    x, y = np.asarray(x,dtype=np.float64), np.asarray(y,dtype=np.float64)
    if (x.ndim != 2 or x.shape != y.shape or gold.shape != (len(x),)
            or rival.shape != gold.shape or np.any(gold==rival)
            or np.any(gold<0) or np.any(rival<0) or np.any(gold>=x.shape[1]) or np.any(rival>=x.shape[1])
            or not 0 < epsilon < margin < 1 or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError('invalid interaction inputs')
    i=np.arange(len(x))
    pos=np.stack([x[i,gold],y[i,rival]],axis=1)
    neg=np.stack([x[i,rival],y[i,gold]],axis=1)
    enough=lambda t: (expit(pos+t[:,None])-expit(neg-t[:,None])>=margin).all(1)
    # At t >= max(-pos,neg)+logit((1+m)/2), both margins are at least m.
    lo=np.zeros(len(x));hi=np.maximum(0,np.maximum(-pos,neg).max(1)+np.log1p(margin)-np.log1p(-margin))+epsilon
    if not enough(hi).all():raise ValueError('unrepresentable interaction margin')
    while np.any(hi-lo>epsilon):
        mid=(lo+hi)/2; feasible=enough(mid)
        lo=np.where(feasible,lo,mid);hi=np.where(feasible,mid,hi)
    t=np.where(enough(np.zeros_like(hi)),0,hi)
    xx=x.copy(); yy=y.copy()
    xx[i,gold]+=t;xx[i,rival]-=t
    yy[i,rival]+=t;yy[i,gold]-=t
    return xx,yy,t


def close_membership_edges(prob, gold, positive_rows, negative_rows, margin, epsilon):
    """L-infinity minimal extra correction for directed same-card comparisons.

    gold[p] identifies the card evaluated on both the positive audio p and the
    other-label audio n. Nodes never change sign across edges, so a coordinate
    can take its largest required move without undoing any other constraint.
    """
    prob=np.asarray(prob,dtype=np.float64);pr=np.asarray(positive_rows);nr=np.asarray(negative_rows)
    if (prob.ndim!=2 or gold.shape!=(len(prob),) or pr.ndim!=1 or pr.shape!=nr.shape
            or not (0<epsilon and 0<margin<1-2*epsilon)
            or any(not np.issubdtype(v.dtype,np.integer) for v in (gold,pr,nr))
            or np.any(gold<0) or np.any(gold>=prob.shape[1]) or np.any(pr<0) or np.any(nr<0)
            or np.any(pr>=len(prob)) or np.any(nr>=len(prob)) or (gold[pr]==gold[nr]).any()
            or not np.isfinite(prob).all() or np.min(prob)<=0 or np.max(prob)>=1):
        raise ValueError('non-interior or mislabeled comparison')
    label=gold[pr];a=prob[pr,label];b=prob[nr,label]
    # Keep already-interior reference values that lie outside epsilon: only
    # restrict new movement near the boundary, never reverse its sign.
    ca=np.maximum(0,1-epsilon-a);cb=np.maximum(0,b-epsilon)
    deficit=np.maximum(0,margin-a+b)
    if np.any(ca+cb+np.finfo(float).eps<deficit):
        raise ValueError('infeasible bounded edge')
    up=np.minimum(ca,np.maximum(deficit/2,deficit-cb));down=deficit-up
    out=prob.copy()
    np.maximum.at(out,(pr,label),a+up)
    np.minimum.at(out,(nr,label),b-down)
    return out, np.maximum.reduce([deficit/2,deficit-ca,deficit-cb],initial=0.,axis=0)
