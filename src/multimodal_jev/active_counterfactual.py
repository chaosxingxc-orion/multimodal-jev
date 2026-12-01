"""Counterfactual action credit on a true reversal with protection for previously correct edges."""
import torch
import torch.nn.functional as F


def loss(z, ref, y, equity_card, spec, cfg):
    # Layout: reversal, reverse-class partner, at-risk correct, uniform replay, two same-word recordings.
    ix=torch.arange(len(y),device=z.device)
    base=ref.logit()
    binary=F.one_hot(y,z.shape[1]).to(z.dtype)
    lp=F.logsigmoid(z)
    # Uniformly drawn in the replayable bank; hard partners do not change the BCE population.
    replay=cfg['replay_index']
    member=F.binary_cross_entropy_with_logits(z[replay],binary[replay])
    cost=member
    if spec['choice']:
        cost=cost+cfg['choice_weight']*(lp[replay].logsumexp(0)-lp[replay,y[replay]])
    if spec['edge'] is None: return cost
    rivals=base.masked_fill(binary.bool(),-torch.inf).argmax(1)
    a,b=y[0],y[1]
    # True vs strongest rival; reciprocal card is a member of the second recording.
    positive=torch.stack((z[0,a],z[1,b],z[0,a],z[1,b]))
    negative=torch.stack((z[0,b],z[1,a],z[1,a],z[0,b]))
    if spec['edge']=='independent':
        repair=(F.softplus(-positive)+F.softplus(negative))/2
    else:
        repair=F.softplus(negative-positive)
    cost=cost+cfg['edge_weight']*repair.mean()
    if spec['protect']:
        prob=z.sigmoid()
        # On the correct but vulnerable recording, preserve the initial lead over EVERY rival.
        t=2
        margin=prob[t,y[t]]-prob[t]
        floor=(ref[t,y[t]]-ref[t]).clamp(0,cfg['probability_margin'])
        violation=(floor-margin).masked_fill(binary[t].bool(),0.).relu().max()
        # Preserve member probability and avoid increasing a known hard false positive.
        true_loss=(ref[ix,y]-prob[ix,y]).relu().square().mean()
        false_loss=(prob[ix,rivals]-ref[ix,rivals]).relu().square().mean()
        equ=(prob[-2,equity_card]-prob[-1,equity_card]).square()
        cost=cost+cfg['protection_weight']*(violation+true_loss+false_loss+equ)
    return cost
