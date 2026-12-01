"""Exact policy utility for one acceptance and one handoff between two requests."""
import math

import torch
from torch.nn import functional as F


def paired_utility(logits, gold, *, choice_temperature, routing_temperature):
    """Return normalized expected reward, equal-credit control, and the route policy.

    The last two axes index the two requests and a complete single-label menu.
    Temperatures use log probability for Choice and raw probability for routing.
    The predicted class and routing confidence are read from the same member head.
    """
    if (logits.ndim < 2 or logits.shape[-2] != 2 or logits.shape[-1] < 2
            or gold.shape != logits.shape[:-1]):
        raise ValueError('paired requests and their full single-label menus required')
    if not all(math.isfinite(t) and t > 0 for t in (choice_temperature, routing_temperature)):
        raise ValueError('positive finite policy temperatures required')

    log_member = F.logsigmoid(logits)
    choice = (log_member / choice_temperature).softmax(-1)
    correct = choice.gather(-1, gold.unsqueeze(-1)).squeeze(-1)
    # max with an index matches the deployed first-index tie rule.
    confidence = log_member.max(-1).values.exp()
    route = (confidence / routing_temperature).softmax(-1)
    return (route * correct).sum(-1), correct.mean(-1), route


def greedy_routing_utility(logits, gold, *, routing_temperature):
    """One routed request, using the same greedy answer as the deployed harness.

    Greedy correctness has no differentiable answer credit inside a fixed winner
    region. Only the stochastic routing action is differentiated here.
    """
    if logits.ndim < 2 or logits.shape[-2] != 2 or gold.shape != logits.shape[:-1]:
        raise ValueError('paired requests and labels required')
    if not math.isfinite(routing_temperature) or routing_temperature <= 0:
        raise ValueError('positive finite routing temperature required')
    conf, winner = logits.sigmoid().max(-1)
    route = (conf / routing_temperature).softmax(-1)
    hit = (winner == gold).to(logits.dtype)
    return (route*hit).sum(-1), hit.mean(-1), route


def correction_cost(logits, gold, *, temperature):
    """Negative log share of the true member over the complete trusted menu."""
    if (logits.shape[:-1] != gold.shape or logits.shape[-1] < 2
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError('full menu, gold and positive temperature required')
    return -(F.logsigmoid(logits)/temperature).log_softmax(-1).gather(-1,gold.unsqueeze(-1)).squeeze(-1)


def episode_objective(hard_logits, gold, reference, equity_card, replay_logits, replay_gold, cfg, arm):
    """One hard unit (anchor, reverse, guard, two equivalent recordings), plus uniform replay.

    A macro can batch the units in this function; element means use the population
    of their own term. All input arrangements share a single membership head.
    """
    if (hard_logits.ndim != 3 or hard_logits.shape[1] != 5 or hard_logits.shape != reference.shape
            or gold.shape != hard_logits.shape[:2] or replay_logits.ndim != 2
            or replay_gold.shape != replay_logits.shape[:1] or replay_logits.shape[-1]!=hard_logits.shape[-1]
            or replay_logits.shape[0]<1 or gold.shape[0]<1 or equity_card.shape!=gold.shape[:1]):
        raise ValueError('hard-role and representative populations must both be present')
    z, y = hard_logits, gold
    idx = torch.arange(len(y),device=y.device)
    if (gold[:,0]==gold[:,1]).any():
        raise ValueError('crossed units require differing member truths')
    if cfg.get('objective_family') == 'positive_select':
        from .positive_select_objective import components
        return components(z, y, equity_card, replay_logits, replay_gold, cfg, arm)
    cfg_arm = cfg['arms'][arm]
    target=F.one_hot(replay_gold,replay_logits.shape[-1]).to(replay_logits.dtype)
    terms={'member':F.binary_cross_entropy_with_logits(replay_logits,target)}
    opts={'temperature':cfg['choice_temperature']}
    if cfg_arm['choice']:
        # Both expectations have declared mass, independent of how many eligible rows were drawn.
        terms['choice']=cfg['choice_weight']*(cfg['hard_choice_share']*correction_cost(z[:,:2],y[:,:2],**opts).mean()
            +(1-cfg['hard_choice_share'])*correction_cost(replay_logits,replay_gold,**opts).mean())
    if cfg_arm['edge'] is not None:
        a,b=y[:,0],y[:,1]
        aa,ab,ba,bb=z[idx,0,a],z[idx,0,b],z[idx,1,a],z[idx,1,b]
        pos,neg=torch.stack((aa,bb,aa,bb),-1),torch.stack((ab,ba,ba,ab),-1)
        if cfg_arm['edge']=='conditional':
            edge=F.softplus(neg-pos)
        elif cfg_arm['edge']=='independent':
            edge=(F.softplus(-pos)+F.softplus(neg))/2
        else:
            raise ValueError('unknown crossed reward')
        terms['edge']=cfg['edge_weight']*edge.mean()
    if cfg_arm['protect']:
        p=z.sigmoid()
        truth=F.one_hot(y,z.shape[-1]).bool()
        rival=reference.masked_fill(truth,-torch.inf).argmax(-1,keepdim=True)
        dy=p.gather(-1,y.unsqueeze(-1))-reference.gather(-1,y.unsqueeze(-1))
        dr=p.gather(-1,rival)-reference.gather(-1,rival)
        floor=(reference[idx,2,y[:,2],None]-reference[:,2]).clamp(0,cfg['guard_margin'])
        margin=p[idx,2,y[:,2],None]-p[:,2]
        guard=(floor-margin).masked_fill(truth[:,2],0).relu().max(-1).values
        eq=(p[idx,3,equity_card]-p[idx,4,equity_card]).square()
        terms['protect']=cfg['protection_weight']*(guard.mean()+dy.neg().relu().square().mean()+dr.relu().square().mean()+eq.mean())
    route=cfg_arm['route']
    if route:
        args=(z[:,[0,2]],y[:,[0,2]])
        if route=='greedy':
            reward=greedy_routing_utility(*args,routing_temperature=cfg['routing_temperature'])[0]
        elif route=='quota':
            # A chance of reaching the acceptance boundary from either side, using a
            # source-calibrated cutoff. Detached weighting cannot move the cutoff.
            _,hit_control,router=greedy_routing_utility(*args,routing_temperature=cfg['routing_temperature'])
            conf,winner=args[0].sigmoid().max(-1)
            with torch.no_grad():
                reach=torch.sigmoid((conf-cfg['route_cutoff'])/cfg['boundary_temperature'])
                cross=reach[:,0]*(1-reach[:,1])+reach[:,1]*(1-reach[:,0])
                weight=cross/cross.mean().clamp_min(torch.finfo(cross.dtype).tiny)
                truth=(winner==args[1]).to(conf.dtype)
            reward=weight*((router*truth).sum(-1)-hit_control)
        elif route=='stochastic':
            # Hold the answer policy fixed for the route-credit ablation; adding
            # another differentiable answer-credit term would confound this contrast.
            _,_,route_prob=paired_utility(*args,choice_temperature=cfg['choice_temperature'],
                                          routing_temperature=cfg['routing_temperature'])
            with torch.no_grad():
                utility=(-correction_cost(*args,temperature=cfg['choice_temperature'])).exp()
            reward=(route_prob*utility).sum(-1)
        else:
            raise ValueError('unknown business policy')
        terms['route']=-cfg['normalized_utility_weight']*reward.mean()
    return sum(terms.values()), terms
