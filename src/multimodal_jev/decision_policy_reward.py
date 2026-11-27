"""Decision utility of binary membership actions and its nearest feasible TPO target."""
import torch


def gap(prob, gold):
    column = gold[:, None]
    return prob.gather(1, column).flatten() - prob.scatter(1, column, -torch.inf).amax(1)


def compile_target(base_logits, gold, margin):
    """Minimize squared change in wrong probabilities at fixed positive probability."""
    if not 0 < margin < 1 or not torch.isfinite(base_logits).all():
        raise ValueError("invalid decision margin or reference target")
    # The actor consumes FP32 target logits. Respect its sigmoid representation.
    base = base_logits.float().sigmoid().double()
    cap = base.gather(1, gold[:, None]) - margin
    if not ((cap > 0).all() and (base > 0).all() and (base < 1).all()):
        raise ValueError("fixed positive cannot support the requested interior gap")
    changed = base > cap
    changed.scatter_(1, gold[:, None], False)
    target = torch.where(changed, cap.logit().expand_as(base).float(), base_logits.float())
    # Enforce the margin in the same FP32 subtraction as the deployed hinge.
    while (gap(target.sigmoid(), gold) < margin).any():
        prob = target.sigmoid()
        violating = prob.gather(1,gold[:,None])-prob < margin
        violating.scatter_(1,gold[:,None],False)
        if not violating.any():
            raise ValueError("margin cannot be represented")
        target = torch.where(violating,torch.nextafter(target,torch.full_like(target,-torch.inf)),target)
    return target, target!=base_logits.float()


def observed(before, after, gold, replay, epsilon):
    if (before.ndim != 2 or before.shape != after.shape or len(gold) != len(after)
            or replay.shape != gold.shape or torch.unique(gold).numel()==0
            or not (0 <= epsilon < 1) or
            not all(torch.isfinite(x).all() and ((x>=0)&(x<=1)).all() for x in (before,after))):
        raise ValueError("invalid finite actor evidence")
    old, new = gap(before.double(), gold), gap(after.double(), gold)
    return dict(rows=len(old), replay=int(replay.sum()), initial_errors=int((old<0).sum()),
                fixed=int(((old<0)&(new>epsilon)).sum()), lost=int(((before.argmax(1)==gold)&(after.argmax(1)!=gold)).sum()),
                replay_lost=int((replay&(before.argmax(1)==gold)&(after.argmax(1)!=gold)).sum()),
                improvement=float((new-old).sum()), error_improvement=float((new-old)[old<0].sum()))


def verify_observations(observations, expected_rows, epsilon):
    if not observations or any(not all(torch.isfinite(torch.tensor(v)) for v in row.values())
                               for row in observations):
        raise ValueError("missing or nonfinite actor observation")
    totals = {k:sum(row[k] for row in observations) for k in observations[0]}
    if (totals['rows']!=expected_rows or totals['replay']<=0 or totals['initial_errors']<=0
            or totals['lost'] or totals['replay_lost'] or totals['fixed']<=0
            or totals['error_improvement']<=epsilon*totals['initial_errors']
            or totals['improvement']<=epsilon*expected_rows):
        raise ValueError(f"finite actor did not demonstrate protected empirical improvement: {totals}")
    return totals


def reference_margin_target(reference, gold, margin, epsilon):
    """Euclidean projection of reference probabilities onto the supervised margin.

    Holding the final positive q fixed caps each rival at q-margin. Sorting the
    rivals solves the one-dimensional convex problem via its active sets.
    A finite upper bound on q keeps the policy interior.
    """
    p = reference.double()
    if not ((p>0)&(p<1)).all() or not 0 < margin < 1-2*epsilon:
        raise ValueError("infeasible probability margin")
    positive = p.gather(1,gold[:,None])
    wrong = p.scatter(1,gold[:,None],-torch.inf).sort(1,descending=True).values[:,:-1]
    k = torch.arange(1,p.size(1),dtype=p.dtype)
    levels = (positive+wrong.cumsum(1)+k*margin)/(k+1)
    upper = torch.maximum(positive, torch.full_like(positive,1-epsilon))
    q = torch.minimum(upper,torch.maximum(positive,levels.amax(1,keepdim=True)))
    if not (q>margin).all():raise ValueError("infeasible rival cap")
    projected=torch.minimum(p,q-margin).scatter(1,gold[:,None],q)
    z=projected.logit().float()
    z,_=compile_target(z,gold,margin)
    return z
