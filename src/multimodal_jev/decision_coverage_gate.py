"""Offline fixed-panel check; missing cohorts and aggregate-only wins cannot pass."""
import torch
from multimodal_jev.decision_policy_reward import gap, observed, verify_observations


def assess(ref, actor, gold, active, replay, epsilon):
    ref, actor = ref.double(), actor.double()
    if gold.shape!=active.shape or replay.shape!=active.shape or active.dtype!=torch.bool:
        raise ValueError("unaligned coverage cohorts")
    before, after = gap(ref,gold), gap(actor,gold)
    cols=torch.arange(ref.shape[1])
    def rank(p):
        pos=p.gather(1,gold[:,None])
        return 1+(p>pos).sum(1)+((p==pos)&(cols<gold[:,None])).sum(1)
    oldrank, newrank=rank(ref),rank(actor)
    correction=(before<0)&(after>epsilon)
    cohorts={'error_active':(before<0)&active,'error_other':(before<0)&~active,
             'rank4plus':(before<0)&(oldrank>=4),'tie':before==0}
    details={}
    for name,mask in cohorts.items():
        n=int(mask.sum())
        delta=float((after-before)[mask].mean()) if n else None
        wins=int(correction[mask].sum())
        ranks=int((oldrank-newrank)[mask].sum())
        # A tie needs a strict correct margin somewhere, not just a stable argmax.
        decision= (n>0 and delta>epsilon and
                   (ranks>0 if name=='rank4plus' else bool((after[mask]>epsilon).any()) if name=='tie' else wins>0))
        details[name]=dict(n=n,net_rank_places=ranks,fixed=wins,gap_change=delta,passed=decision)
    aggregate=observed(ref,actor,gold,replay,epsilon)
    try:
        verify_observations([aggregate],len(gold),epsilon)
        agg_pass=True
    except ValueError:
        agg_pass=False
    return dict(passed=agg_pass and all(s['passed'] for s in details.values()),cohorts=details,aggregate=aggregate)
