"""Independent, source-disjoint pre/post readout; no per-step monotonicity rule."""
import json
import math
import torch
from multimodal_jev.context_tpo_membership import losses
from multimodal_jev.frozen_probability import reference_logits, transform


def validate_assessment(c):
    if (set(c) != {'positive_brier_tolerance','negative_brier_tolerance','top1_tolerance'}
            or not all(type(v) in (int,float) and math.isfinite(v) and 0<=v<1 for v in c.values())):
        raise ValueError('invalid membership readiness tolerances')


def decide(before, after, c):
    validate_assessment(c)
    checks=dict(objective_improves=after['loss']<before['loss'],
                both_sides_stable=(after['positive_brier']<=before['positive_brier']+c['positive_brier_tolerance']
                    and after['negative_brier']<=before['negative_brier']+c['negative_brier_tolerance']),
                top1_stable=after['top1']>=before['top1']-c['top1_tolerance'],
                hard_relative_gap_improves=after['hard_logit_gap']>before['hard_logit_gap'])
    return dict(checks=checks, passed=all(checks.values()))


def audit(data, root, plan, m):
    read=lambda path:json.loads(path.read_bytes())
    rows=read(data/'rows.json')
    primary={s['id'] for k in plan['finite'] for s in plan['updates'][k]['slots'] if not s['padding']}
    panel=plan['membership_readout']
    groups={rows[k]['group'] for k in primary}
    audios={rows[k]['audio_sha256'] for k in primary}
    ref=torch.load(data/'reference.pt',map_location='cpu',weights_only=True)
    targets,=torch.load(data/'targets.pt',map_location='cpu',weights_only=True)
    ids=[];probs=[]
    for rank in range(plan['world']):
        ordered=[s['id'] for b in panel for s in b['slots'][rank::plan['world']] if not s['padding']]
        actual=read(root/f'rank-{rank}'/'membership-readout.json')
        if [r['id'] for r in actual]!=ordered:
            raise ValueError('wrong readout population')
        ids.extend(ordered);probs.extend(r['prob'] for r in actual)
    if (not ids or len(ids)!=len(set(ids)) or any(rows[k]['group'] in groups or rows[k]['audio_sha256'] in audios for k in ids)):
        raise ValueError('membership panel not source-disjoint')
    ix=[rows[k]['index'] for k in ids]
    sub=targets[ix];spec=m['membership_objective']
    live=torch.tensor(probs)
    if live.shape!=sub.shape or not ((live>0)&(live<1)).all():
        raise ValueError('invalid post-update raw probabilities')
    y=torch.tensor([rows[k]['gold'] for k in ids]); mask=torch.nn.functional.one_hot(y,sub.shape[1]).bool()
    weights={b['stratum']:b['eligible']/b['real'] for b in panel}
    w=torch.tensor([weights[rows[k]['stratum']]*rows[k]['population_weight'] for k in ids],dtype=torch.float64)
    def stats(z):
        a,b=losses(z,sub,spec);q=transform(z,spec['scale']).sigmoid()
        avg=lambda v:float((v*w).sum()/w.sum())
        stats = dict(loss=avg(a+spec['competition_weight']*b),member=avg(a),competition=avg(b),
                    positive_brier=avg((1-q[mask])**2),negative_brier=avg(q.masked_select(~mask).reshape(len(y),-1).square().mean(-1)),
                    top1=avg((z.argmax(-1)==y).double()))
        if 'membership_assessment' in plan:
            hard=torch.tensor([rows[k]['stratum']=='rank_error' for k in ids])
            if not hard.any(): raise ValueError('missing errors in fixed panel')
            gap=z[mask]-z.masked_fill(mask, -torch.inf).amax(-1)
            stats['hard_logit_gap']=float(gap[hard].mean())
        return stats
    result = dict(rows=len(ix),strata={b['stratum']:b['real'] for b in panel},groups=len({rows[k]['group'] for k in ids}),
                parent=stats(reference_logits(ref[ix],spec['scale']).float()),
                endpoint=stats(reference_logits(live,spec['scale']).float()),
                population='source-disjoint subset of this TRAIN view; estimated remaining natural source mixture')
    if 'membership_assessment' in plan:
        result['readiness']=decide(result['parent'],result['endpoint'],plan['membership_assessment'])
    return result
