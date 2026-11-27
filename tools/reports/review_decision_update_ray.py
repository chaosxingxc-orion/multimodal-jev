"""Can *any* scalar multiple of the observed two-update logit displacement fix each original error?"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logit
import torch

from multimodal_jev.local_config import load_config
from tools.reports.decision_source_evidence import checked, read
from tools.reports.review_decision_finite import review


def crossing(gaps, slopes):
    """Open strict-winning interval on the positive ray, excluding the gold column."""
    gaps = np.asarray(gaps, dtype=np.float64)
    slopes = np.asarray(slopes, dtype=np.float64)
    if not gaps.size or gaps.shape != slopes.shape or gaps.ndim != 1 or not np.isfinite([gaps, slopes]).all():
        raise ValueError('invalid rival contrasts')
    if ((slopes == 0) & (gaps <= 0)).any():
        return None
    pos, neg = slopes > 0, slopes < 0
    lo = max(0., np.max(-gaps[pos]/slopes[pos], initial=-np.inf))
    hi = np.min(-gaps[neg]/slopes[neg], initial=np.inf)
    return (lo, hi) if lo < hi else None


def objective_changes(before, after, target, gold, margin, weight):
    """Exact per-corner endpoint change of the deployed objective, with the target fixed."""
    ii = np.arange(len(gold))
    selector = np.arange(before.shape[1])[None,:] == np.asarray(gold)[:,None]
    def rivals(p):
        return np.where(selector, -np.inf, p).max(axis=1)
    # Entropy of t cancels in KL difference; all terms use the same K normalization.
    change = target * (np.log(before) - np.log(after)) + (1-target)*(np.log1p(-before)-np.log1p(-after))
    pos = change[ii,gold] / before.shape[1]
    neg = change.mean(axis=1) - pos
    hinge = lambda p: np.maximum(0., margin - p[ii,gold] + rivals(p)) * weight
    dh = hinge(after) - hinge(before)
    total = pos + neg + dh
    # Right derivative at s=0 along z0+s*(z1-z0). Tied rivals take the
    # largest directional derivative; this is the function, not argmax's subgradient.
    dz = logit(after)-logit(before)
    dp = before*(1-before)*dz
    dr = np.where((before==rivals(before)[:,None]) & ~selector,dp,-np.inf).max(axis=1)
    h = margin-before[ii,gold]+rivals(before)
    dhinge = np.where(h>0, dr-dp[ii,gold], np.where(h==0,np.maximum(0.,dr-dp[ii,gold]),0.))*weight
    dkl = ((before-target)*dz).mean(axis=1)
    directional = dkl+dhinge
    return dict(kl_gold_mean=float(pos.mean()), kl_other_sum_mean=float(neg.mean()),
                hinge_mean=float(dh.mean()), total_mean=float(total.mean()),
                total_loss_fell=int((total<0).sum()), total_loss_rose=int((total>0).sum()),
                loss_right_derivative_mean=float(directional.mean()), initial_descent=int((directional<0).sum()),
                initial_ascent=int((directional>0).sum()), initial_flat=int((directional==0).sum()))


def summarize(before, after, target, gold, eps, gap_spec):
    if (before.shape != after.shape or after.shape != target.shape or len(gold)!=len(after)
            or not all(np.all((v>0)&(v<1)) for v in (before, after, target))):
        raise ValueError('expect aligned interior probabilities')
    z, end = logit(before), logit(after)
    def competitors(row, k):
        return np.delete(row, k)
    cases = []
    protected_upper = np.inf
    for p, q, t, a, b, g in zip(before, after, target, z, end, gold, strict=True):
        old = a[g] - competitors(a, g)
        slope = (b[g] - competitors(b,g)) - old
        if p[g] > max(competitors(p,g)):
            interval = crossing(old,slope)
            assert interval is not None and interval[0] == 0
            protected_upper = min(protected_upper,interval[1])
        if p[g] >= max(competitors(p,g)):
            continue
        interval = crossing(old,slope)
        if np.min(t[g]-competitors(t,g)) < eps:
            raise ValueError('target was not strictly feasible')
        cases.append((1+int((p>p[g]).sum())+int((p[:g]==p[g]).sum()), interval,
                      q[g]-max(competitors(q,g))>eps, np.any((old<=0)&(slope<=0)),
                      q[g]<p[g], t[g]>p[g]))
    groups = {}
    for key, group in [('all',cases),('rank2',[v for v in cases if v[0]==2]),
                       ('rank3',[v for v in cases if v[0]==3]),('rank4plus',[v for v in cases if v[0]>=4])]:
        valid = [v[1] for v in group if v[1] is not None]
        groups[key] = dict(n=len(group), strict_actual=sum(bool(v[2]) for v in group),
            possible_at_some_positive_scale=len(valid), impossible_at_any_positive_scale=len(group)-len(valid),
            nonclosing_existing_blocker=sum(bool(v[3]) for v in group),
            incompatible_crossings=len(group)-len(valid)-sum(bool(v[3]) for v in group),
            possible_with_all_original_strict_winners_protected=sum(bool(lo<min(hi,protected_upper)) for lo,hi in valid),
            target_gold_up_actual_gold_down=sum(bool(v[4] and v[5]) for v in group))
    oldgap = before[np.arange(len(gold)),gold] - np.where(
        np.arange(before.shape[1])[None,:]==np.asarray(gold)[:,None], -np.inf,before).max(axis=1)
    newgap = after[np.arange(len(gold)),gold] - np.where(
        np.arange(after.shape[1])[None,:]==np.asarray(gold)[:,None], -np.inf,after).max(axis=1)
    loss = {k:objective_changes(before[v],after[v],target[v],np.asarray(gold)[v],gap_spec['margin'],gap_spec['weight'])
            for k,v in [('all',np.ones(len(oldgap),dtype=bool)),('initial_errors',oldgap<0),
                        ('remaining_errors',(oldgap<0)&(newgap<=eps))] if v.any()}
    return dict(groups=groups, endpoint_loss_change=loss, all_original_winners_remain_strict_for_scale_below=(
        float(protected_upper) if np.isfinite(protected_upper) else None))


def audit(c):
    root=Path(c['independent_root']);entry=root/'package/entry';tar=entry/'targets'
    plan=read(checked(entry/'optimizer-buckets.json', c['independent_sha256']))
    m=read(checked(tar/'MANIFEST.json',plan['target_sha']))
    rows=read(checked(tar/'rows.json',m['files']['rows.json']))
    ref=torch.load(checked(tar/'reference.pt',m['files']['reference.pt']),weights_only=True).double().numpy()
    tgt=torch.load(checked(tar/'targets.pt',m['files']['targets.pt']),weights_only=True)[0].sigmoid().double().numpy()
    if (m['decision_reward']['kind']!='reference_minimal_margin_v1' or m['probability_gap']['gate']!='strict_target_top1'
            or m.get('frozen_probability') or m.get('actor_pair_margin')):
        raise ValueError('objective differs from single projection and probability hinge')
    target_gold=np.array([r['gold'] for r in sorted(rows.values(),key=lambda v:v['index'])])
    if not np.all(tgt[np.arange(len(tgt)),target_gold] >
                  np.where(np.arange(tgt.shape[1])[None,:]==target_gold[:,None],-np.inf,tgt).max(1)):
        raise ValueError('cannot omit gate masks for non-strict targets')
    rec=read(checked(root/'ops-admission/finite-collected.json',c['receipt_sha256']))
    out=Path(c['finite_scores'])
    report={}
    for phase, independent, filename, key in [('updated',False,'decision-finite.json','finite'),
                                             ('holdout',True,'decision-independent.json','independent')]:
        review(entry,out,rec,independent=independent)
        ids=[s['id'] for i in plan[key] for s in plan['updates'][i]['slots'] if not s['padding']]
        p={v['id']:v['prob'] for rank in range(plan['world']) for v in read(out/f'rank-{rank}'/filename)}
        if len(set(ids))!=len(ids) or set(p)!=set(ids): raise ValueError('incomplete population')
        ix=[rows[u]['index'] for u in ids]
        report[phase]=summarize(ref[ix], np.array([p[u] for u in ids]),tgt[ix], [rows[u]['gold'] for u in ids],
                                m['decision_reward']['roundoff'],m['probability_gap'])
    return dict(receipt_sha256=c['receipt_sha256'],target_sha256=plan['target_sha'],panels=report,
                interpretation='logit endpoint chord only; not parameter trajectory, optimizer step or learning-rate tuning')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source',type=Path);a.add_argument('local',type=Path)
    args=a.parse_args();c,_=load_config(args.source,args.local);torch.set_num_threads(c['cpu_threads'])
    print(json.dumps(audit(c),indent=2,allow_nan=False))
