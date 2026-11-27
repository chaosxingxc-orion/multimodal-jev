"""Compare a frozen shared-head change with the trivial inversion control, without tuning on either."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from multimodal_jev.decision_interaction import interaction_target
from multimodal_jev.local_config import load_config
from tools.reports.decision_source_evidence import checked, read


def read_features(panel_path, root):
    receipt = read(root / 'receipt.json')
    panel = read(checked(panel_path, receipt['panel']))
    items = panel['examples']
    features = torch.load(checked(root / 'features.pt', receipt['file']), map_location='cpu', weights_only=True)
    if len(items) != len(features) or len(items) != receipt['rows']:
        raise ValueError('feature count differs')
    phi = np.stack([v['features'].numpy() for v in features]).astype(np.float64)
    z = np.stack([v['logits'].numpy() for v in features]).astype(np.float64)
    old = np.array([v['ref'] for v in items]).reshape(z.shape)
    if phi.shape[:2] != z.shape or not np.isfinite(phi).all() or not np.isfinite(z).all():
        raise ValueError('invalid cached head features')
    if not np.isclose(np.max(abs(expit(z)-old)), receipt['npu_max_abs'], rtol=0, atol=1e-7):
        raise ValueError('detached scores or receipt mismatch')
    return panel, receipt, phi, z, old


def strict_counts(scores, gold, epsilon):
    scores = np.asarray(scores)
    gold = np.asarray(gold)
    idx = np.arange(len(gold))
    if scores.ndim != 2 or gold.shape != (len(scores),) or scores.shape[1] < 2:
        raise ValueError('incompatible scores and labels')
    if not np.isfinite(scores).all() or (gold<0).any() or (gold>=scores.shape[1]).any():
        raise ValueError('invalid labels or nonfinite output')
    neg = scores.copy()
    neg[idx, gold] = -np.inf
    gap = scores[idx, gold] - neg.max(axis=1)
    return gap, (gap > epsilon)


def transition(old, new, gold, eps):
    a, b = (strict_counts(v, gold, eps)[0] for v in (old, new))
    # Match the original distinction: strict misorder, exact ties, and wins.
    return dict(rows=len(a), old_wrong=int((a<0).sum()), old_tie=int((a==0).sum()),
                old_strict=int((a>eps).sum()), repaired=int(((a<0)&(b>eps)).sum()),
                strict_to_wrong=int(((a>eps)&(b<0)).sum()), strict_to_nonstrict=int(((a>eps)&(b<=eps)).sum()),
                new_strict=int((b>eps).sum()), new_tie=int((b==0).sum()))


def audit(c, design, fit_panel, fit_root, reward, control=None):
    checked(fit_panel, design['fit_panel_sha256'])
    checked(fit_root/'features.pt', design['fit_features_sha256'])
    p, receipt, phi, z, archived = read_features(fit_panel, fit_root)
    if z.shape[1] != 4:
        raise ValueError('fit expects reciprocal two by two')
    m, e = reward['margin'], reward['roundoff']
    fit = np.array([v['phase']=='fit' for v in p['examples']])
    test = np.array([v['phase']=='holdout' for v in p['examples']])
    if not np.all(fit ^ test) or not fit.any() or not test.any():
        raise ValueError('invalid partitions')
    g = np.zeros(fit.sum(), dtype=int)
    u, v, _ = interaction_target(z[fit,:2], z[fit,2:], g, g+1, m, e)
    d = np.c_[u,v]-z[fit]
    delta = np.linalg.lstsq(phi[fit].reshape(-1, phi.shape[-1]), d.ravel(), rcond=None)[0]
    effective = phi @ delta
    # Estimate an old-score-only explanation on fit; apply coefficients unchanged to holdout.
    regress = lambda x: np.c_[x.ravel(), np.ones(x.size)]
    coef = np.linalg.lstsq(regress(z[fit]), effective[fit].ravel(), rcond=None)[0]
    actual = effective[test].ravel()
    resid = actual-regress(z[test])@coef
    gtest = np.tile([0,1], test.sum())
    pool = Path(c['pool']); man = read(checked(pool/'MANIFEST.json', c['pool_sha256']))
    rows = read(checked(pool/'rows.json', man['files']['rows.json']))
    base = torch.load(checked(pool/'reference.pt', man['files']['reference.pt']), weights_only=True).double().numpy()
    ids = sorted(rows,key=lambda uid: rows[uid]['index'])
    if ([rows[r]['index'] for r in ids] != list(range(len(ids))) or base.shape!=(len(ids),len(man['candidate_ids']))
            or p['pool_manifest']!=c['pool_sha256'] or receipt['policy']!=man['source_policy']):
        raise ValueError('different source universe')
    gold = np.array([rows[uid]['gold'] for uid in ids])
    # Negative-logit sigmoid = 1-p. All 68 cards use the same transform; candidate menu order is fixed.
    raw = archived[test].reshape(-1,2); small = expit(z[test]).reshape(-1,2)
    out = dict(fit_panel_sha256=receipt['panel'], fit_features_sha256=receipt['file'], source_manifest=c['pool_sha256'],
               direction_norm=float(np.linalg.norm(delta)), delta_vs_old_logit_fit=dict(slope=float(coef[0]), intercept=float(coef[1]),
               holdout_r2=float(1-resid@resid/np.sum((actual-actual.mean())**2))),
               reciprocal_holdout=dict(invert_archived=transition(raw,1-raw,gtest,e),
               shared_head_cpu=transition(small,expit(z[test]+effective[test]).reshape(-1,2),gtest,e)),
               invert_all_68_source_train=transition(base,1-base,gold,e), menu_size=base.shape[1])
    if control is not None:
        panel, rec, f, zc, before_npu = read_features(*control)
        if (panel['protocol'] != design or panel['pool_manifest'] != c['pool_sha256']
                or receipt['policy']!=rec['policy'] or rec['arithmetic']!=receipt['arithmetic']
                or set(panel['rows'])&set(p['rows'])):
            raise ValueError('control was not frozen for this fit')
        after = expit(zc + f@delta); old = expit(zc)
        family = np.array([r['phase'] for r in panel['examples']])
        if set(family) != set(design['groups']) or len(family)!=len(set(panel['rows'])) or zc.shape[1]!=1+design['wrong_cards']:
            raise ValueError('control strata or geometry mismatch')
        cohorts={}
        for k in design['groups']:
            mask = family==k
            if mask.sum()!=design['per_stratum']:
                raise ValueError('incomplete control')
            gc = np.zeros(int(mask.sum()), dtype=int)
            cohorts[k] = dict(cpu_base_vs_direction=transition(old[mask], after[mask], gc, e),
                              npu_base_vs_cpu_base=transition(before_npu[mask], old[mask], gc, e),
                              min_gap_after=float(strict_counts(after[mask],gc,e)[0].min()))
        out.update(control_receipt=rec, controls=cohorts, is_formal_admission=False)
    return out


if __name__ == '__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for k in ['source','local','design','fit_panel','fit_root','reward']:
        a.add_argument(k,type=Path)
    a.add_argument('--control', nargs=2, type=Path)
    v=a.parse_args();c,_=load_config(v.source,v.local)
    print(json.dumps(audit(c,read(v.design),v.fit_panel,v.fit_root,read(v.reward)['reward'],v.control),indent=2,allow_nan=False))
