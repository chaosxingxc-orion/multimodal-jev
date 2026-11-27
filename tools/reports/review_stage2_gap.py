"""Audit the score-space objective over the frozen source roster; no model calls."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from multimodal_jev.frozen_probability import reference_logits, transform
from multimodal_jev.local_config import load_config
from multimodal_jev.tpo_decision_gap import menu_regret, repair_certificate
from tools.reports.build_membership_tpo import checked, read


def roster(config, name):
    root = Path(config[name])
    manifest = read(checked(root/'MANIFEST.json', config[name + '_sha256']))
    rows = read(checked(root/'rows.json', manifest['files']['rows.json']))
    if sorted(r['index'] for r in rows.values()) != list(range(manifest['recordings'])):
        raise ValueError('invalid reference row order')
    return root, manifest, rows


def verify_pairs(path, pool, view):
    anchors = set()
    endpoints = set()
    counts = Counter()
    for line in path.read_text().splitlines():
        pair = json.loads(line)
        key = pair['anchor']
        row = pool[key]
        if key in anchors or key not in view or view[key]['stratum'] != 'rank_error' or row['intent'] != pair['gold']:
            raise ValueError('invalid or duplicate anchor')
        anchors.add(key)
        usable = []
        for field in ('mutual_negative', 'negative'):
            partner = pair[field]
            if partner is None:
                continue
            other = pool[partner]
            if (other['intent'] != pair['rival'] or row['competitor'] != other['gold']
                    or other['gold'] == row['gold'] or row['synthetic'] != other['synthetic']
                    or any(row[f] == other[f] for f in ('audio_sha256', 'group'))):
                raise ValueError('edge identity or supervision changed')
            if partner in view:
                usable.append((field, partner))
        if usable:
            kind, mate = usable[0]
            counts[kind] += 1
            endpoints.add(mate)
            counts['rank2' if pair['rank']==2 else 'rank3' if pair['rank']==3 else 'rank4plus'] += 1
    return dict(anchors=len(anchors), in_view_partners=sum(counts[k] for k in ('negative', 'mutual_negative')),
                unique_partners=len(endpoints), breakdown=dict(counts))


def audit(config):
    torch.set_num_threads(config['cpu_threads'])
    root, manifest, rows = roster(config, 'pool')
    _, selected, view = roster(config, 'view')
    if (selected['pool_manifest_sha256'] != config['pool_sha256']
            or selected['source_policy'] != manifest['source_policy'] or not view.keys() <= rows.keys()
            or selected['candidate_ids'] != manifest['candidate_ids']):
        raise ValueError('incompatible source and view')
    spec = selected['membership_objective']
    ref = torch.load(checked(root/'reference.pt', manifest['files']['reference.pt']), weights_only=True, map_location='cpu')
    ordered = sorted(rows, key=lambda key: rows[key]['index'])
    gold = torch.tensor([rows[key]['gold'] for key in ordered])
    if ref.shape != (len(gold), len(selected['candidate_ids'])):
        raise ValueError('unexpected frozen tensor')
    h = transform(reference_logits(ref, spec['scale']), spec['scale'])
    q = h.sigmoid()
    y = F.one_hot(gold, ref.shape[1])
    rival = h.masked_fill(y.bool(), -torch.inf).amax(1)
    gap = h.gather(1, gold[:, None]).squeeze(1) - rival
    hard = gap < 0
    tie = gap == 0
    if {ordered[i] for i in hard.nonzero().flatten().tolist()} != {k for k,r in view.items() if r['stratum']=='rank_error'}:
        raise ValueError('frozen misorders and audited mining disagree')
    min_gap = config['minimum_target_probability_gap']
    rho = (1 + min_gap)/2
    result = {}
    for name, fraction in [('previous', spec['rho']), ('candidate', rho)]:
        # Test exactly the published FP32 target, upcast only for diagnostics.
        u = ((1-fraction)*q + fraction*y).float().double()
        positive = u.gather(1, gold[:, None]).squeeze(1)
        negative = u.masked_fill(y.bool(), -torch.inf).amax(1)
        target_gap = positive - negative
        win = positive * (1-negative)
        lose = negative * (1-positive)
        slope = (win+lose)*gap.sigmoid() - win
        penalty = menu_regret(h, u, gold)
        drift_error = (menu_regret(h+1, u, gold)-penalty).abs().max()
        result[name] = dict(rho=fraction,
            strict_errors_with_target_gap_below_floor=int((hard & (target_gap < min_gap-1e-7)).sum()),
            target_gap_error_min=float(target_gap[hard].min()),
            target_gap_error_median=float(target_gap[hard].median()),
            errors_receiving_gradient=int((hard & (slope<0) & (penalty>0)).sum()),
            strict_errors_gap_derivative_nearest_zero=float(slope[hard].max()),
            boundary_derivative_nearest_zero=float((-target_gap[hard]/2).max()),
            min_penalty_on_strict_errors=float(penalty[hard].min()),
            max_common_shift_error=float(drift_error))
    # Use exact float64 soft targets here (the production target rounding was checked above).
    uq = (1 - rho) * q + rho * y.double()
    signed = uq.gather(1, gold[:, None]).squeeze(1) - uq.masked_fill(y.bool(), -torch.inf).amax(1)
    if not (signed > 0).all():
        raise ValueError('ideal table contains a tie or misorder')
    brier_ratios = {}
    for name, mask in [('positive', y.bool()), ('negative', ~y.bool())]:
        before = (q[mask]-y[mask]).square().mean()
        after = (uq[mask]-y[mask]).square().mean()
        ratio = float(after / before)
        if abs(ratio - (1-rho)**2) > 1e-12:
            raise ValueError('incompatible natural-population Brier target')
        brier_ratios[name] = ratio
    initial = repair_certificate(h[hard], uq[hard], gold[hard])
    if not torch.equal(initial, torch.ones_like(initial)):
        raise ValueError('reference lost a strict error in the certificate')
    witness = dict(uses_gold=True, source_rows=len(rows), target_strict_correct=int((signed>0).sum()),
                   reference_certificate_mean_on_original_errors=float(initial.mean()),
                   target_brier_div_reference_brier=brier_ratios)
    if result['candidate']['strict_errors_with_target_gap_below_floor'] or result['candidate']['errors_receiving_gradient'] != int(hard.sum()):
        raise ValueError('gap or gradient guarantee failed')
    return dict(source_policy=manifest['source_policy'], pool_sha=config['pool_sha256'], view_sha=config['view_sha256'],
                pairs_sha=config['pairs_sha256'], rows=len(rows), view=len(view), strict_errors=int(hard.sum()),
                strict_correct=int((gap>0).sum()), ties=int(tie.sum()), strata=selected['strata'],
                sampled_pair_graph=verify_pairs(checked(Path(config['pairs']), config['pairs_sha256']), rows, view),
                score_space=result, free_output_witness=witness, model_calls=0, measured_full_menu_repairs=None)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('local')
    args=parser.parse_args()
    print(json.dumps(audit(load_config(args.config,args.local)[0]), indent=2, allow_nan=False))
