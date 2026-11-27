"""Audit the score-space objective over the frozen source roster; no model calls."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from multimodal_jev.frozen_probability import reference_logits, transform
from multimodal_jev.local_config import load_config
from multimodal_jev.tpo_decision_gap import graph_regret, menu_regret, normalized_menu_regret, repair_certificate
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


def repair_budget(reference, gold, errors, fraction):
    """Infimum L-infinity movement to strict top-1 in a chosen score coordinate."""
    if not 0 < fraction <= 1 or not errors.any():
        raise ValueError('empty target or invalid target fraction')
    positive = reference.gather(1, gold[:, None])[:, 0]
    negative = reference.masked_fill(F.one_hot(gold, reference.shape[1]).bool(), -torch.inf).amax(1)
    gap = negative - positive
    if not torch.equal(gap > 0, errors):
        raise ValueError('rounding changes the strict reference population')
    thresholds = gap[errors].sort().values / 2
    rank = math.ceil(len(thresholds) * fraction)
    critical = thresholds[rank - 1]
    return dict(required=rank, radius_infimum=float(critical),
                attainable_at_infimum=int((thresholds < critical).sum()),
                rows_at_boundary=int((thresholds == critical).sum()),
                attainable_just_above=int((thresholds <= critical).sum()),
                all_errors_radius_infimum=float(thresholds[-1]))


def graph_objective_check(config, path, ordered, rows, view, h, u, gold, hard):
    # Only the reviewed full graph is consumed; duplicate/reverse edges retain anchor weights.
    index = {k: j for j, k in enumerate(ordered)}
    anchors, partners = [], []
    for line in checked(Path(path), config['graph_sha256']).read_text().splitlines():
        key, other = line.split('\t')
        a, b = rows[key], rows[other]
        if (key not in view or other not in view or view[key]['stratum'] != 'rank_error'
                or a['competitor'] != b['gold'] or a['gold'] == b['gold']
                or a['synthetic'] != b['synthetic'] or a['audio_sha256'] == b['audio_sha256']):
            raise ValueError('invalid graph comparison')
        anchors.append(index[key])
        partners.append(index[other])
    if len(set(anchors)) != len(anchors) or not anchors:
        raise ValueError('duplicate or absent graph anchors')
    ai, bi = torch.tensor(anchors), torch.tensor(partners)
    select = torch.tensor([index[k] for k in view])
    nonhard = select[~hard[select]]
    weights = torch.tensor([view[k]['population_weight'] for k in view],dtype=h.dtype)
    leaf = h.detach().requires_grad_()
    def row_kl(x, target):
        return (torch.xlogy(target,target)+torch.xlogy(1-target,1-target)
                -target*F.logsigmoid(x)-(1-target)*F.logsigmoid(-x)).mean(1)
    member = (row_kl(leaf[select], u[select]) * weights).mean()
    repair = normalized_menu_regret(leaf[hard], u[hard], gold[hard]).mean()
    other = menu_regret(leaf[nonhard], u[nonhard], gold[nonhard]).mean()
    edges = graph_regret(leaf, u, gold, ai, bi)
    if not torch.isfinite(edges).all():
        raise ValueError('invalid audio regret')
    terms = dict(member=member, original_error=repair, other_menu=other, audio=edges.mean())
    # Test each term separately on the entire shared table. Zero is allowed on unused/solved cells.
    y = F.one_hot(gold, leaf.shape[1]).bool()
    evidence = {}
    for name, term in terms.items():
        grad, = torch.autograd.grad(term, leaf)
        signed = torch.where(y, -grad, grad)
        if not torch.isfinite(signed).all() or (signed < -1e-15).any():
            raise ValueError('term pushes a shared input opposite its supervised sign')
        evidence[name] = dict(risk=float(term.detach()), opposite_gradient_cells=int((signed < -1e-15).sum()),
                              original_errors_with_strict_gold_signal=int((hard & (grad.gather(1,gold[:,None])[:,0]<0)).sum()))
    return dict(graph_sha256=config['graph_sha256'], edges=len(ai), directed_comparisons=2*len(ai),
                view_rows=len(view), hard_rows=int(hard.sum()), nonhard_view_rows=len(nonhard),
                reference_terms=evidence, coordinate='calibrated logits, before parameter Jacobian')


def audit(config, graph=None):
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
    legacy = read(checked(Path(config['legacy_target_receipt']), config['legacy_target_receipt_sha256']))
    if (legacy['a'], legacy['b'], legacy['reference_wrong']) != (spec['scale']['a'], spec['scale']['b'], int(hard.sum())):
        raise ValueError('historical cap receipt is not comparable')
    z0 = reference_logits(ref, spec['scale'])
    coordinates = {name: repair_budget(s, gold, hard, config['strict_repair_goal'])
                   for name, s in [('raw_head_logit',z0), ('calibrated_probability',q)]}
    # Translation cancels and a>0; retain mathematical ties across the affine map.
    raw = coordinates['raw_head_logit']
    a = spec['scale']['a']
    coordinates['calibrated_logit'] = dict(raw, radius_infimum=a*raw['radius_infimum'],
                                           all_errors_radius_infimum=a*raw['all_errors_radius_infimum'])
    blocked = int((hard & (-gap >= 2*legacy['max_target_shift'])).sum())
    if blocked != legacy['impossible_strict_flip_from_shift_bound']:
        raise ValueError('old bound fails on the full source')
    # Supposing the old fixed cap were applied to the NEW ideal target, does it still prevent repair?
    capped = torch.minimum(torch.maximum(uq, (h-legacy['max_target_shift']).sigmoid()),
                           (h+legacy['max_target_shift']).sigmoid())
    capped_pos = capped.gather(1, gold[:, None])[:, 0]
    capped_rival = capped.masked_fill(y.bool(), -torch.inf).amax(1)
    capped_repaired = int((hard & (capped_pos > capped_rival)).sum())
    if capped_repaired > int(hard.sum()) - blocked:
        raise ValueError('a bounded projection cannot exceed its strict repair ceiling')
    budget = dict(coordinates=coordinates, old_target_shift_cap=legacy['max_target_shift'],
                  old_cap_max_strict_repairs=int(hard.sum())-blocked,
                  new_gold_target_with_old_cap_strict_repairs=capped_repaired)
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
                score_space=result, strict_repair_budget=budget,
                graph_objective=graph_objective_check(config,graph,ordered,rows,view,h,uq,gold,hard) if graph else None, free_output_witness=witness, model_calls=0, measured_full_menu_repairs=None)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('local')
    parser.add_argument('--edges', type=Path, help='verify the reviewed full anchor-partner table')
    args=parser.parse_args()
    print(json.dumps(audit(load_config(args.config,args.local)[0], args.edges), indent=2, allow_nan=False))
