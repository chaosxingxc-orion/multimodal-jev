"""Recount every archived endpoint decision; run from the immutable evaluation root."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


def read(path, digest=None):
    raw = Path(path).read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'content mismatch: {path}')
    return json.loads(raw)


def key(value):
    raw = json.dumps([value], sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def local_path(s):
    return Path('entry', s[len('/jev-entry/'):]) if s.startswith('/jev-entry/') else Path(s)


def ray_class(before, after, gold):
    """Strict wins along the observed probability displacement, using exact binary ratios.

    No extrapolated prediction is produced. A ray outside [0,1] even on one
    card cannot represent a probability vector, so constrain all coordinates.
    """
    left, right = (list(map(Fraction, values)) for values in (before, after))
    initial = [left[gold] - s for j, s in enumerate(left) if j != gold]
    if min(initial) >= 0:
        return None  # reference top tie and reference strict correct are separate populations
    final = [right[gold] - s for j, s in enumerate(right) if j != gold]
    if min(final) > 0:
        return 'strictly_fixed'
    lower, upper = Fraction(0), None
    for start, end in zip(initial, final, strict=True):
        slope = end - start
        if start <= 0 and slope <= 0:
            return 'no_gain_against_an_initial_leader_or_tie'
        if slope > 0:
            lower = max(lower, -start / slope)
        elif slope < 0:
            hi = -start / slope
            upper = hi if upper is None else min(upper, hi)
    if upper is not None and lower >= upper:
        return 'incompatible_rivals'
    limit = min(((1-a)/(b-a) if b>a else a/(a-b)
                 for a,b in zip(left,right,strict=True) if a!=b), default=None)
    if limit is not None and lower >= limit:
        return 'outside_probability_range'
    return 'feasible_only_before_endpoint' if lower < 1 else 'feasible_only_after_endpoint'


def audit(score_sha, plan_sha):
    metrics = read('metrics.json', score_sha)
    config = read('entry/score.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    plan_blob = read('sample-blocks/plan.json')
    plan = plan_blob['plan']
    if key(plan) != plan_sha or plan_blob['sha256'] != plan_sha:
        raise ValueError('plan identity changed')
    outputs = defaultdict(lambda: defaultdict(dict))
    for block in plan['blocks']:
        ds, arm = block['dataset'], block['arm']
        payload = read(Path('sample-blocks') / (block['key'] + '.json'))
        products = payload['products']
        prob = products['prob']
        if (payload['sha256'] != key(products) or payload['plan_sha256'] != plan_sha
                or payload['block'] != block['key'] or prob['policy_id'] != plan['policies'][arm]
                or [r['id'] for r in prob['records']] != block['ids']):
            raise ValueError('block identity changed')
        dest = outputs[ds][arm]
        for r, width in zip(prob['records'], block['widths'], strict=True):
            if r['id'] in dest or len(r['prob']) != width or not all(0 <= p <= 1 for p in r['prob']):
                raise ValueError('duplicate or invalid archived scores')
            dest[r['id']] = r['prob']
    population = {}
    counts = {}
    progress = {}
    rays = {}
    for ds, arms in outputs.items():
        cache = config['endpoints'][ds]['cache']
        root = local_path(cache['seal']['root'])
        seal = read(root/'MANIFEST.json', metrics['seals'][ds])
        if metrics['seals'][ds] != plan['inputs'][ds]['seal_sha256']:
            raise ValueError('seal identity changed')
        def part(rel):
            return read(root/rel, seal['files'][rel])
        targets = part(f'scoring/{ds}/targets.json')
        rows = {r['id']: r for r in part(f'inference/{ds}/rows.json')}
        population[ds] = {r['id'] for r in targets}
        if (len(population[ds]) != len(targets) or population[ds] != rows.keys()
                or any(arms[a].keys() != rows.keys() for a in ('stage1','tpo'))):
            raise ValueError('incomplete paired roster')
        panel_name = f'inference/{ds}/panel.json'
        shared = part(panel_name) if panel_name in seal['files'] else None
        panels = {} if shared else part(f'inference/{ds}/panels.json')
        groups = defaultdict(Counter)
        movements = defaultdict(Counter)
        directions = Counter()
        for row in targets:
            uid = row['id']
            if row['audio_sha256'] != rows[uid]['audio_sha256']:
                raise ValueError('different source audio')
            panel = shared or panels[rows[uid]['panel']]
            labels = [q['id'] for q in panel['questions']]
            g = labels.index(row['gold'])
            a, b = (arms[arm][uid] for arm in ('stage1','tpo'))
            if len(a) != len(labels) or len(b) != len(a):
                raise ValueError('different menus')
            winner = lambda x: max(range(len(x)), key=x.__getitem__)
            rival = lambda x: max(i for j,i in enumerate(x) if j != g)
            left, right = winner(a) == g, winner(b) == g
            kind = ('retained' if right else 'new') if left else ('fixed' if right else 'persistent')
            sign = lambda x: 'up' if x > 0 else 'down' if x < 0 else 'flat'
            groups[kind][sign(b[g]-a[g])+'/'+sign(rival(b)-rival(a))] += 1
            if a[g] < rival(a):
                directions[ray_class(a, b, g)] += 1
            rank = lambda x: sum(p > x[g] for p in x)
            change = (b[g]-rival(b)) - (a[g]-rival(a))
            movements[kind][sign(rank(a)-rank(b))+'/'+sign(change)] += 1
        counts[ds] = groups
        progress[ds] = movements
        rays[ds] = directions
    comb = config['official_combination']
    if population[comb['clean']] & population[comb['extra']]:
        raise ValueError('official aggregation overlaps')
    counts[comb['dataset']] = {k: counts[comb['clean']][k]+counts[comb['extra']][k]
                                for k in ('fixed','persistent','new','retained')}
    progress[comb['dataset']] = {k: progress[comb['clean']][k]+progress[comb['extra']][k]
                                 for k in counts[comb['dataset']]}
    rays[comb['dataset']] = rays[comb['clean']] + rays[comb['extra']]
    out = {}
    for ds, groups in counts.items():
        total = {k:sum(groups.get(k,{}).values()) for k in ('fixed','persistent','new','retained')}
        n = sum(total.values())
        panel = metrics['datasets'][ds]
        for arm, hit in [('stage1',total['new']+total['retained']),('tpo',total['fixed']+total['retained'])]:
            m = panel['arms'][arm]
            if n != m['queries'] or not math.isclose(m['top1_accuracy'], hit/n, abs_tol=1e-12):
                raise ValueError('official counts disagree: '+ds)
        original = panel.get('paired',{}).get('stage1')
        if original and (total['fixed'],total['new']) != (original['fixed'],original['regressed']):
            raise ValueError('paired transition mismatch')
        out[ds] = dict(population=n,counts=total,gold_and_max_rival_direction=groups,rank_and_margin_progress=progress[ds],
                       strict_error_probability_ray=rays[ds])
    return dict(score_sha=score_sha,plan_sha=plan_sha,blocks=len(plan['blocks']),datasets=out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('score_sha')
    parser.add_argument('plan_sha')
    args = parser.parse_args()
    print(json.dumps(audit(args.score_sha, args.plan_sha), indent=2, allow_nan=False))
