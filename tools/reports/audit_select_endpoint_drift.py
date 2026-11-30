"""Diagnose two frozen single-card endpoints and their ordinary TRAIN targets on CPU."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from multimodal_jev.evaluation_blocks import checked_plan, read_block


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(path, digest=None):
    data = path.read_bytes()
    if digest:
        require(hashlib.sha256(data).hexdigest() == digest, f'content mismatch: {path}')
    return json.loads(data)


def count(mask):
    return int(np.count_nonzero(mask))


def p90(values):
    return float(np.quantile(values, .9, method='inverted_cdf'))


def outcomes(p, gold):
    rows = np.arange(len(gold))
    rival = p.copy()
    rival[rows, gold] = -np.inf
    winner = np.argmax(p, axis=1)
    best_wrong = np.argmax(rival, axis=1)
    return winner == gold, p[rows, gold], rival[rows, best_wrong], best_wrong, winner


def flips(labels, groups, gold, p1, p2, audit):
    rows = np.arange(len(gold))
    a, g1, w1, c1, k1 = outcomes(p1, gold)
    b, g2, w2, c2, k2 = outcomes(p2, gold)
    for arm, ok, winner in [('stage1', a, k1), ('tpo', b, k2)]:
        sizes = np.bincount(gold, minlength=len(labels)) + np.bincount(winner, minlength=len(labels))
        expected = audit['arms'][arm]
        f1 = np.divide(2*np.bincount(gold[ok], minlength=len(labels)), sizes,
                       out=np.zeros(len(labels)), where=sizes > 0)
        require(np.allclose([f1.mean(), ok.mean()], [expected['top1_macro_f1'], expected['top1_accuracy']],
                            atol=1e-10, rtol=0), 'official scores differ')
    strata = {}
    for name, mask in [('regressed', a & ~b), ('fixed', ~a & b), ('both_wrong', ~a & ~b), ('both_right', a & b)]:
        dg, dw = (g2-g1)[mask], (w2-w1)[mask]
        rank = 1 + (p2[mask] > g2[mask,None]).sum(1)
        strata[name] = dict(n=count(mask), gold_down_wrong_not_up=count((dg < 0) & (dw <= 0)),
            gold_down_wrong_up=count((dg < 0) & (dw > 0)), gold_not_down_wrong_up=count((dg >= 0) & (dw > 0)),
            gold_not_down_wrong_not_up=count((dg >= 0) & (dw <= 0)), mean_delta_gold=float(dg.mean()),
            mean_delta_max_wrong=float(dw.mean()), mean_delta_old_rival=float((p2[rows,c1]-w1)[mask].mean()),
            strongest_rival_changed=count((c1 != c2) & mask), stage2_gold_best_rank=dict(sorted(Counter(rank.tolist()).items())),
            top1_tied_with_gold=count((g2 == w2) & mask))
    require(all(strata[k]['n'] == audit['paired']['stage1'][k] for k in ('fixed','regressed')), 'flip counts differ')
    strata['new_error_confusions'] = [[labels[g], labels[w], n] for (g,w),n in
                                      Counter(zip(gold[a & ~b],k2[a & ~b])).most_common()]
    strata['by_group'] = {group: dict(n=len(ix),regressed=count((a & ~b)[ix]), fixed=count((~a & b)[ix]))
                          for group,ix in groups.items()}
    return strata


def gap_stats(values, names=('stage1','stage2')):
    a,b,c,d = np.array(values).T
    u,v = abs(a-b),abs(c-d)
    return dict(n=len(u), **{names[0]+'_p90':p90(u), names[1]+'_p90':p90(v)}, wider=count(v>u), narrower=count(v<u),
        same=count(v==u), strict_order_reversed=count((a-b)*(c-d)<0),
        both_up=count((c>a)&(d>b)), both_down=count((c<a)&(d<b)),
        mean_low_1=float(np.minimum(a,b).mean()), mean_low_2=float(np.minimum(c,d).mean()),
        mean_high_1=float(np.maximum(a,b).mean()), mean_high_2=float(np.maximum(c,d).mean()),
        variance_1=float(np.mean(u*u)/4), variance_2=float(np.mean(v*v)/4))


def pair_summary(edges, ids, gold, labels, p1, p2, scored, speakers):
    cells = defaultdict(lambda: defaultdict(list))
    speaker_groups = defaultdict(lambda: defaultdict(list))
    index = {uid:i for i,uid in enumerate(ids)}
    both_ok = (p1.argmax(1)==gold) & (p2.argmax(1)==gold)
    for e in edges:
        if e['relation'] != 'equivalent' or not e['member']:
            continue
        i,j,k = index[e['left']], index[e['right']], e['column']
        require(gold[i]==gold[j]==k and e['card']==labels[k], 'misaligned true-card pair')
        v = (p1[i,k],p1[j,k],p2[i,k],p2[j,k])
        cell = cells[e['cell']]
        for key in ['all','both_top1_correct_at_both_endpoints' if both_ok[i] and both_ok[j] else 'others',
                    'card/'+labels[k], 'proof/'+e['proof'], 'source_group/'+'|'.join(e['source_group'])]:
            cell[key].append(v)
        people = {speakers[uid.removeprefix('slurp:')] for uid in (e['left'],e['right'])}
        require(len(people)==(1 if e['cell'].endswith(':same') else 2), 'speaker identity differs')
        for person in people:
            speaker_groups[e['cell']][person].append(v)
    result = {}
    for cell,slices in cells.items():
        res = {k:gap_stats(v) for k,v in slices.items()}
        for arm,key in [('stage1','stage1_p90'), ('tpo','stage2_p90')]:
            baseline = scored['arms'][arm]['cells'][cell]['member']
            require(baseline['n']==res['all']['n'] and abs(baseline['p90_gap']-res['all'][key])<1e-9,
                    'published pair result differs')
        for field in ('card','source_group','speaker'):
            groups = ([v for k,v in res.items() if k.startswith(field+'/')] if field!='speaker' else
                      [gap_stats(v) for v in speaker_groups[cell].values()])
            res[field+'_coverage'] = dict(groups=len(groups),min_pairs=min(v['n'] for v in groups),
                max_pairs=max(v['n'] for v in groups),p90_up=sum(v['stage2_p90']>v['stage1_p90'] for v in groups))
        result[cell] = {k:v for k,v in res.items() if not k.startswith('source_group/')}
    return result


def train_targets(root, digest, policy):
    import torch
    m = pin(root/'MANIFEST.json', digest)
    require(m['source_policy']==policy, 'wrong TRAIN policy')
    files = m['files']
    def tensor(name):
        path = root/name
        require(hashlib.sha256(path.read_bytes()).hexdigest()==files[name], 'wrong TRAIN tensor')
        return torch.load(path,map_location='cpu',weights_only=True)
    ref, targets = tensor('reference.pt').numpy(), tensor('targets.pt').sigmoid().numpy()
    rows = pin(root/'rows.json',files['rows.json'])
    pairs = pin(root/'select-pairs.json',files['select-pairs.json'])
    require(targets.shape==(1,*ref.shape) and ref.shape==(len(rows),len(m['candidate_ids'])), 'TRAIN shapes differ')
    targets = targets[0]
    linked, denominator = defaultdict(list), Counter()
    for uid,links in pairs['anchors'].items():
        for e in links:
            for s,b in zip(e['supervision'],e['reference'],strict=True):
                if s['relation'] != 'equivalent' or not s['member']:
                    continue
                cell = e['cell']
                denominator[cell] += 1
                if e['id'] not in rows:
                    continue
                i,j,k = rows[uid]['index'],rows[e['id']]['index'],s['column']
                require(abs(b-ref[j,k])<1e-6 and rows[uid]['gold']==rows[e['id']]['gold']==k,
                        'TRAIN pair endpoint differs')
                linked[cell].append((ref[i,k],ref[j,k],targets[i,k],targets[j,k]))
    return {k:dict(directed_pairs=n, both_in_ordinary_view=gap_stats(linked[k], ('reference','ordinary_target')) if linked[k] else None)
            for k,n in denominator.items()}


def training_updates(package, root, target_sha, policy):
    from multimodal_jev.context_tpo_probability_gap import verify_gap_update

    receipt = pin(package/'actor/ops/tpo-collected.json')
    require(receipt==pin(root/'receipt.json') and receipt['endpoint']==policy
            and receipt['passed'] and receipt['binding']['target_sha']==target_sha, 'training endpoint mismatch')
    optimizer_sha = receipt['binding']['optimizer_sha']
    plan = pin(package/'actor/package/entry/optimizer-buckets.json', optimizer_sha)
    expected = [b['real'] for b in plan['updates']]
    require(plan['target_sha']==target_sha and len(expected)==receipt['updates']
            and sum(expected)==receipt['real_exposures'], 'optimizer schedule mismatch')
    target = pin(package/'targets/MANIFEST.json', target_sha)
    objective = target['fixed_card_select']['objective']
    components = ('member','invariance','boundary')
    counts, steps, sums = Counter(), Counter(), Counter()
    nonzero = Counter()
    for step, batch in enumerate(plan['updates'],1):
        row = pin(root/f'update-{step:04d}.json')
        verify_gap_update(row,step,expected,select=True)
        require(row['optimizer_sha']==optimizer_sha and row['select_cells']==batch['select_cells'],
                'update sampling mismatch')
        counts.update(row['select_cells'])
        steps.update(k for k,v in row['select_cells'].items() if v>0)
        metrics = row['metrics']
        parts = {k:metrics['jev/select_'+k]*objective[k]*objective['weight_in_card_units']/len(target['candidate_ids'])
                 for k in components}
        require(np.isclose(sum(parts.values()),metrics['jev/select_cost'],rtol=1e-5,atol=1e-9),
                'weighted Select components do not reproduce actor loss')
        parts['total_loss'] = metrics['jev/tpo_loss']
        nonzero.update(k for k,v in parts.items() if v>0)
        for k,v in parts.items():
            sums[k] += row['real']*v
    require(counts==target['fixed_card_select']['cells'], 'total pair exposure differs')
    return dict(steps=len(expected), pairs=dict(counts), steps_with_pairs=dict(steps),
                steps_with_positive_cost=dict(nonzero),
                anchor_weighted_mean_loss={k:v/sum(expected) for k,v in sums.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ('package','blocks','updates','speaker_contract','local','output'):
        ap.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    ap.add_argument('--transfer-panel', required=True, help='independent transfer panel in the score receipt')
    args = ap.parse_args()
    ev = args.package/'eval'
    entry = ev/'package/entry'
    cfg = pin(entry/'score.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    official = pin(ev/'ops/score-collected.json')
    plan = checked_plan(args.blocks,cfg['queue']['namespace'])
    require(plan['sha256']==official['replica_audit']['plan_sha256']==pin(ev/'ops/block-plan-collected.json')['plan_sha256'],
            'plan identity differs')
    from multimodal_jev.local_config import resolve
    speaker_pin = resolve(pin(args.speaker_contract)['speaker_metadata'], pin(args.local)['macros'])[0]
    speaker_map = defaultdict(set)
    for group in pin(Path(speaker_pin['path']),speaker_pin['sha256']).values():
        for name,row in group['recordings'].items():
            speaker_map[name].add(row.get('usrid'))
    speakers = {name:next(iter(people)) for name,people in speaker_map.items() if len(people)==1}
    held = cfg['fixed_card_holdout']
    panel = pin(entry/Path(held['path']).name,held['sha256'])
    report = dict(plan_sha256=plan['sha256'], holdout_sha256=held['sha256'], policies=plan['plan']['policies'],datasets={})
    require(args.transfer_panel != held['dataset'], 'transfer panel must be independent of the source panel')
    for ds in (held['dataset'], args.transfer_panel):
        cache = cfg['endpoints'][ds]['cache']
        seal = Path(cache['seal']['root'])
        digest = official['seals'][ds]
        require(cache['seal']['sha256']==plan['plan']['inputs'][ds]['seal_sha256']==digest,'wrong evaluation seal')
        files = pin(seal/'MANIFEST.json', digest)['files']
        def read_part(rel):
            return pin(seal/rel,files[rel])
        labels = read_part(f'inference/{ds}/panel.json')['candidate_ids']
        truth = read_part(f'scoring/{ds}/targets.json')
        if 'test_roster' in cache:
            roster = cache['test_roster']
            only = set(pin(entry/Path(roster['path']).name,roster['sha256']))
            truth = [t for t in truth if t['id'] in only]
            require(len(truth)==len(only),'missing held-out rows')
        ids=[t['id'] for t in truth]
        gold=np.array([labels.index(t['gold']) for t in truth])
        groups=defaultdict(list)
        for i,t in enumerate(truth):
            groups[t['group']].append(i)
        audit=official['datasets'][ds]
        arrays=[]
        for arm in ('stage1','tpo'):
            require(plan['plan']['policies'][arm]==audit['arms'][arm]['policy_id'],'arm mismatch')
            jobs=[b for b in plan['plan']['blocks'] if (b['dataset'],b['arm'])==(ds,arm)]
            with ThreadPoolExecutor(max_workers=cfg['io_workers']) as pool:
                rows=[r for data in pool.map(lambda b:read_block(args.blocks,plan,b),jobs) for r in data['prob']['records']]
            lookup={r['id']:r['prob'] for r in rows}
            require(len(rows)==len(ids)==len(lookup) and set(lookup)==set(ids), 'population differs')
            arrays.append(np.array([lookup[uid] for uid in ids]))
        stats=flips(labels,groups,gold,*arrays,audit)
        if ds==held['dataset']:
            # Source groups are often single utterances. Retain coverage, never raw recording rows.
            del stats['by_group']
            require(panel['labels']==labels and panel['seal_sha256']==digest,'wrong SLURP axes')
            stats['true_card_pairs']=pair_summary(panel['pairs'],ids,gold,labels,*arrays,audit['fixed_card_select'],speakers)
        report['datasets'][ds]=stats
    report['train_target_sha256']=cfg['binding']['target_sha']
    report['train_reference_to_target']=train_targets(args.package/'targets',cfg['binding']['target_sha'],
                                                      report['policies']['stage1'])
    report['updates']=training_updates(args.package,args.updates,cfg['binding']['target_sha'],report['policies']['tpo'])
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
