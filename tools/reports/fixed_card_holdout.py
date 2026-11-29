"""Seal independent audio replacements, then score paired native probabilities."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys

from multimodal_jev.baseline import file_hash
from multimodal_jev.context_execution import content_key
from multimodal_jev.fixed_card_sampling import alternatives, identify, norm
from multimodal_jev.fixed_card_select import bind_candidates
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from tools.reports.build_card_tpo_targets import checked_file, jsonl
from tools.reports.run_native_seal_endpoint import bound

SCHEMA = 'jev-fixed-card-holdout-v1'


def directional_neighbors(records, rules, witnesses):
    """Independently labeled cue/target controls, separately from one-word swaps."""
    out = {}
    for positive, negative, up, down in rules['boundary_edits']:
        objects = witnesses.get(positive, [])
        if not objects:
            continue
        sides = defaultdict(list)
        for uid, r in records.items():
            if r['label'] not in (positive,negative):
                continue
            words = set(re.findall(r"\b[\w']+\b", r['word']))
            if words & {up,down} != {up if r['label']==positive else down} or not words & set(objects):
                continue
            if words & {'not',"don't",'never',"can't"}:
                continue
            for obj in sorted(words & set(objects)):
                sides[(r['label'],obj,r['channel'])].append(uid)
        for (label,obj,mic), group in sorted(sides.items()):
            reverse = negative if label==positive else positive
            for uid in group:
                peers = [other for other in sides[reverse,obj,mic]
                         if records[uid]['speaker']!=records[other]['speaker']
                         and records[uid]['audio_sha256']!=records[other]['audio_sha256']]
                candidates = [dict(id=other,cell='boundary:different',peer=reverse,
                                   proof='declared_opposite_cue_same_target') for other in peers]
                if candidates:
                    out[uid] = min([*candidates,*([out[uid]] if uid in out else [])],
                        key=lambda q: content_key([rules['seed'],uid,q['id'],obj]))
    return out


def build(c):
    pool = bound(c['training_pool'])
    train_path = Path(c['training_roster'])
    train = bound(dict(path=train_path, sha256=pool['roster_sha256']))
    if train['source_cards_sha256'] != pool['cards_sha256']:
        raise ValueError('TRAIN exclusion roster and card identity differ')
    rules_pin = bound(c['sampling_contract'])
    if rules_pin['rules'] != pool['rules']:
        raise ValueError('holdout used different TRAIN-frozen transformation rules')
    bank = bound(rules_pin['business_cards'])
    if rules_pin['business_cards']['sha256'] != pool['sources']['business_cards']:
        raise ValueError('holdout semantic rules changed')
    speakers = bound(c['speaker_metadata'])
    dataset = c['dataset']
    root = Path(c['seal']['root'])
    m = bound(dict(path=root/'MANIFEST.json', sha256=c['seal']['sha256']))
    if m['datasets'][dataset]['split'] != 'official_test_clean' or m['target_tuning_allowed'] is not False:
        raise ValueError('Select holdout requires the independent official TEST seal')
    def sealed(kind, name):
        rel = f'{kind}/{dataset}/{name}.json'
        return bound(dict(path=root/rel, sha256=m['files'][rel]))
    rows = sealed('inference', 'rows')
    targets = sealed('scoring', 'targets')
    labels = sealed('inference', 'panel')['candidate_ids']
    blocked_ids = {r['id'] for r in train['rows']}
    blocked_hashes = {r['audio_sha256'] for r in train['rows']}
    if len(rows) != m['datasets'][dataset]['recordings'] or not set(labels) <= set(pool['labels']):
        raise ValueError('holdout roster or labels differ from seal')
    path = Path(c['annotation']['path'])
    checked_file(path, c['annotation']['sha256'])
    annotation = jsonl(path)
    wording = {r['file']: norm(a['sentence']) for a in annotation for r in a['recordings']}
    clean, groups, overlap = {}, {}, 0
    for row, gold in zip(rows, targets, strict=True):
        uid, digest = row['id'], row['audio_sha256']
        if (uid, digest) != (gold['id'], gold['audio_sha256']) or gold['gold'] not in labels:
            raise ValueError('holdout membership changed')
        if uid in blocked_ids or digest in blocked_hashes:
            overlap += 1
            continue
        clean[uid] = dict(synthetic=False, intent=gold['gold'], text=wording.get(uid.removeprefix('slurp:')),
                          audio_sha256=digest)
        groups[uid] = gold['group']
    lookup, rejected = identify(clean, annotation, speakers, pool['rules'])
    peers = {label: set(row['active_peers']) & set(labels) for label,row in bank['cards'].items() if label in labels}
    alternatives_by_id, stats = alternatives(lookup, peers, pool['rules'])
    ordinary = {uid:dict(gold=labels.index(row['intent']),audio_sha256=row['audio_sha256'])
                for uid,row in clean.items()}
    bindings = bind_candidates(dict(candidates=alternatives_by_id,recordings=lookup),
                               ordinary, labels, c['objective'], require_coverage=False)
    # The 60-class official holdout may not include exact sibling prompts.
    # No scores are used to build this separately named direction control.
    controls = directional_neighbors(lookup,pool['rules'],c['boundary_witness'])
    for uid, q in controls.items():
        existing = bindings['anchors'].setdefault(uid,[])
        if any(row['cell']==q['cell'] for row in existing):
            continue
        g = ordinary[uid]['gold']
        evidence = [dict(column=col,member=y,partner_member=1-y,relation='boundary',proof=q['proof'])
                    for col,y in ((g,1),(labels.index(q['peer']),0))]
        existing.append(dict(id=q['id'],cell=q['cell'],supervision=evidence))
    pairs, seen = [], set()
    for uid, options in bindings['anchors'].items():
        for q in options:
            other = q['id']
            a,b = sorted((uid,other))
            for card in q['supervision']:
                col = card['column']
                key = (a,b,col,q['cell'])
                if key in seen or card['relation']=='member_only':
                    continue
                seen.add(key)
                y,y2 = card['member'],card['partner_member']
                if a != uid:
                    y,y2=y2,y
                pairs.append(dict(left=a,right=b,card=labels[col],column=col,cell=q['cell'],
                                  member=y,partner_member=y2,relation=card['relation'],proof=card['proof'],
                                  source_group=sorted({groups[a],groups[b]})))
    cells = [cell for cell, limit in pool['rules']['per_anchor_cell'].items() if limit]
    coverage = {cell:dict(recording_pairs=len({(p['left'],p['right']) for p in pairs if p['cell']==cell}),
                          card_pairs=sum(p['cell']==cell for p in pairs)) for cell in cells}
    if not pairs:
        raise ValueError('no independent frozen Select evidence')
    out = dict(schema=SCHEMA,dataset=dataset,seal_sha256=c['seal']['sha256'],labels=labels,
               card_catalog_sha256=pool['cards_sha256'],pool_manifest_sha256=c['training_pool']['sha256'],
               official_population=len(rows),overlap_excluded=overlap,eligible=len(lookup),rejected=rejected,
               source_annotation_sha256=c['annotation']['sha256'],cells=coverage,pairs=pairs,
               directed_population=stats)
    dst=Path(c['output'])
    if dst.exists():
        if json.loads(dst.read_bytes()) != out:
            raise ValueError('published holdout changed')
    else:
        dst.parent.mkdir(parents=True,exist_ok=True)
        commit_json(dst,out)
    return out


def score(panel, predictions, *, dataset, seal, cards, labels, published_sha):
    if ((panel['schema'],panel['dataset'],panel['seal_sha256'],panel['card_catalog_sha256'],panel['labels']) !=
            (SCHEMA,dataset,seal,cards,labels)):
        raise ValueError('Select holdout and scored native interface differ')
    edges, seen = defaultdict(list), set()
    for q in panel['pairs']:
        a,b,col,cell = (q[k] for k in ('left','right','column','cell'))
        key = (a,b,col,cell)
        boundary = q['relation']=='boundary'
        if (not a<b or key in seen or cell not in panel['cells'] or not 0<=col<len(labels)
                or q['card']!=labels[col] or q['relation'] not in ('equivalent','boundary')
                or boundary != (q['member']!=q['partner_member'])
                or boundary != cell.startswith('boundary:')):
            raise ValueError('invalid or duplicate frozen Select evidence')
        seen.add(key)
        edges[cell].append(q)
    arms, by_cell = {}, {}
    for cell, expected in panel['cells'].items():
        group = edges[cell]
        n = len(group)
        recount = dict(card_pairs=n,recording_pairs=len({(q['left'],q['right']) for q in group}))
        if expected!=recount:
            raise ValueError('Select holdout denominator changed')
        by_cell[cell] = dict(expected, observed=bool(n), source_group_pairs=len({tuple(q['source_group']) for q in group}),
                             card_support=dict(sorted(Counter(q['card'] for q in group).items())),
                             proof_support=dict(sorted(Counter(q['proof'] for q in group).items())))
        for arm, (records, policy) in predictions.items():
            gaps, card_gaps, member_roles = [], defaultdict(list), defaultdict(list)
            for q in group:
                a,b = (records[q[k]]['prob'][q['column']] for k in ('left','right'))
                if not all(math.isfinite(v) and 0<=v<=1 for v in (a,b)):
                    raise ValueError('invalid native probability')
                gap = (2*q['member']-1)*(a-b) if q['relation']=='boundary' else abs(a-b)
                gaps.append(gap)
                card_gaps[q['card']].append(gap)
                if not cell.startswith('boundary:'):
                    y = q['member']
                    member_roles[y].append((gap, (a+b)/2, ((a-y)**2+(b-y)**2)/2))
            gaps.sort()
            stat = dict(mean=math.fsum(gaps)/n if n else None)
            if cell.startswith('boundary:'):
                stat.update(p10=gaps[math.ceil(.1*n)-1] if n else None,
                            directional_errors=sum(g<=0 for g in gaps), directional_error_rate=
                            sum(g<=0 for g in gaps)/n if n else None)
            else:
                stat['p90']=gaps[math.ceil(.9*n)-1] if n else None
                for y, name in ((1, 'member'), (0, 'nonmember')):
                    values = member_roles[y]
                    count = len(values)
                    stat[name] = dict(n=count, mean_gap=math.fsum(v[0] for v in values)/count if count else None,
                                      p90_gap=sorted(v[0] for v in values)[math.ceil(.9*count)-1] if count else None,
                                      mean_probability=math.fsum(v[1] for v in values)/count if count else None,
                                      pair_brier=math.fsum(v[2] for v in values)/count if count else None)
            stat['by_card']={card:dict(n=len(xs),mean=math.fsum(xs)/len(xs))
                             for card,xs in sorted(card_gaps.items())}
            arms.setdefault(arm,dict(policy_id=policy,cells={}))['cells'][cell]=stat
    return dict(schema='jev-audited-fixed-card-probability-v1',pair_sha256=published_sha,
                population=panel['official_population'],cells=by_cell,arms=arms)


if __name__=='__main__':
    result=build(load_config(*sys.argv[1:])[0])
    print(json.dumps({k:result[k] for k in ('dataset','eligible','cells','overlap_excluded')}))
