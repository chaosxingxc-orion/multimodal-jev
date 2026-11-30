"""Publish a successor to an audited ordinary target view, reusing immutable ordinary files."""
import json
import os
from collections import Counter, defaultdict
import math
import torch
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from multimodal_jev.baseline import file_hash
from multimodal_jev.context_execution import map_io
from multimodal_jev.fixed_card_select import bind_candidates, validate_objective
from multimodal_jev.local_checkpoint import commit_json,sync_directory
from multimodal_jev.local_config import load_config
from tools.reports.build_card_tpo_targets import checked_file
from tools.reports.card_scoring_benchmark import pinned


def stage1_credit(original, targets, rows, pairs, spec, gap_spec):
    """Credit at the frozen endpoint, after actual mining, in actor loss units."""
    n, width = original.shape
    if (n != len(rows) or sorted(r['index'] for r in rows.values()) != list(range(n))
            or targets.shape != (n, width) or not torch.isfinite(targets).all()
            or not ((original >= 0) & (original <= 1)).all()):
        raise ValueError('invalid frozen arrays for Select credit')
    gold = torch.empty(n, dtype=torch.long)
    for row in rows.values():
        gold[row['index']] = row['gold']
    q = targets.sigmoid()
    rival = original.scatter(1, gold[:, None], -1.).argmax(1)
    pos, neg = original.gather(1, torch.stack((gold, rival), dim=1)).unbind(1)
    eligible = q.gather(1, gold[:, None]).squeeze(1) > q.scatter(1, gold[:, None], -1.).amax(1)
    margin_active = eligible & (pos-neg < gap_spec['margin'])
    ordinary = dict(projection=float((original-q).abs().mean()),
                    margin=float((((pos*(1-pos)+neg*(1-neg))*margin_active)*gap_spec['weight']).mean()),
                    margin_active=int(margin_active.sum()))
    coverage = defaultdict(Counter)
    grouped = defaultdict(Counter)
    credit = defaultdict(Counter)
    for uid, options in pairs['anchors'].items():
        counts = Counter(pair['cell'] for pair in options)
        index = rows[uid]['index']
        left, right = Counter(), Counter()
        for i, pair in enumerate(options):
            cell = pair['cell']
            coverage[cell]['audio_pairs'] += 1
            grouped[cell][rows[uid]['stratum']] += 1
            evidence = pair['supervision']
            weight = spec['weight_in_card_units'] / (width*len(counts)*counts[cell]*len(evidence))
            for j, (s, b) in enumerate(zip(evidence, pair['reference'], strict=True)):
                col, y, other, relation = (s[k] for k in ('column', 'member', 'partner_member', 'relation'))
                a = float(original[index, col])
                if not 0 <= b <= 1:
                    raise ValueError('invalid frozen partner probability')
                coverage[cell][relation] += 1
                terms = {'member': (a-y, b-other)}
                if relation == 'equivalent':
                    terms['invariance'] = (2*(a-b), 2*(b-a))
                if relation == 'boundary':
                    sign = 2*y-1
                    shortfall = max(0., spec['margin']-sign*(a-b))
                    coverage[cell]['margin_active'] += int(shortfall > 0)
                    terms['boundary'] = (-2*sign*shortfall, 2*sign*shortfall)
                for term, (ga, gb) in terms.items():
                    scale = weight * spec[term]
                    left[cell, term, col] += ga*a*(1-a)*scale
                    right[cell, term, i, j] += gb*b*(1-b)*scale
        for keyed in (left, right):
            for (cell, term, *_), value in keyed.items():
                credit[cell][term] += abs(value)
    return dict(ordinary_anchors=n, ordinary=ordinary,
                by_cell={cell: dict(counts=dict(counts), strata=dict(grouped[cell]),
                                   logit_gradient_l1_per_ordinary_anchor={k: v/n for k,v in credit[cell].items()})
                         for cell, counts in sorted(coverage.items())})


def build(c):
    pool,base,dst=map(Path,(c['pool'],c['ordinary'],c['output']))
    p=json.loads((pool/'MANIFEST.json').read_bytes())
    m=json.loads((base/'MANIFEST.json').read_bytes())
    spec=c['objective'];validate_objective(spec)
    if (m['schema']!='jev-tpo-reward-view-v1' or 'fixed_card_select' in m or 'frozen_probability' in m or
        any(p[k]!=v for k,v in dict(policy_id=m['source_policy'],cards_sha256=m['files']['cards.json'],
            arm=m['card_input']['arm'],checkpoint_sha256=m['card_input']['checkpoint_sha256'],
            roster_sha256=m['full_score_roster_sha256'],labels=m['candidate_ids']).items())):
        raise ValueError('ordinary targets and replacement data differ in endpoint, card or roster')
    rows=pinned(dict(path=base/'rows.json',sha256=m['files']['rows.json']))
    if (len(rows)!=m['recordings'] or m['view_sha256']!=m['files']['rows.json'] or
            m['realized_replay_fraction']!=m['sampling']['replay_fraction'] or
            m['sampling']['calibration_report_sha256']!=m['files']['mining-calibration.json']):
        raise ValueError('ordinary population or fitted mining identity differs')
    pairs=bind_candidates(pinned(dict(path=pool/'pool.json',sha256=p['files']['pool.json'])),rows,p['labels'],spec)
    # Pin the reference probabilities for the extra forward, from previously scored, audited blocks.
    from tools.reports.build_card_tpo_targets import score_spec
    score=Path(c['score']); s=score_spec(score/'entry/score.json')
    checked_file(score/'audit.json',m['reference_sha256'])
    from tools.reports.audit_card_scoring_benchmark import predictions
    audit=json.loads((score/'audit.json').read_bytes())
    identity=dict(full_sha256=p['roster_sha256'], policy_id=p['policy_id'],
                  policy_sha256=m['source_policy_sha256'])
    if (any(audit[k]!=v for k,v in identity.items()) or
        audit['passed'] is not True or audit['container_exited'] is not True or
        audit['checkpoint_sha256']!=p['checkpoint_sha256'] or audit['labels']!=p['labels'] or
        s['cards']['sha256']!=p['cards_sha256']):
        raise ValueError('paired reference lineage differs')
    full=pinned(dict(path=score/'entry/full.json',sha256=p['roster_sha256']))
    roster=[r['id'] for r in full['rows']]
    if (len(set(roster))!=len(roster) or len(roster)!=audit['recordings'] or
            audit['pairs']!=len(roster)*len(p['labels']) or full['labels']!=p['labels']):
        raise ValueError('audited TRAIN roster differs')
    if 'score_sha256' in audit:
        from tools.reports.card_scoring_multihost import block_tasks
        jobs=[(dict(path=path,sha256=digest),ids,lineage)
              for digest,path,lineage,ids,_,_,_ in block_tasks(score,s,full,audit)]
    else:
        receipt=json.loads((score/'ops/score-collected.json').read_bytes())
        if (receipt!=json.loads((score/'collected/score/receipt.json').read_bytes()) or
            any(receipt[k]!=v for k,v in identity.items()) or
            audit['admission_sha256']!=receipt['admission_sha256'] or
            len(receipt['workers'])!=len(s['devices'])):
            raise ValueError('paired reference receipt differs')
        # Audit pins each worker result; each result pins its ordered blocks. Reuse
        # that chain, checking both exact UID coverage and the requested probabilities.
        from tools.reports.card_scoring_benchmark import scoring_lineage
        jobs=[]
        size=s['formal']['recordings_per_block']
        for i,(worker,proof) in enumerate(zip(receipt['workers'],audit['workers'],strict=True)):
            root=score/'collected/score'/f'worker-{i}'
            if (worker!=pinned(dict(path=root/'result.json',sha256=proof['result_sha256'])) or
                    worker['device']!=s['devices'][i]):
                raise ValueError('worker receipt is detached from score audit')
            lineage=scoring_lineage(s,i)
            if worker['lineage']!=lineage: raise ValueError('worker belongs to another score')
            ids=roster[i::len(s['devices'])]
            for offset,block in zip(range(0,len(ids),size), worker['blocks'], strict=True):
                if block['name']!=f'block-{offset//size:06d}.json': raise ValueError('wrong score block order')
                jobs.append((dict(path=root/block['name'],sha256=block['sha256']),ids[offset:offset+size],lineage))
    def extract(job):
        pin,ids,lineage=job
        selected=pairs['partners'].keys() & ids
        if not selected: return {}
        block=pinned(pin)
        if block['lineage']!=lineage: raise ValueError('partner score block belongs to another worker')
        probs,_=predictions(block['payload'],ids,p['labels'],audit['batch_rows'])
        return {uid:probs[uid] for uid in selected}
    pieces,_=map_io(extract,jobs,workers=c['execution']['io_workers'])
    refs={uid:v for piece in pieces for uid,v in piece.items()}
    if refs.keys()!=pairs['partners'].keys(): raise ValueError('missing replacement reference')
    for qs in pairs['anchors'].values():
        for q in qs:
            q['reference']=[refs[q['id']][s['column']] for s in q['supervision']]
    # Measure Select on the same card on both recordings, separately for members
    # and nonmembers. Top-1 can stay unchanged even at a large probability gap.
    checked_file(base/'reference.pt', m['files']['reference.pt'])
    original=torch.load(base/'reference.pt', map_location='cpu', weights_only=True)
    checked_file(base/'targets.pt', m['files']['targets.pt'])
    targets=torch.load(base/'targets.pt', map_location='cpu', weights_only=True)
    if targets.shape != (1, len(rows), len(p['labels'])):
        raise ValueError('Select credit requires the registered single ordinary target epoch')
    if spec.get('normalization')=='global_valid_edges':
        if m['sampling'].get('select_pool_manifest_sha256') != file_hash(pool/'MANIFEST.json'):
            raise ValueError('pair-mined anchors and actor replacements use different pools')
        for uid, edges in pairs['anchors'].items():
            for edge in edges:
                edge['anchor_reference'] = [float(original[rows[uid]['index'],s['column']]) for s in edge['supervision']]
        # Actual global edge denominators depend on the optimizer bucket schedule,
        # which is published after this view. Do not publish the legacy gradient proxy.
        credit = dict(normalization='global_valid_edges', measured_at='optimizer_updates')
    else:
        credit = stage1_credit(original, targets[0], rows, pairs, spec, m['probability_gap'])
    slices=defaultdict(list)
    for uid,qs in pairs['anchors'].items():
        for pair in qs:
            for evidence,b in zip(pair['supervision'],pair['reference'],strict=True):
                col=evidence['column']
                a=float(original[rows[uid]['index'],col])
                if not math.isfinite(a) or not 0<=a<=1: raise ValueError('invalid anchor probability')
                if evidence['relation']=='member_only':
                    continue
                # Invariance is an absolute gap. For flips report the signed
                # member-minus-nonmember gap so a move in the wrong direction is visible.
                gap=(a-b)*(2*evidence['member']-1) if evidence['relation']=='boundary' else abs(a-b)
                slices[pair['cell'], 'gold' if evidence['member'] else 'competitor'].append(gap)
    baseline={}
    for (cell,side),values in sorted(slices.items()):
        values.sort()
        baseline.setdefault(cell,{})[side]=dict(n=len(values), mean=sum(values)/len(values),
            p10=values[math.ceil(.1*len(values))-1],p90=values[math.ceil(.9*len(values))-1])
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'targets';stage.mkdir()
        for k,v in m['files'].items():
            checked_file(base/k,v);os.link(base/k,stage/k)
        commit_json(stage/'select-pairs.json',pairs)
        manifest=dict(m,files=dict(m['files'],**{'select-pairs.json':file_hash(stage/'select-pairs.json')}),
            fixed_card_select=dict(supervision_schema='jev-select-per-card-v1',
            objective=spec,pool_sha256=file_hash(pool/'MANIFEST.json'),
            ordinary_sha256=file_hash(base/'MANIFEST.json'),anchors=len(pairs['anchors']),cells=pairs['cells'],
            stage1_probability_gaps=baseline,stage1_logit_credit=credit))
        commit_json(stage/'MANIFEST.json',manifest)
        if dst.exists():
            for f in stage.iterdir():checked_file(dst/f.name,file_hash(f))
        else:stage.rename(dst);sync_directory(dst.parent)
    return manifest['fixed_card_select']


if __name__=='__main__':
    print(json.dumps(build(load_config(*sys.argv[1:])[0])))
