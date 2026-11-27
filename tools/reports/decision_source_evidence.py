"""Reproduce old finite results under stricter isolation; build TRAIN-only, score-blind partner rosters."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata

import numpy as np
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.context_execution import map_io
from multimodal_jev.decision_coverage_gate import assess
from multimodal_jev.local_checkpoint import commit_file, commit_json, sync_directory
from multimodal_jev.local_config import load_config
from multimodal_jev.local_runtime_storage import check_paths
from tools.reports.review_decision_finite import review


def read(path):
    return json.loads(path.read_bytes())


def checked(path, sha):
    if file_hash(path) != sha:
        raise ValueError('changed input: '+path.name)
    return path


def tag(text):
    return hashlib.sha256(text.encode()).hexdigest()


def annotations(specs, needed):
    out={}
    for spec in specs:
        with checked(Path(spec['path']),spec['sha256']).open() as stream:
            for line in stream:
                v=json.loads(line)
                text=' '.join(unicodedata.normalize('NFKC',v['sentence']).casefold().split())
                if not text:
                    raise ValueError('missing source wording')
                identity=tag(text),str(v['slurp_id']),v['scenario']+'_'+v['action']
                for rec in v['recordings']:
                    uid='slurp:'+rec['file']
                    if uid in needed:
                        out.setdefault(uid,set()).add(identity)
    if out.keys()!=needed:
        raise ValueError('missing source annotation')
    return out


def components(rows, annotations):
    """Link aliases transitively, including multiple native IDs for one recording."""
    parent={}
    def find(k):
        parent.setdefault(k,k)
        while parent[k]!=k:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    nodes={}
    for uid,r in rows.items():
        ann=annotations[uid]
        if not ann or {a[2] for a in ann}!={r['intent']}:
            raise ValueError('supervised gold and official source disagree')
        keys={('group',r['group']),('audio',r['audio_sha256'])}
        keys.update(('text',a[0]) for a in ann)
        keys.update(('native',a[1]) for a in ann)
        root=min(find(k) for k in keys)
        for k in keys:
            parent[find(k)]=root
        nodes[uid]=root
    return {uid:find(k) for uid,k in nodes.items()}


def fraction(correct, tied, weight):
    return float(np.average(correct+0.5*tied,weights=weight))


def compare_pair(x, y, g, rival):
    # The double difference cancels any shared offset specific to either audio or either card.
    a=x[g]-y[g]; b=y[rival]-x[rival]
    return a,b,a+b


def audit(c):
    torch.set_num_threads(c['cpu_threads'])
    pool=Path(c['pool']);m=read(checked(pool/'MANIFEST.json',c['pool_sha256']))
    score=read(checked(Path(c['score_audit']),m['reference_sha256']))
    if not (score['passed'] is True and score['container_exited'] is True and score['policy_id']==m['source_policy']
            and score['full_sha256']==m['view_sha256'] and score['labels']==m['candidate_ids']):
        raise ValueError('source reference lineage')
    map_io(lambda k:checked(pool/k,m['files'][k]),['rows.json','reference.pt','calibration.json'],workers=c['io_workers'])
    rows=read(pool/'rows.json'); order=sorted(rows,key=lambda u:rows[u]['index'])
    ref=torch.load(pool/'reference.pt',weights_only=True,map_location='cpu').double()
    labels=m['candidate_ids'];g=np.array([rows[u]['gold'] for u in order])
    if (ref.shape!=(len(order),len(labels)) or len(order)!=m['recordings'] or
        [rows[u]['index'] for u in order]!=list(range(len(order))) or not ((ref>0)&(ref<1)).all() or
        any(rows[u]['id']!=u or labels[rows[u]['gold']]!=rows[u]['intent'] for u in order)):
        raise ValueError('misaligned source scores')
    p=ref.numpy();z=ref.logit().numpy();pos=p[np.arange(len(g)),g];w=p.copy();w[np.arange(len(g)),g]=-np.inf
    rival=w.argmax(1); gap=pos-w.max(1); rank=1+(p>pos[:,None]).sum(1)+((p==pos[:,None])&(np.arange(len(labels))<g[:,None])).sum(1)
    if not np.array_equal(rival,[rows[u]['competitor'] for u in order]):
        raise ValueError('wrong competitor order')
    cal={v['id']:dict(intent=v['intent'],group=v['source_group'],audio_sha256=v['audio_sha256']) for v in read(pool/'calibration.json')}
    if rows.keys() & cal.keys(): raise ValueError('calibration overlaps source')
    ann=annotations(c['annotations'],rows.keys()|cal.keys())
    allrows={**rows,**cal}; comp=components(allrows,ann)
    textof={u:next(iter({t[0] for t in ann[u]})) for u in allrows}
    if any(len({v[0] for v in a})!=1 for a in ann.values()):
        raise ValueError('multiple wordings for recording')
    root=Path(c['independent_root']);entry=root/'package'/'entry'
    plan=read(checked(entry/'optimizer-buckets.json',c['independent_sha256']))
    prev=read(checked(Path(c['development_plan']),c['development_sha256']))
    receipt=read(checked(root/'ops-admission/finite-collected.json',c['receipt_sha256']))
    frozen=read(checked(entry/'targets/MANIFEST.json',plan['target_sha']))
    if (prev['target_sha']!=plan['target_sha'] or plan['excluded_plan']!=c['development_sha256'] or
        frozen['pool_manifest_sha256']!=c['pool_sha256'] or frozen['candidate_ids']!=labels):
        raise ValueError('incompatible finite panel lineage')
    out=Path(c['finite_scores']);review(entry,out,receipt,independent=True)
    indices=lambda plan,key:[s['id'] for i in plan[key] for s in plan['updates'][i]['slots'] if not s['padding']]
    dev,fit,hold=indices(prev,'finite'),indices(plan,'finite'),indices(plan,'independent')
    keys=lambda ids:{comp[u] for u in ids}
    calkeys=keys(cal)
    forbidden=keys(dev+fit+hold)|calkeys
    actors={r['id']:r['prob'] for i in range(plan['world']) for r in read(out/f'rank-{i}'/'decision-independent.json')}
    if set(actors)!=set(hold):raise ValueError('finite score coverage')
    fr=read(checked(entry/'targets/rows.json',frozen['files']['rows.json']))
    masks={name:{u for u in hold if comp[u] in excluded} for name,excluded in
           [('development',keys(dev)),('two_updates',keys(fit)),('calibration',calkeys)]}
    clean=[u for u in hold if not any(u in v for v in masks.values())]
    # Require a component fit to only one official label before treating identical wording as an invariant.
    by_comp=defaultdict(set)
    for u in order:by_comp[comp[u]].add(rows[u]['intent'])
    eligible=[rows[u]['index'] for u in order if comp[u] not in forbidden]
    multiclass={key for key,val in by_comp.items() if len(val)>1}
    eps=frozen['decision_reward']['roundoff']
    def sensitivity(ids):
        ix=[rows[u]['index'] for u in ids];gold=torch.tensor(g[ix]); relative=assess(
           ref[ix],torch.tensor([actors[u] for u in ids],dtype=torch.double),gold,
           torch.tensor([fr[u]['decision_active'] for u in ids]),torch.tensor([fr[u]['stratum']=='replay' for u in ids]),eps)
        return relative
    report=dict(pool_manifest=c['pool_sha256'],score_audit=m['reference_sha256'],panels=[c['development_sha256'],c['independent_sha256']],
        scoring_labels=len(labels),pool=len(rows),annotations=[v['sha256'] for v in c['annotations']],
        component_overlap={k:len(v) for k,v in masks.items()},removed_combined=len(hold)-len(clean),
        recording_n_calibration_related=sum(comp[u] in calkeys for u in rows),
        original_receipt=c['receipt_sha256'],clean_finite=sensitivity(clean),
        unexposed_population=len(eligible),unexposed_components=len({comp[order[i]] for i in eligible}))
    # Per source/recording type, gold-rival negatives receive equal component mass.
    partners=defaultdict(list); members=defaultdict(list); reverse=defaultdict(list); hard=defaultdict(list)
    for i in eligible:
        u=order[i]
        if comp[u] in multiclass:continue
        partners[(g[i],rows[u]['synthetic'])].append(i)
        members[textof[u],g[i]].append(i)
        if gap[i]<0:
            reverse[int(g[i]),int(rival[i])].append(i)
            hard[int(g[i]),int(rival[i]),rows[u]['synthetic']].append(i)
    for key,ids in list(partners.items()):
        groups=Counter(comp[order[i]] for i in ids)
        partners[key]=(np.array(ids),np.array([1/groups[comp[order[i]]] for i in ids]))
    records=[]; details=defaultdict(list); counts=Counter();replica_combinations=Counter()
    for i in eligible:
        if gap[i]>=0:continue
        u=order[i];r=rows[u];a,b=g[i],rival[i];stratum='rank2' if rank[i]==2 else 'rank3' if rank[i]==3 else 'rank4plus'
        if comp[u] in multiclass:
            counts[stratum+':mixed_supervision']+=1;continue
        if (b,r['synthetic']) not in partners:
            counts[stratum+':no_negative']+=1;continue
        others,weights=partners[b,r['synthetic']]
        # All partners have another gold, pure components, identical real/synthetic status.
        # Sample with weights proportional to 1 / multiplicity, independent of model probabilities.
        seed=int(tag(str(c['seed'])+':'+u)[:16],16)
        rng=np.random.default_rng(seed); j=int(rng.choice(others,p=weights/weights.sum()))
        dg,dr,rect=compare_pair(z[i],z[others].T,a,b)
        percent=fraction(dg>0,dg==0,weights)
        signs=(fraction(rect>0,rect==0,weights), float(np.average((dg>0)&(dr>0),weights=weights)))
        twins=[k for k in members[textof[u],a] if rows[order[k]]['audio_sha256']!=r['audio_sha256']]
        rx='none' if not twins else 'strict_winner' if any(gap[k]>0 for k in twins) else 'none_strict'
        twin=None if not twins else order[min(twins,key=lambda k:tag(str(c['seed'])+':'+u+':'+order[k]))]
        counts[stratum+':included']+=1
        mutual=hard.get((b,a,r['synthetic']),[])
        k=None if not mutual else min(mutual,key=lambda k:tag(f"{c['seed']}:{u}:{order[k]}"))
        info=None
        if k is not None:
            G,R,D=compare_pair(z[i],z[k],a,b)
            if D>=0:raise ValueError('strict mutual reversals cannot have nonnegative interaction')
            info='both_wrong' if G<0 and R<0 else 'only_gold_card_wrong' if G<0 else 'only_rival_card_wrong' if R<0 else 'inconsistent'
            counts[stratum+':reverse_'+info]+=1
        record=dict(anchor=u,gold=labels[a],rival=labels[b],rank=int(rank[i]),negative=order[j],replica=twin,
                    mutual_negative=order[k] if k is not None else None)
        records.append(record);details[stratum].append((percent,*signs,rx));replica_combinations[(stratum,rx,percent>.5)]+=1
    # For each unordered label pair, bias_g > bias_r and bias_r > bias_g
    # cannot both hold; choose the smaller direction for a valid disjoint bound.
    dirs={tuple(sorted((a,b))) for a,b in reverse if (b,a) in reverse}
    report['bias_only_bound']=dict(strict_errors=sum(map(len,reverse.values())),mutual_label_pairs=len(dirs),
        recordings_in_mutual_directions=sum(len(reverse[a,b])+len(reverse[b,a]) for a,b in dirs),
        errors_impossible_to_fix_simultaneously_at_least=sum(min(len(reverse[a,b]),len(reverse[b,a])) for a,b in dirs))
    report['counts']=dict(counts)
    report['mechanisms']={}
    for key,values in details.items():
        ar=np.array([v[:3] for v in values])
        report['mechanisms'][key]=dict(n=len(ar),replicas=dict(Counter(v[3] for v in values)),
             gold_card_beats_majority=int(sum(ar[:,0]>.5)),gold_card_at_or_below_majority=int(sum(ar[:,0]<=.5)),
             mean_gold_card_percentile=float(ar[:,0].mean()),mean_rectangle_win_probability=float(ar[:,1].mean()),
             mean_both_cards_strictly_discriminate=float(ar[:,2].mean()),
             replica_x_gold_card={f'{rx}/{str(ok).lower()}':n for (st,rx,ok),n in replica_combinations.items() if st==key})
    return report,records


def main(template,local):
    c,_=load_config(template,local);out=Path(c['output']);check_paths({'audit':out})
    rpt,records=audit(c);out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent,prefix='.pairs-') as tmp:
        dst=Path(tmp)/'audit';dst.mkdir()
        def write(f):
            for row in records:f.write((json.dumps(row,sort_keys=True)+'\n').encode())
        commit_file(dst/'source-pairs.jsonl',write)
        rpt['source_pairs_sha256']=file_hash(dst/'source-pairs.jsonl')
        commit_json(dst/'summary.json',rpt)
        if out.exists():
            for f in dst.iterdir():checked(out/f.name,file_hash(f))
        else:
            dst.rename(out);sync_directory(out.parent)
    print(json.dumps(rpt,indent=2,allow_nan=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('template');ap.add_argument('local');a=ap.parse_args()
    main(a.template,a.local)
