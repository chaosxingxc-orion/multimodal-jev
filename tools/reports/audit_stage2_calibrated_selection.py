"""CPU counterfactual replay. Run with the frozen sampler checkout on PYTHONPATH."""
import argparse
from collections import Counter, defaultdict
from tempfile import TemporaryDirectory
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from multimodal_jev.card_stratified_sampling import sample
from multimodal_jev.local_config import load_config
from tools.reports.build_card_tpo_targets import checked_file, eligible, select_rows


def read(p):
    return json.loads(p.read_bytes())


def strata(rows):
    return Counter(r['stratum'] for r in rows.values())


def compare(old, new):
    common = old.keys() & new.keys()
    return dict(retained=len(common), removed=len(old)-len(common), added=len(new)-len(common),
                relabeled=sum(old[k]['stratum'] != new[k]['stratum'] for k in common),
                transitions=dict(sorted(Counter((old[k]['stratum'] if k in old else 'outside')+' -> '+
                    (new[k]['stratum'] if k in new else 'outside') for k in old.keys() | new.keys()).items())))


def build_candidate(ids, rows, p, q, labels, old, settings, out, result):
    t=settings['probability']
    gold=np.array([r['gold'] for r in rows])
    ix=np.arange(len(rows))
    pos=q[ix,gold]
    negatives=q.copy()
    negatives[ix,gold]=-1
    rival=negatives.argmax(1)
    neg=negatives[ix,rival]
    masks={'rank_error':pos<neg,'top_tie':pos==neg,'high_negative':neg>t,
           'low_positive':pos<=t,'near_rival':(pos>neg)&(pos-neg<settings['boundary_gap'])}
    order=settings['priority']
    if set(order)!=set(masks) or len(order)!=len(masks):
        raise ValueError('Unregistered mining reason')
    kinds=np.select([masks[k] for k in order],order,default='replay')
    chosen=set(np.flatnonzero(kinds!='replay').tolist())
    groups={rows[i]['group'] for i in chosen}
    budget=settings['recording_budget']
    if not len(chosen)<=budget<=len(rows):
        raise ValueError('Impossible recording budget')
    def seeded(x):
        return hashlib.sha256((str(settings['replay_seed'])+':'+str(x)).encode()).digest()
    buckets=defaultdict(list)
    for i in sorted(np.flatnonzero(kinds=='replay').tolist(), key=lambda i:seeded(ids[i])):
        buckets[(gold[i],rows[i]['synthetic'])].append(i)
    # Round-robin class and source type, preferring previously unseen source groups.
    deferred=[]
    for layer in itertools.zip_longest(*(buckets[k] for k in sorted(buckets))):
        for i in layer:
            if i is None or len(chosen)==budget:
                continue
            if rows[i]['group'] in groups: deferred.append(i)
            else:
                chosen.add(i)
                groups.add(rows[i]['group'])
    chosen.update(deferred[:budget-len(chosen)])
    if len(chosen)!=budget: raise ValueError('Replay shortfall')
    selected_ids={ids[i] for i in chosen}
    sel=sorted(chosen)
    report=dict(policy=settings, selected=len(sel), strata=Counter(str(kinds[i]) for i in sel),
        multitag_population={k:int(v.sum()) for k,v in masks.items()}, all_strata=Counter(kinds.tolist()),
        groups=len({rows[i]['group'] for i in sel}), gold_labels=len({int(gold[i]) for i in sel}),
        synthetic=sum(rows[i]['synthetic'] for i in sel), retained=len(selected_ids & old.keys()),
        new=len(selected_ids-old.keys()),removed=len(old.keys()-selected_ids),
        directions=len({(int(gold[i]),int(rival[i])) for i in sel if kinds[i]=='rank_error'}),
        transitions=dict(Counter((old[ids[i]]['stratum'] if ids[i] in old else 'outside')+' -> '+
            (str(kinds[i]) if i in chosen else 'outside') for i in ix if i in chosen or ids[i] in old)),
        error_gold_rank=dict(sorted(Counter(int(1+(p[i]>p[i,gold[i]]).sum()) for i in sel if kinds[i]=='rank_error').items())))
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/'data';stage.mkdir()
        with (stage/'mining.jsonl').open('w') as all_rows,(stage/'training.jsonl').open('w') as train:
            for i,r in enumerate(rows):
                rec=dict(id=ids[i],audio=r['audio'],audio_sha256=r['audio_sha256'],group=r['group'],
                    synthetic=r['synthetic'],gold=labels[gold[i]],rival=labels[rival[i]],
                    best_gold_rank=int(1+(p[i]>p[i,gold[i]]).sum()), tied_with_gold=int((p[i]==p[i,gold[i]]).sum()-1),
                    raw_gold=float(p[i,gold[i]]),raw_rival=float(p[i,rival[i]]),
                    calibrated_gold=float(pos[i]),calibrated_rival=float(neg[i]),gap=float(pos[i]-neg[i]),
                    reasons=[k for k in order if masks[k][i]], stratum=str(kinds[i]),selected=i in chosen)
                line=json.dumps(rec,allow_nan=False)+'\n'
                all_rows.write(line)
                if i in chosen: train.write(line)
        report['files']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in stage.iterdir()}
        manifest=dict(report=report,checkpoint=result['checkpoint'],audit_sha256=result['score_audit_sha256'],
            eligible=len(ids),slope=result['slope'],bias=result['bias'],labels=labels,
            pool_sha256=result['pool_sha256'],view_sha256=result['view_sha256'])
        (stage/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        if out.exists():
            for f in stage.iterdir(): checked_file(out/f.name,hashlib.sha256(f.read_bytes()).hexdigest())
        else: stage.rename(out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('pool_recipe','view_recipe','bindings','calibration'):
        parser.add_argument(key,type=Path)
    parser.add_argument('candidate_policy',type=Path)
    parser.add_argument('candidate_output',type=Path)
    a=parser.parse_args()
    c=load_config(a.pool_recipe,a.bindings)[0]
    v=load_config(a.view_recipe,a.bindings)[0]
    policy=v['sampling']
    cal=read(a.calibration)
    root, dst=Path(v['pool']), Path(v['output'])
    checked_file(root/'MANIFEST.json',v['pool_sha256'])
    checked_file(dst/'MANIFEST.json',cal['view_sha256'])
    m,pub=read(root/'MANIFEST.json'),read(dst/'MANIFEST.json')
    assert m['card_input']['checkpoint_sha256']==cal['checkpoint'] and policy==pub['sampling']
    checked_file(root/'reference.pt',m['files']['reference.pt'])
    for path,manifest in [(root,m),(dst,pub)]:
        checked_file(path/'rows.json',manifest['files']['rows.json'])
    audit_path=Path(v['score_audit'])
    checked_file(audit_path,cal['audit_sha256'])
    roster=audit_path.parent/'entry/full.json'
    checked_file(roster,read(audit_path)['full_sha256'])
    full=read(roster)
    clean,_,excluded=eligible(c,full)
    oldpool,old=read(root/'rows.json'),read(dst/'rows.json')
    rows=sorted(oldpool.values(),key=lambda r:r['index'])
    assert set(clean)==set(oldpool) and [r['index'] for r in rows]==list(range(len(rows)))
    # Start from the original score roster; use the archived pool only as a parity check.
    audit=read(audit_path)
    lookup={r['id']:i for i,r in enumerate(full['rows'])}
    complete=np.full((len(lookup),len(full['labels'])),np.nan,dtype=np.float64)
    for device,worker in enumerate(audit['workers']):
        w=audit_path.parent/'collected/score'/f'worker-{device}'
        checked_file(w/'result.json',worker['result_sha256'])
        for block in read(w/'result.json')['blocks']:
            bpath=w/block['name']
            checked_file(bpath,block['sha256'])
            for rec in read(bpath)['payload']['records']:
                i=lookup[rec['id']]
                if np.isfinite(complete[i,0]): raise ValueError('duplicate score row')
                complete[i]=rec['prob']
    assert len(lookup)==len(full['rows'])==audit['recordings'] and np.all((complete>0)&(complete<1))
    rows=[dict(clean[uid],gold=full['labels'].index(clean[uid]['intent'])) for uid in sorted(clean)]
    p=complete[[lookup[r['id']] for r in rows]]
    persisted=torch.load(root/'reference.pt',map_location='cpu',weights_only=True).numpy()
    assert np.array_equal(p,persisted) and [r['id'] for r in rows]==list(sorted(oldpool,key=lambda k:oldpool[k]['index']))
    gold=np.array([r['gold'] for r in rows])
    assert p.shape==(len(clean),len(full['labels'])) and np.all((p>0)&(p<1))
    ids=[r['id'] for r in rows]
    def run(prob,raw):
        by_id=dict(zip(ids,prob.tolist(),strict=True))
        pool,counts=select_rows(clean,by_id,full['labels'],c['selection'],c['loss']['margin'],
                               c['schedule']['seed'],c['reward']['probability_epsilon'])
        high=(prob>policy['high_probability']).sum(1)-(prob[np.arange(len(gold)),gold]>policy['high_probability'])
        rival=prob.copy()
        rival[np.arange(len(gold)),gold]=-1
        rmax=rival.max(1)
        gprob=prob[np.arange(len(gold)),gold]
        gap=gprob-rmax
        base=np.where(gap<0,'error',np.where(gap==0,'tie',np.where(gap<c['loss']['margin'],'boundary','clear')))
        ordered=list(pool.values())
        hn=dict(zip(ids,high.tolist(),strict=True))
        detail=dict(eligible_strata=Counter(base.tolist()), first_pool=strata(pool),pool_size=len(pool),
                    first_replay=counts, high_negative_recordings=int((high>=1).sum()),
                    many_high_negatives=int((high>=policy['many_rivals']).sum()),
                    low_true_by_gap=Counter(base[(gap>0)&(gprob<=policy["high_probability"])].tolist()),
                    low_true_outside_pool=sum(1 for i,uid in enumerate(ids) if uid not in pool and gap[i]>0 and gprob[i]<=policy["high_probability"]),
                    top_strict_true_at_most_threshold=int(((gap>0)&(gprob<=policy['high_probability'])).sum()),
                    selected_pool_vs_published=compare(old,pool),groups=len({r['group'] for r in ordered}),
                    gold_labels=len({r['gold'] for r in ordered}),
                    confusion_directions=len({(r['gold'],r['competitor']) for r in ordered if r['stratum']=='error'}))
        try:
            ix=sample(ordered,[hn[r['id']] for r in ordered],policy)
        except ValueError as exc:
            if raw: raise
            detail['strict_replay_failure']=str(exc)
        else:
            chosen=[ordered[i]['id'] for i in ix]
            if raw:
                assert chosen==[r['id'] for r in sorted(old.values(),key=lambda r:r['index'])]
                assert pool==oldpool
            detail['final_ids_vs_published']=compare(old,{k:pool[k] for k in chosen})
        return detail,base
    raw,b1=run(p,True)
    d=p.astype(np.float64)
    q=1/(1+np.exp(-(cal['affine_slope']*(np.log(d)-np.log1p(-d))+cal['affine_bias'])))
    post,b2=run(q,False)
    assert not ((b1=='error')!=(b2=='error')).any() and not ((b1=='tie')!=(b2=='tie')).any()
    result=dict(score_audit_sha256=cal['audit_sha256'],full_scored=len(full["rows"]), excluded=excluded, eligible=len(clean), raw=raw,calibrated=post,sampling=policy,
        strata_transitions=Counter(x+' -> '+y for x,y in zip(b1.tolist(),b2.tolist(),strict=True)),
        checkpoint=cal['checkpoint'],pool_sha256=v['pool_sha256'],view_sha256=cal['view_sha256'],
        slope=cal['affine_slope'],bias=cal['affine_bias'])
    result['candidate']=build_candidate(ids,rows,p,q,full['labels'],old,read(a.candidate_policy),a.candidate_output,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
