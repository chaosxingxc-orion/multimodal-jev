"""Independently bind both source-disjoint finite panels and profile the same actor on each."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.decision_policy_reward import gap
from tools.reports.profile_decision_residuals import ranks, stats
from tools.reports.review_decision_finite import review


def read(path):
    return json.loads(path.read_bytes())


def audit(entry, out, receipt_path, excluded_plan, mining):
    receipt=read(receipt_path)
    plan=read(entry/'optimizer-buckets.json');root=entry/'targets';m=read(root/'MANIFEST.json')
    if file_hash(excluded_plan)!=plan['excluded_plan']:
        raise ValueError('exclusion plan hash differs')
    old=read(excluded_plan)
    if old['target_sha']!=plan['target_sha']:
        raise ValueError('different source reference')
    if file_hash(mining.with_name('mining.jsonl'))!=read(mining)['report']['files']['mining.jsonl']:
        raise ValueError('mining rows differ')
    with mining.with_name('mining.jsonl').open() as stream:
        mined={r['id']:r for line in stream if (r:=json.loads(line))}
    sources=defaultdict(list)
    for v in mined.values():
        sources[v['group'],v['gold']].append(v)
    rows=read(root/'rows.json')
    def roster(plan, key):
        return [s['id'] for i in plan[key] for s in plan['updates'][i]['slots'] if not s['padding']]
    rosters=[roster(old,'finite'),roster(plan,'finite'),roster(plan,'independent')]
    for col in ('group','audio_sha256'):
        groups=[{rows[u][col] for u in panel} for panel in rosters]
        if any(a&b for i,a in enumerate(groups) for b in groups[i+1:]):
            raise ValueError('shared '+col+' across decision panels')
    ref=torch.load(root/'reference.pt',weights_only=True,map_location='cpu').double()
    target=torch.load(root/'targets.pt',weights_only=True,map_location='cpu')[0].sigmoid().double()
    result={}
    eps=m['decision_reward']['roundoff']
    for independent, ids in zip([False,True],rosters[1:],strict=True):
        checked=review(entry,out,receipt,independent=independent)
        fname='decision-independent.json' if independent else 'decision-finite.json'
        scores={s['id']:s['prob'] for r in range(plan['world']) for s in read(out/f'rank-{r}'/fname)}
        before=ref[[rows[u]['index'] for u in ids]]
        ideal=target[[rows[u]['index'] for u in ids]]
        after=torch.tensor([scores[u] for u in ids],dtype=torch.double)
        g=torch.tensor([rows[u]['gold'] for u in ids])
        cur=gap(before,g);end=gap(after,g);rank=ranks(before,g);err=cur<0
        masks={'all':torch.ones_like(err),'errors':err,'residual':err&(end<=eps),'before_tie':cur==0,'before_correct':cur>0,
               'rank2':err&(rank==2),'rank3':err&(rank==3),'rank4plus':err&(rank>=4),
               'replay':torch.tensor([rows[u]['stratum']=='replay' for u in ids]),
               'active_error':err&torch.tensor([rows[u]['decision_active'] for u in ids]),
               'near_rival':torch.tensor(['near_rival' in mined[u]['reasons'] for u in ids]),
               'high_negative':torch.tensor(['high_negative' in mined[u]['reasons'] for u in ids])}
        column=lambda p:p.gather(1,g[:,None]).flatten()
        wrong=lambda p:p.scatter(1,g[:,None],-torch.inf).amax(1)
        wrong_col=lambda p:p[~torch.nn.functional.one_hot(g,p.shape[1]).bool()].reshape(len(ids),-1)
        replicas=Counter()
        for u in (u for u, keep in zip(ids,masks['residual'].tolist()) if keep):
            r=mined[u]
            if (r['group'],r['gold'],r['audio_sha256'])!=(rows[u]['group'],rows[u]['intent'],rows[u]['audio_sha256']):
                raise ValueError('source record mismatch')
            other=[v for v in sources[r['group'],r['gold']] if v['audio_sha256']!=r['audio_sha256']]
            label=('other_strict_correct' if any(v['raw_gold']>v['raw_rival'] for v in other)
                   else 'other_but_none_strict_correct' if other else 'no_other_audio')
            replicas[label]+=1
        result['holdout' if independent else 'updated']=dict(checked=checked,
            residual_stage1_replicates=dict(replicas),
            strata={k:stats(mask,before,after,g,eps) for k,mask in masks.items()},
            brier={k:dict(positive=float((1-column(v)).square().mean()),negative=float(wrong_col(v).square().mean()))
                   for k,v in [('stage1',before),('actor',after)]},
            target_vs_reference=dict(gold_delta=float((column(ideal)-column(before)).mean()),
                wrong_delta=float((wrong(ideal)-wrong(before)).mean())),
            hashes={str(r):file_hash(out/f'rank-{r}'/fname) for r in range(plan['world'])},
            origins=len({rows[u]['group'] for u in ids}),
            directions=len({(rows[u]['gold'],rows[u]['competitor']) for u,flag in zip(ids,err.tolist()) if flag}))
    return dict(verified=True,passed=receipt['passed'],excluded_plan=plan['excluded_plan'],
             excluded_roster_size=len(rosters[0]),overlap_groups=0,overlap_audio_hashes=0,
             target_sha=plan['target_sha'],mining_sha=file_hash(mining),panels=result)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('entry','out','receipt','excluded_plan','mining'):ap.add_argument(k,type=Path)
    a=ap.parse_args();torch.set_num_threads(1)
    print(json.dumps(audit(a.entry,a.out,a.receipt,a.excluded_plan,a.mining),indent=2,allow_nan=False))
