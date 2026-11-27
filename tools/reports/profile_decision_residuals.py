"""Decompose paired finite actor outcomes, with unchanged TRAIN rosters and frozen references."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.decision_policy_reward import gap
from tools.reports.review_decision_finite import review


def read(path):
    return json.loads(path.read_bytes())


def ranks(p, gold):
    y = p.gather(1, gold[:, None])
    return 1 + (p > y).sum(1) + ((p == y) & (torch.arange(p.shape[1]) < gold[:, None])).sum(1)


def stats(mask, before, after, gold, eps):
    n = int(mask.sum())
    if not n:
        return {'n': 0}
    p, q, g = before[mask], after[mask], gold[mask]
    old, new = gap(p, g), gap(q, g)
    d = new-old
    r, s = ranks(p, g), ranks(q, g)
    y, z = p.gather(1,g[:,None]).flatten(), q.gather(1,g[:,None]).flatten()
    wp, wq = (x.scatter(1,g[:,None],-torch.inf) for x in (p,q))
    j, k = wp.argmax(1), wq.argmax(1)
    jp = q.gather(1,j[:,None]).flatten()
    old_wrong = wp.amax(1)
    rival_d = wq.amax(1)-old_wrong
    # A constant across cards of one audio preserves all its ranks. Split the
    # observed effect along a declared path (first level, then relative logits).
    zp, zq=p.logit(), q.logit()
    if not (torch.isfinite(zp).all() and torch.isfinite(zq).all()):
        raise ValueError('decomposition requires interior scores')
    shift=(zq-zp).mean(1,keepdim=True)
    level=gap((zp+shift).sigmoid(),g)-old
    centered_gap=gap((zq-shift).sigmoid(),g)
    dz=gap(zq,g)-gap(zp,g)
    return dict(n=n, row_logit_shift=float(shift.mean()), common_gap_change=float(level.mean()),
                residual_gap_change=float((d-level).mean()), centered_gap_change=float((centered_gap-old).mean()),
                logit_gap_better=int((dz>eps).sum()), logit_gap_flat=int((dz.abs()<=eps).sum()),
                logit_gap_worse=int((dz < -eps).sum()), logit_gap_change=float(dz.mean()), error_to_strict=int(((old<0)&(new>eps)).sum()),
                top1_gained=int(((r>1)&(s==1)).sum()), top1_lost=int(((r==1)&(s>1)).sum()),
                correct_to_tie=int(((old>0)&(new==0)).sum()),
                after_strict_correct=int((new>eps).sum()), after_tie=int((new==0).sum()),
                rank_forward=int((s<r).sum()), rank_same=int((s==r).sum()), rank_back=int((s>r).sum()),
                net_places=int((r-s).sum()), gap_better=int((d>eps).sum()), gap_worse=int((d < -eps).sum()),
                gap_flat=int((d.abs()<=eps).sum()), gap_delta=float(d.mean()),
                gap_positive_sum=float(d[d>eps].sum()),gap_negative_sum=float(d[d < -eps].sum()),
                gold_down=int((z<y-eps).sum()), wrong_up=int((rival_d>eps).sum()),
                gold_delta=float((z-y).mean()), wrong_delta=float(rival_d.mean()),
                top_rival_changed=int((j!=k).sum()),
                switch_cost=float((wq.amax(1)-jp).mean()),
                gold_beats_old_rival_but_not_all=int(((z>jp+eps)&(new<=eps)).sum()))


def report(runs, mining):
    m=read(mining)
    if file_hash(mining.with_name('mining.jsonl')) != m['report']['files']['mining.jsonl']:
        raise ValueError('TRAIN mining rows differ')
    sources=defaultdict(list); mined={}
    with mining.with_name('mining.jsonl').open() as f:
        for line in f:
            row=json.loads(line); uid=row['id']
            if uid in mined: raise ValueError('duplicate TRAIN recording')
            mined[uid]=row; sources[row['group'],row['gold']].append(row)
    common=None; result={}; actors={}
    for key,root,outputs in runs:
        entry=root/'package/entry'; receipt=read(root/'ops/finite-collected.json')
        check=review(entry,outputs,receipt)
        plan=read(entry/'optimizer-buckets.json'); rows=read(entry/'targets/rows.json')
        manifest=read(entry/'targets/MANIFEST.json'); eps=manifest['decision_reward']['roundoff']
        batches=[plan['updates'][i] for i in plan['finite']]
        ids=[s['id'] for b in batches for s in b['slots'] if not s['padding']]
        score={r['id']:r['prob'] for i in range(plan['world']) for r in read(outputs/f'rank-{i}/decision-finite.json')}
        ref=torch.load(entry/'targets/reference.pt',weights_only=True,map_location='cpu')
        sig=(ids,manifest['files']['reference.pt'],manifest['candidate_ids'],plan['updates'],eps)
        if common is not None and common!=sig:raise ValueError('unpaired candidates, schedule or reference')
        common=sig
        meta=[rows[i] for i in ids]
        if any((r['audio_sha256'],r['group'],r['intent'])!=(mined[r['id']]['audio_sha256'],mined[r['id']]['group'],mined[r['id']]['gold']) for r in meta):
            raise ValueError('mining source mismatch')
        p=ref[[r['index'] for r in meta]].double();q=torch.tensor([score[uid] for uid in ids],dtype=torch.double)
        g=torch.tensor([r['gold'] for r in meta]);old=gap(p,g);new=gap(q,g);rr=ranks(p,g)
        active=torch.tensor([r['decision_active'] for r in meta])
        residual=(old<0)&(new<=eps)
        masks={'all':torch.ones_like(active),'strict_errors':old<0,'fixed':(old<0)&~residual,'residual':residual,'residual_wider_deficit':residual & (new<old-eps),
               'active_errors':(old<0)&active,'other_errors':(old<0)&~active,'residual_active':residual&active,
               'rank2_errors':(old<0)&(rr==2),'rank3_errors':(old<0)&(rr==3),'rank4plus':(old<0)&(rr>=4),
               'initial_tie':old==0,'strict_correct':old>0, 'replay':torch.tensor([r['stratum']=='replay' for r in meta])}
        for reason in ('near_rival','high_negative'):
            masks[reason]=torch.tensor([reason in mined[uid]['reasons'] for uid in ids])
        offset=0
        for i,b in enumerate(batches):
            ix=torch.arange(len(g)); masks[f'batch{i+1}']=(ix>=offset)&(ix<offset+b['real']); offset+=b['real']
            masks[f'batch{i+1}_errors']=masks[f'batch{i+1}']&(old<0)
        strata={name:stats(mask,p,q,g,eps) for name,mask in masks.items()}
        replica=Counter()
        for uid in (a for a,flag in zip(ids,residual.tolist()) if flag):
            r=mined[uid]
            other=[s for s in sources[r['group'],r['gold']] if s['audio_sha256']!=r['audio_sha256']]
            replica['other_strict_correct' if any(s['raw_gold']>s['raw_rival'] for s in other)
                    else 'other_but_none_strict_correct' if other else 'no_other_audio']+=1
        actors[key]=((old<0)&(new>eps)).tolist()
        result[key]=dict(endpoint=check['endpoint'], passed=check['coverage']['passed'], strata=strata,
             residual_stage1_other_recordings=dict(replica),
             finite_source_groups=len({r['group'] for r in meta}),
             finite_error_directions=len({(r['gold'], r['competitor']) for r in meta if r['ref_gap']<0}),
             steps=[{'real':b['real'],**step} for b,step in zip(batches,check['steps'],strict=True)])
    counts = Counter((b['bucket'],b['real']) for b in sig[3])
    bucket=[]
    for i,spec in enumerate(plan['design']['buckets']):
        pairs=[(n,c) for (j,n),c in counts.items() if i==j];n=sum(k*v for k,v in pairs)
        bucket.append(dict(bucket=i,cap=spec['batch_size_per_rank']*plan['world'],rows=n,
                           updates=sum(c for _,c in pairs),min_real=min(k for k,_ in pairs),max_real=max(k for k,_ in pairs)))
    both=Counter(tuple(a) for a in zip(*actors.values(),strict=True))
    return dict(mining_sha=file_hash(mining), runs=result, buckets=bucket,
             strict_fix_overlap={str(k):v for k,v in both.items() if any(k)})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='append',nargs=3,required=True,metavar=('NAME','RUN_ROOT','RAW_SCORES'))
    parser.add_argument('--mining',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report([(k,Path(p),Path(o)) for k,p,o in args.run],args.mining),indent=2,allow_nan=False))
