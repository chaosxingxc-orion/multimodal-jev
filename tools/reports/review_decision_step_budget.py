"""Reconstruct each real batch's loss across both updates and freeze a small attribution panel."""
import argparse
import json
from pathlib import Path

import torch

from multimodal_jev.context_tpo_probability_gap import probability_gap, verify_gap_update
from multimodal_jev.context_tpo_rewards import projection
from multimodal_jev.local_config import load_config
from tools.reports.decision_source_evidence import checked, read, tag
from tools.reports.review_decision_finite import review


def measure(prob, target, gold, rival, spec):
    if not ((prob>0)&(prob<1)).all() or not torch.isfinite(target).all():
        raise ValueError('invalid reference or actor output')
    z=prob.double().logit().float()
    kl=projection(z,target)
    hinge,_,_=probability_gap(z,target,gold,rival,torch.ones_like(gold,dtype=torch.bool),spec)
    return dict(kl=float(kl.mean()), hinge=float(hinge.mean()), total=float((kl+hinge).mean()))


def run(c, design):
    root=Path(c['independent_root']); out=Path(c['finite_scores']); entry=root/'package/entry'; data=entry/'targets'
    plan=read(checked(entry/'optimizer-buckets.json',c['independent_sha256']))
    receipt=read(checked(root/'ops-admission/finite-collected.json',c['receipt_sha256']))
    m=read(checked(data/'MANIFEST.json',plan['target_sha'])); pool=read(checked(Path(c['pool'])/'MANIFEST.json',c['pool_sha256']))
    if (m['decision_reward']['kind']!='reference_minimal_margin_v1' or m.get('frozen_probability')
            or m.get('actor_pair_margin') or m['pool_manifest_sha256']!=c['pool_sha256']
            or pool['source_policy']!=m['source_policy'] or m['candidate_ids']!=pool['candidate_ids']):
        raise ValueError('unexpected objective or population')
    rows=read(checked(data/'rows.json',m['files']['rows.json']))
    probs=torch.load(checked(data/'reference.pt',m['files']['reference.pt']),weights_only=True)
    t=torch.load(checked(data/'targets.pt',m['files']['targets.pt']),weights_only=True)
    report={};records=[];input_rows={};seen=set()
    if design['readout_order']!=['gold','old_rival','end_rival','next_old_rival']:
        raise ValueError('unsupported card selection rule')
    for side in design['panel_sets']:
        independent=side=='independent'
        if side not in ('finite','independent'):raise ValueError('unknown roster')
        review(entry,out,receipt,independent=independent)
        name='decision-independent.json' if independent else 'decision-finite.json'
        actual={v['id']:v['prob'] for i in range(plan['world']) for v in read(out/f'rank-{i}'/name)}
        groups={k:[] for k in design['cohorts']}
        batches=[plan['updates'][i] for i in plan[side]]
        for n,b in enumerate(batches,1):
            ids=[s['id'] for s in b['slots'] if not s['padding']]
            if len(ids)!=b['real'] or any(s['weight']!=int(not s['padding']) for s in b['slots']):
                raise ValueError('invalid batch weights')
            ix=[rows[u]['index'] for u in ids];ref=probs[ix];end=torch.tensor([actual[u] for u in ids])
            g=torch.tensor([rows[u]['gold'] for u in ids]);j=torch.tensor([rows[u]['competitor'] for u in ids]);tt=t[b['epoch'],ix]
            if not independent:
                f=f'update-{n:04d}.json'
                log=read(checked(out/f,design['update_files'][f]));verify_gap_update(log,n,[v['real'] for v in batches])
                if log['optimizer_sha']!=c['independent_sha256'] or log['bucket']['bucket']!=b['bucket']:
                    raise ValueError('wrong update')
                metrics=log['metrics']
                pre=dict(kl=metrics['jev/reward_projection_kl'],hinge=metrics['jev/probability_gap'],total=metrics['jev/tpo_loss'])
                start=measure(ref,tt,g,j,m['probability_gap']);finish=measure(end,tt,g,j,m['probability_gap'])
                report[f'batch_{n}']=dict(recordings=len(ix),initial=start,pre_update=pre,after_both=finish,
                    update_input_over_initial=pre['total']/start['total'],grad_norm=metrics['actor/grad_norm'])
                if n==1 and max(abs(pre[k]-start[k]) for k in start)>m['decision_reward']['roundoff']:
                    raise ValueError('live batch normalization and offline objective disagree')
            for i,(u,y) in enumerate(zip(ids,g.tolist(),strict=True)):
                ranked=torch.argsort(ref[i],descending=True,stable=True).tolist()
                wrong=[k for k in ranked if k!=y]
                after_rival=int(end[i].scatter(0,g[i:i+1],-torch.inf).argmax())
                kind=rows[u]['stratum'] if ref[i,y]>ref[i,wrong[0]] else (
                    'rank2' if ranked.index(y)==1 else 'rank3plus') if ref[i,y]<ref[i,wrong[0]] else 'tie'
                if kind in groups:
                    cols=list(dict.fromkeys([y,wrong[0],after_rival,*wrong]))[:3]
                    groups[kind].append((u,cols,ref[i,cols].tolist(),end[i,cols].tolist()))
        for kind,items in groups.items():
            selected=sorted(items,key=lambda v:tag(design['seed']+v[0]))[:design['per_cell']]
            if len(selected)!=design['per_cell']:raise ValueError('missing attribution cohort')
            for u,cols,base,last in selected:
                if u in seen:raise ValueError('duplicate attribution recording')
                seen.add(u);records.append(dict(id=u,cards=cols,phase=side,stratum=kind,ref=base,end=last))
                input_rows[u]={k:rows[u][k] for k in ('group','audio_sha256')}
    r=dict(source=receipt['binding']['source'],target_sha=plan['target_sha'],updates=design['update_files'],
           config_sha=c['independent_sha256'],receipt=c['receipt_sha256'],batches=report,no_new_model_calls=True)
    panel=dict(rows=input_rows,examples=records,source_policy=m['source_policy'],source_manifest=m['source_policy_sha256'],
               end_policy=receipt['endpoint'],end_manifest=receipt['manifest_sha256'],parent_sha=receipt['binding']['parent_sha'],
               schedule_sha=c['independent_sha256'],target_sha=plan['target_sha'],cpu_threads=design['cpu_threads'])
    return r,panel


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    for name in ('source','local','design'):a.add_argument(name,type=Path)
    a.add_argument('--panel',type=Path)
    v=a.parse_args();c,_=load_config(v.source,v.local);torch.set_num_threads(c['cpu_threads'])
    r,p=run(c,read(v.design))
    if v.panel is not None:
        from multimodal_jev.local_checkpoint import commit_json
        commit_json(v.panel,p)
    print(json.dumps(r,indent=2,allow_nan=False))
