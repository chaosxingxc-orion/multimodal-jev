"""Read-only mechanism census on fixed training targets, finite roster and pre-mining population."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import torch
from multimodal_jev.context_tpo_rewards import projection
from multimodal_jev.context_tpo_probability_gap import probability_gap
from multimodal_jev.decision_policy_reward import gap


def checked(path, pin):
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError(f'content mismatch: {path}')
    return path


def audit(package, base, evidence, mined, mining_proof):
    mpath = checked(package/'targets/MANIFEST.json', evidence['target_manifest_sha256'])
    new = json.loads(mpath.read_bytes())
    previous = json.loads(checked(base/'MANIFEST.json',new['parent_target_manifest']).read_bytes())
    def data(root, meta, name):
        path=checked(root/name,meta['files'][name])
        return torch.load(path,weights_only=True,map_location='cpu') if name.endswith('.pt') else json.loads(path.read_bytes())
    if not all(previous['files'][k]==new['files'][k] for k in ['rows.json','reference.pt','cards.json']):
        raise ValueError('different panels')
    rows=sorted(data(base,previous,'rows.json').values(),key=lambda r:r['index'])
    ref=data(base,previous,'reference.pt')
    u=data(base,previous,'targets.pt')[0]
    v=data(package/'targets',new,'targets.pt')[0]
    g=torch.tensor([r['gold'] for r in rows])
    strata=[r['stratum'] for r in rows]
    p=ref.double(); b=u.float().sigmoid().double(); t=v.float().sigmoid().double()
    refgap, bgap, tgap=(gap(x,g) for x in (p,b,t))
    active=(u!=v).any(1)
    margin=new['decision_reward']['margin']
    if not torch.equal(active,bgap<margin) or not (tgap>=margin-new['decision_reward']['roundoff']).all():
        raise ValueError('activation mismatch')
    ix=torch.arange(len(g))
    rk=1+(p>p[ix,g,None]).sum(1)+((p==p[ix,g,None])&(torch.arange(p.size(1))<g[:,None])).sum(1)
    z=ref.double().logit().float().requires_grad_(True)
    loss=projection(z,v); old_kl=projection(z,u)
    hinge,counts,_=probability_gap(z,u,g,torch.tensor([r['competitor'] for r in rows]),
                                    torch.ones_like(g,dtype=torch.bool),previous['probability_gap'])
    dn,=torch.autograd.grad(loss.sum(),z); da,=torch.autograd.grad((old_kl+hinge).sum(),z)
    rival=p.scatter(1,g[:,None],-torch.inf).argmax(1)
    # Direction of the first-order free-logit improvement against frozen strongest rival (not model-parameter gradients).
    new_dir=dn[ix,rival]-dn[ix,g]; old_dir=da[ix,rival]-da[ix,g]
    loss,hinge=loss.detach(),hinge.detach()
    # CPU successor only: retain A's hinge, and round lowered rivals down until
    # the actual actor FP32 subtraction satisfies the deployed margin.
    actor_gap = lambda q: gap(q.float().sigmoid(),g)
    safe=v.clone()
    for _ in range(64):
        below=actor_gap(safe)<previous['probability_gap']['margin']
        if not below.any(): break
        prob=safe.sigmoid(); goldp=prob[ix,g,None]
        adjust=below[:,None] & (goldp-prob<margin)
        adjust.scatter_(1,g[:,None],False)
        safe=torch.where(adjust, torch.nextafter(safe,torch.full_like(safe,-torch.inf)),safe)
    if (actor_gap(safe)<margin).any():raise ValueError('FP32 feasibility failed')
    z2=z.detach().clone().requires_grad_(True)
    h,_,_=probability_gap(z2,safe,g,rival,torch.ones_like(g,dtype=torch.bool),previous['probability_gap'])
    ds,=torch.autograd.grad((projection(z2,safe)+h).sum(),z2)
    h_at,_,_=probability_gap(safe,safe,g,rival,torch.ones_like(g,dtype=torch.bool),previous['probability_gap'])
    if torch.any(h_at!=0) or (ds[ix,g]-da[ix,g]).abs().max()>1e-8: raise ValueError(('gold or target guard differs', h_at.max().item(), (ds[ix,g]-da[ix,g]).abs().max().item()))
    per_pair=(ds-da) - (ds[ix,g]-da[ix,g])[:,None]
    if per_pair.min() < -1e-8:raise ValueError(('weaker free-logit direction',per_pair.min().item()))
    cdir=ds[ix,rival]-ds[ix,g]
    successor=dict(target_self_loss_max=float((projection(safe,safe)+h_at).max()),
        prior_to_rounding_infeasible=int((actor_gap(v)<margin).sum()),
        adjusted_after_rounding=int((safe!=v).any(1).sum()),active=int((u!=safe).any(1).sum()),
        all_gaps_nonweaker=int((per_pair.min(1).values>=-1e-8).sum()),
        initial_direction_stronger_vs_A=int((cdir>old_dir+1e-8).sum()),
        initial_direction_same_vs_A=int(((cdir-old_dir).abs()<=1e-8).sum()),
        reference_wrong_direction_nonweaker=int(((refgap<0)&(cdir>=old_dir-1e-8)).sum()))
    def profile(mask):
        n=int(mask.sum())
        if not n:return {'n':0}
        return dict(n=n,active=int((active&mask).sum()),ref_wrong_strict=int(((refgap<0)&mask).sum()),ref_tie=int(((refgap==0)&mask).sum()),ref_right_strict=int(((refgap>0)&mask).sum()),
            initial_kl_nonzero=int(((loss>0)&mask).sum()),initial_kl_mean=float(loss[mask].mean()),initial_kl_sum=float(loss.double()[mask].sum()),
            initial_a_hinge_on=int(((hinge>0)&mask).sum()), new_dir_weaker_than_a=int(((new_dir<old_dir-1e-9)&mask).sum()),
            new_dir_positive=int(((new_dir>0)&mask).sum()), initial_direction_a_mean=float(old_dir[mask].mean()), initial_direction_new_mean=float(new_dir[mask].mean()),
            ref_gap_median=float(refgap[mask].median()), target_gap_median=float(tgap[mask].median()),
            utility_target_above_ref=int(((tgap>refgap)&mask).sum()),utility_target_below_ref=int(((tgap<refgap)&mask).sum()),target_gold_down_vs_ref=int(((t[ix,g]<p[ix,g])&mask).sum()))
    finite_spec=json.loads((package/'finite.json').read_bytes())['macros']['NATIVE_SEAL_CONTAINER_CONFIG']['training']
    op=json.loads(checked(package/'optimizer-buckets.json',finite_spec['optimizer_sha']).read_bytes())
    if op['target_sha']!=evidence['target_manifest_sha256']: raise ValueError('different finite targets')
    finite={s['id'] for i in op['finite'] for s in op['updates'][i]['slots'] if not s['padding']}
    f=torch.tensor([r['id'] in finite for r in rows]); masks={'all':torch.ones_like(active),'active':active,'unchanged':~active,
        'untouched_errors':~active&(refgap<0),'untouched_ties':~active&(refgap==0),'untouched_correct':~active&(refgap>0)}
    for name,k in [('rank2',rk==2),('rank3',rk==3),('rank4plus',rk>=4)]:
        masks['strict_error_'+name]=(refgap<0)&k
    frozen={r['id']:i for i,r in enumerate(rows)}
    paths=checked(mined,mining_proof['candidate']['files']['mining.jsonl'])
    reasons=collections.defaultdict(collections.Counter)
    outside=collections.Counter()
    directions={k:set() for k in ['all_errors','touched','unchanged','finite_errors']}
    ids=set()
    for line in paths.open():
        row=json.loads(line); uid=row['id']
        if uid in ids: raise ValueError('duplicate mining population')
        ids.add(uid); i=frozen.get(uid)
        if i is None:
            miss=sorted(set(row['reasons'])&{'rank_error','top_tie','high_negative','near_rival'})
            if miss: outside['+'.join(miss)]+=1
        for s in set(row['reasons'])|{'layer:'+row['stratum']}:
            reasons[s]['eligible']+=1
            if i is not None:
                reasons[s]['selected']+=1
                if active[i]: reasons[s]['active']+=1
                if f[i]: reasons[s]['finite']+=1
        if i is not None:
            if row['gold']!=previous['candidate_ids'][g[i]] or row['audio_sha256']!=rows[i]['audio_sha256'] or abs(float(p[i,g[i]])-row['raw_gold'])>1e-7:raise ValueError('mining gold/recording differs')
            if refgap[i]<0:
                pair=(int(g[i]),int(rival[i]));directions['all_errors'].add(pair);directions['touched' if active[i] else 'unchanged'].add(pair)
                if f[i]:directions['finite_errors'].add(pair)
    if not set(frozen)<=ids or len(ids)!=mining_proof['eligible']:raise ValueError('incomplete mining census')
    from multimodal_jev.decision_policy_reward import observed, verify_observations
    pf, gf, rf, af = p[f],g[f],refgap[f],active[f]
    counter = pf.clone()
    candidates = torch.where((rk[f]==2)&(~af)&(rf<0))[0]
    choose = int(candidates[rf[candidates].argmax()])
    rival_f=int(pf[choose].scatter(0,gf[choose,None],-torch.inf).argmax())
    counter[choose,rival_f],counter[choose,gf[choose]]=pf[choose,gf[choose]],pf[choose,rival_f]
    q, mask = counter[choose],torch.arange(counter.shape[1])!=gf[choose]
    # Handle ties among old rivals: make this a strict correction with sufficient numerical headroom.
    q[gf[choose]]=(q[mask].max()+1)/2
    witness=verify_observations([observed(pf,counter,gf,torch.tensor([r['stratum']=='replay' for r in rows])[f],new['decision_reward']['roundoff'])],int(f.sum()),new['decision_reward']['roundoff'])
    witness.update(changed_active_rows=int((af & (counter!=pf).any(1)).sum()),changed_deep_rows=int(((rk[f]>=4)&(counter!=pf).any(1)).sum()))
    from multimodal_jev.decision_coverage_gate import assess
    checks={name:assess(pf,x,gf,af,torch.tensor([r['stratum']=='replay' for r in rows])[f],new['decision_reward']['roundoff']) for name,x in [('unchanged_actor',pf),('one_fix_witness',counter),('ideal_target_only',safe.sigmoid().double()[f])]}
    if checks['unchanged_actor']['passed'] or checks['one_fix_witness']['passed'] or not checks['ideal_target_only']['passed']:
        raise ValueError('coverage guard failed adversarial controls')
    return dict(proposed_gate_unit_controls=checks,old_gate_counterexample=witness,cpu_only_successor=successor,target_sha=evidence['target_manifest_sha256'],panels={k:profile(s) for k,s in masks.items()},
        finite={k:profile(s&f) for k,s in masks.items()},strata={s:{'active':profile((torch.tensor([v==s for v in strata]))&active),'unchanged':profile(torch.tensor([v==s for v in strata])&~active)} for s in sorted(set(strata))},
        mining_reasons=reasons,outside_decision_flags=outside,confusion_directions={k:len(v) for k,v in directions.items()},direction_only_unchanged=len(directions['all_errors']-directions['touched']))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('package','base','proof','mined','mining_proof'): p.add_argument(name,type=Path)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();torch.set_num_threads(a.threads)
    print(json.dumps(audit(a.package,a.base,json.loads(a.proof.read_bytes()),a.mined,json.loads(a.mining_proof.read_bytes())),indent=2,allow_nan=False))
