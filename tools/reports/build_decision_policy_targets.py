"""Compile the TRAIN-only decision target using the accepted stratified reference and schedule."""
import json
import shutil
import sys
from pathlib import Path

import torch
from multimodal_jev.baseline import file_hash
from multimodal_jev.decision_policy_reward import compile_target, gap, observed, verify_observations
from multimodal_jev.local_config import load_config
from multimodal_jev.local_checkpoint import commit_json


def build(c):
    torch.set_num_threads(c['cpu_threads'])
    base, dest = Path(c['input']), Path(c['output'])
    spec_path = base/'MANIFEST.json'
    if c.get('input_manifest_sha256') and file_hash(spec_path) != c['input_manifest_sha256']:
        raise ValueError("source identity mismatch")
    m = json.loads(spec_path.read_bytes())
    if (m['schema']!='jev-tpo-reward-view-v1' or m['schedule']['epochs']!=1
            or not m.get('bidirectional_contrast') or m['probability_gap']['gate']!='strict_target_top1'
            or any(k in m for k in ('frozen_probability','actor_pair_margin','choice'))):
        raise ValueError("expected the single-space A reward source")
    for name, sha in m['files'].items():
        if file_hash(base/name)!=sha:
            raise ValueError(f"input file differs: {name}")
    if dest.exists():
        out = json.loads((dest/'MANIFEST.json').read_bytes())
        if (out.get('decision_reward')!=c['reward'] or out.get('parent_target_manifest')!=file_hash(spec_path)
                or any(file_hash(dest/k)!=v for k,v in out['files'].items())):
            raise ValueError("existing candidate differs")
        return
    rows = sorted(json.loads((base/'rows.json').read_bytes()).values(),key=lambda r:r['index'])
    gold = torch.tensor([r['gold'] for r in rows])
    replay = torch.tensor([r['stratum']=='replay' for r in rows])
    ref = torch.load(base/'reference.pt',map_location='cpu',weights_only=True)
    old = torch.load(base/'targets.pt',map_location='cpu',weights_only=True)
    if old.shape!=(1,len(rows),len(m['candidate_ids'])) or ref.shape!=old.shape[1:] or [r['index'] for r in rows]!=list(range(len(rows))):
        raise ValueError("incompatible frozen roster")
    margin, tol = c['reward']['margin'],c['reward']['roundoff']
    if not (0 < tol < margin):
        raise ValueError("invalid serialization tolerance")
    target, changed = compile_target(old[0],gold,margin)
    # Cohort labels remain the original preregistered A-target definitions.
    cohort_active=changed.any(1)
    local_policy = c['reward']['kind']=='reference_minimal_margin_v1'
    if local_policy:
        from multimodal_jev.decision_policy_reward import reference_margin_target
        target=reference_margin_target(ref,gold,margin,c['reward']['interior_epsilon'])
        base_prob=ref.double()
        new=target.sigmoid().double()
        changed=(new-base_prob).abs()>tol
    else:
        base_prob, new = old[0].sigmoid().double(),target.sigmoid().double()
    old_gap, new_gap = gap(base_prob,gold), gap(new,gold)
    active=changed.any(1)
    if local_policy:
        positive=new.gather(1,gold[:,None])-base_prob.gather(1,gold[:,None])
        neg=(new-base_prob).scatter(1,gold[:,None],0.)
        if (not (new_gap>=margin-tol).all() or positive.min() < -tol or neg.max()>tol
                or not (new_gap>=old_gap-tol).all() or not (new_gap[old_gap<0]>0).all()):
            raise ValueError('target weakens reference ranking')
    elif (not (new_gap>=margin-tol).all() or not (new<=base_prob).all()
            or (new.gather(1,gold[:,None])!=base_prob.gather(1,gold[:,None])).any()
            or not torch.equal(changed, new<base_prob) or not torch.equal(active,old_gap<margin)
            or not active.any() or (new_gap[active]<=old_gap[active]).any()):
        raise ValueError("decision target failed dominance or fixed-positive checks")
    # Independent CPU sanity check of the real actor objective and its finite ranking bound.
    from multimodal_jev.context_tpo_rewards import projection
    kl_at_target = projection(target,target).abs().max().item()
    base_loss = projection(torch.logit(ref),target)
    # FP32 log-sigmoid subtraction can err by a few ulps near equality.
    # Cross-check every row against the FP64 Bernoulli KL; do not clamp the actor loss.
    import torch.nn.functional as F
    x=torch.logit(ref).double(); v=target.double()
    exact=(v.sigmoid()*(F.logsigmoid(v)-F.logsigmoid(x))+(-v).sigmoid()*(F.logsigmoid(-v)-F.logsigmoid(-x))).mean(1)
    if kl_at_target!=0 or not torch.isfinite(base_loss).all() or exact.min() < -1e-14 or (base_loss.double()-exact).abs().max()>tol:
        raise ValueError("actor reward projection mismatch")
    evidence=observed(ref,new,gold,replay,tol)
    verify_observations([evidence],len(rows),tol)
    # Construct the closest misranking for every row. Evaluate the real kernel on it.
    rival=new.scatter(1,gold[:,None],-torch.inf).argmax(1)
    a=new.gather(1,gold[:,None]); b=new.gather(1,rival[:,None]); mid=(a+b)/2
    tied=target.scatter(1,gold[:,None],mid.logit().float()).scatter(1,rival[:,None],mid.logit().float())
    boundary=projection(tied,target)
    floor=(margin-tol)**2/new.shape[1]
    if not (boundary>=floor-tol).all():
        raise ValueError("wrong/tied actor violates KL bound")
    strata=sorted({r['stratum'] for r in rows})
    report=dict(rows=len(rows),cards=new.shape[1],active=int(active.sum()),active_pairs=int(changed.sum()),
                gain_sum=float((new_gap-old_gap).sum()),gain_mean=float((new_gap-old_gap).mean()),
                active_gain_median=float((new_gap-old_gap)[active].median()),minimum_gap=float(new_gap.min()),
                strongest_wrong_lowered=int((new_gap>old_gap).sum()),positive_changed=int(((new.gather(1,gold[:,None])-base_prob.gather(1,gold[:,None])).abs()>tol).sum()),
                base_kl_at_target=kl_at_target,wrong_kl_bound=floor,min_tie_kl=float(boundary.min()),
                initial_to_target=evidence, active_by_stratum={s:sum(bool(on) and r['stratum']==s for r,on in zip(rows,active.tolist())) for s in strata})
    stage=dest.with_name(dest.name+'.building')
    stage.mkdir(parents=True,exist_ok=False)
    try:
        for row, flag in zip(rows,cohort_active.tolist(),strict=True):
            row['decision_active'] = flag
        for name in m['files']:
            if name not in ('rows.json','targets.pt'):
                shutil.copyfile(base/name,stage/name)
        commit_json(stage/'rows.json',{r['id']:r for r in rows})
        from multimodal_jev.local_checkpoint import commit_file
        commit_file(stage/'targets.pt',lambda f:torch.save(target.unsqueeze(0),f))
        commit_json(stage/'decision-audit.json',report)
        if not (m['probability_gap']['margin']==margin and m['probability_gap']['gate']=='strict_target_top1'
                and (gap(target.sigmoid(),gold)>=margin).all()):
            raise ValueError('target incompatible with the actor margin')
        m['view_sha256']=file_hash(stage/'rows.json')
        m.update(parent_target_manifest=file_hash(spec_path),decision_reward=c['reward'])
        m['files'].update({name:file_hash(stage/name) for name in ('rows.json','targets.pt','decision-audit.json')})
        commit_json(stage/'MANIFEST.json',m)
        stage.rename(dest)
    finally:
        if stage.exists(): shutil.rmtree(stage)


if __name__=='__main__':
    build(load_config(*sys.argv[1:])[0])
