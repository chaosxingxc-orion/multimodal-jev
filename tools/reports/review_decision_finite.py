"""Recompute the predeclared grouped finite gate using sealed inputs and the collected real actor scores."""
import argparse
import json
from pathlib import Path
import torch
from multimodal_jev.baseline import file_hash
from multimodal_jev.decision_coverage_gate import assess
from multimodal_jev.decision_policy_reward import observed


def review(entry, out, receipt, *, independent=False):
    read=lambda path: json.loads(path.read_bytes())
    cfg=read(entry/'finite.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    t=cfg['training']; root=entry/'targets'; m=read(root/'MANIFEST.json')
    if (file_hash(root/'MANIFEST.json')!=t['target_sha'] or file_hash(entry/'optimizer-buckets.json')!=t['optimizer_sha']
            or receipt['binding']!={**{k:t[k] for k in ('world_size','target_sha','parent_sha','optimizer_sha')},'source':cfg['source']['sha256']}
            or read(out/'result.json')['policy']!=receipt['endpoint'] or receipt['window']!='finite' or receipt['updates']!=2):
        raise ValueError('policy or schedule binding mismatch')
    for name in ('reference.pt','rows.json'):
        if file_hash(root/name)!=m['files'][name]:raise ValueError(name)
    ref=torch.load(root/'reference.pt',weights_only=True,map_location='cpu')
    rows=read(root/'rows.json');plan=read(entry/'optimizer-buckets.json')
    batches=[plan['updates'][i] for i in plan['independent' if independent else 'finite']]
    rec=[];meta=[];world=t['world_size']
    for rank in range(world):
        ids=[s['id'] for b in batches for s in b['slots'][rank::world] if not s['padding']]
        records=read(out/f'rank-{rank}'/('decision-independent.json' if independent else 'decision-finite.json'))
        if [r['id'] for r in records]!=ids:raise ValueError('rank roster mismatch')
        meta.extend(rows[k] for k in ids);rec.extend(records)
    if len({s['id'] for s in rec})!=len(rec) or len(rec)!=sum(b['real'] for b in batches):raise ValueError('population')
    before=ref[[r['index'] for r in meta]].double();after=torch.tensor([r['prob'] for r in rec],dtype=torch.double)
    gold=torch.tensor([r['gold'] for r in meta]);replay=torch.tensor([r['stratum']=='replay' for r in meta])
    active=torch.tensor([r['decision_active'] for r in meta]);eps=m['decision_reward']['roundoff']
    result=assess(before,after,gold,active,replay,eps)
    if result!=receipt['independent_gain' if independent else 'decision_gain'] or receipt['passed']!=(receipt['decision_gain']['passed'] and receipt.get('independent_gain',{'passed':True})['passed']):raise ValueError('independent gate differs from receipt')
    pos=lambda p:p.gather(1,gold[:,None])[:,0]
    wrong=lambda p:p.scatter(1,gold[:,None],-torch.inf).amax(1)
    sources={k:observed(before[s],after[s],gold[s],replay[s],eps) for k,s in
        {'replay':replay,'coverage_added':torch.tensor([r['coverage_added'] for r in meta]),'active':active,'inactive':~active}.items() if s.any()}
    return dict(verified=True,binding=receipt['binding'],endpoint=receipt['endpoint'],coverage=result,strata=sources,
        gold_change=float((pos(after)-pos(before)).mean()),strongest_wrong_change=float((wrong(after)-wrong(before)).mean()),
        steps=[{k:read(out/f'update-{i:04d}.json')['metrics'][k] for k in ('jev/tpo_loss','actor/grad_norm')} for i in (1,2)])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('entry','out','receipt'):ap.add_argument(k,type=Path)
    a=ap.parse_args();print(json.dumps(review(a.entry,a.out,json.loads(a.receipt.read_bytes())),indent=2,allow_nan=False))
