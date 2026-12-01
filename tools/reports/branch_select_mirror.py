"""Replay candidate macro objectives against sealed TRAIN scores, then publish the admitted branch."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.select_mirror import counts, objective, validate


def build(c):
    base = Path(c['source'])
    target = Path(c['destination'])
    parent = json.loads((base/'MANIFEST.json').read_bytes())
    receipt = json.loads(Path(c['receipt']).read_bytes())
    schedule = json.loads(Path(c['buckets']).read_bytes())
    identity = file_hash(base/'MANIFEST.json')
    if not receipt['passed'] or identity != receipt['binding']['target_sha'] or (
            file_hash(c['buckets']) != receipt['binding']['optimizer_sha'] or schedule['target_sha'] != identity):
        raise ValueError('original TRAIN view or buckets differ from audited endpoint')
    spec = c['objective']
    validate(spec)
    if target.exists():
        raise FileExistsError(target)
    for k,v in parent['files'].items():
        if file_hash(base/k) != v:
            raise ValueError('changed TRAIN view asset: '+k)
    torch.set_num_threads(c['threads'])
    rows = json.loads((base/'rows.json').read_bytes())
    pairs = json.loads((base/'select-pairs.json').read_bytes())['anchors']
    reference = torch.load(base/'reference.pt',map_location='cpu',weights_only=True)
    metrics=[]
    for variant in c['probe_variants']:
        policy = dict(spec,**variant)
        validate(policy)
        values=[]; max_edge=0.; worst_split=0.; totals=[]
        for batch in schedule['updates']:
            names=[v['id'] for v in batch['slots'] if not v['padding']]
            records=[pairs.get(u,[]) for u in names]
            den=counts(q for qs in records for q in qs)
            items=[dict(select_pairs=qs,business_counts=den,real_request=True,global_real=len(names),
                        gold=rows[u]['gold']) for u,qs in zip(names,records,strict=True)]
            anchors=reference[[rows[u]['index'] for u in names]].float()
            refs=[[v for q in qs for v in q['reference']] for qs in records]
            width=max(map(len,refs))
            logits=torch.cat([anchors,anchors.new_tensor([v+[.5]*(width-len(v)) for v in refs])],1).clamp(1e-7,1-1e-7).logit()
            logits.requires_grad_()
            n=anchors.shape[1]
            value,_=objective(logits,items,n,policy)
            loss=value.mean()
            gradient,=torch.autograd.grad(loss,logits)
            if not torch.isfinite(gradient).all() or not loss.item()>0:
                raise ValueError('invalid TRAIN mirror gradient')
            # Recompute the same update with real microbatch boundaries and different padding widths.
            pieces=[]
            for i in range(0,len(items),batch['microbatch']):
                end=min(i+batch['microbatch'],len(items))
                local_width=max(map(len,refs[i:end]))
                z=logits[i:end,:n+local_width]
                pieces.append(objective(z,items[i:end],n,policy)[0].sum())
            split=sum(pieces)/len(items)
            g2,=torch.autograd.grad(split,logits)
            torch.testing.assert_close(gradient,g2,rtol=1e-5,atol=2e-8)
            worst_split=max(worst_split,float((loss-split).detach().abs()))
            values.append(loss.item())
            totals.append(len(names))
            for k,d in den.items():
                max_edge=max(max_edge,(1-policy['member_share'])*policy['pair_shares'][k]/max(d,policy['minimum_edges']))
        metrics.append(dict(objective=policy,updates=len(values),exposures=sum(totals),max_single_edge_mass=max_edge,
                            max_partition_error=worst_split,min_loss=min(values),max_loss=max(values)))
    admitted=[m for m in metrics if m['objective']==spec and m['max_single_edge_mass']<=c['max_single_edge_mass']]
    if len(admitted)!=1:
        raise ValueError('locked engineering candidate failed')
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/'view'
        stage.mkdir()
        for name in parent['files']:
            shutil.copyfile(base/name,stage/name)
        manifest=dict(parent,business_select=spec,reused_target_sha=identity)
        del manifest['probability_gap']
        commit_json(stage/'MANIFEST.json',manifest)
        os.rename(stage,target)
    commit_json(target.parent/'macro-probes.json',dict(passed=True,reference=identity,results=metrics))


if __name__=='__main__':
    build(load_config(*sys.argv[1:])[0])
