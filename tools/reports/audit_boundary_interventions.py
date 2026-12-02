"""Verify all four endpoints used the same complete, source-only intervention roster."""
import argparse
import json
from pathlib import Path
import numpy as np
from multimodal_jev.baseline import file_hash
from multimodal_jev.boundary_interventions import Interventions,pair_summary
from multimodal_jev.named_boundary import named_edges


def audit(root):
    def read(p):return json.loads(p.read_bytes())
    c=read(root/'config.json');panel=read(root/'panel.json');policy=c['boundary_policy'];cfg=policy['suppression']
    if any(file_hash(root/k)!=pin for k,pin in c['panel_pins'].items()):raise ValueError('changed panel')
    with np.load(root/'panel.npz') as f:y,ref=f['gold'],f['baseline']
    ix=np.sort(np.random.default_rng(c['validation_seed']).choice(np.arange(panel['hold_offset'],len(y)),c['validation_queries'],replace=False))
    pool={l:ix[y[ix]==l] for l in np.unique(y[ix])}
    labels=panel['labels'];bank=policy['bank']
    plan=Interventions(labels,bank['cards'],named_edges(bank,labels),None,None,None,
                       cfg['cap'] if policy.get('interventions')=='edited-positive-select-v2' else None)
    keys=[list(v) for i in ix for v in plan.cases(i,y,ref[i],pool,True)]
    results={}
    for arm in c['arms']:
        f=read(root/arm/'fit.json')
        if f['config']!=file_hash(root/'config.json') or f['weights']!=file_hash(root/arm/'weights.pt'):raise ValueError('different endpoint')
        val=f['validation'];rows=val['pairs']
        if val['indices']!=ix.tolist() or [r[:5] for r in rows]!=keys:raise ValueError('incomplete paired validation')
        values=np.array([v[5:] for v in rows])
        if values.shape!=(len(keys),2) or not np.isfinite(values).all() or not ((0<=values)&(values<=1)).all():raise ValueError('invalid probabilities')
        summaries=pair_summary(rows,cfg['cap'],cfg['positive_tolerance'])
        if summaries!=val['pair_summary']:raise ValueError('invalid summary')
        results[arm]=summaries
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(audit(p.parse_args().root),indent=2))
