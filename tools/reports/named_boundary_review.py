"""Audit directed coverage and paired sampling on authenticated source TRAIN scores only."""
import argparse
import json
from pathlib import Path
import numpy as np
from multimodal_jev.baseline import file_hash
from multimodal_jev.dynamic_menu_reward import MenuSampler
from multimodal_jev.named_boundary import BoundaryReplay,named_edges


def review(config,root):
    c=json.loads(config.read_bytes())
    for name,sha in c['panel_pins'].items():
        if file_hash(root/name)!=sha:raise ValueError('wrong panel')
    spec=c['boundary_policy'];path=Path(spec['bank_path'])
    if file_hash(path)!=spec['bank_sha256']:raise ValueError('wrong card bank')
    panel=json.loads((root/'panel.json').read_bytes());l=panel['labels'];n=panel['hold_offset']
    bank=json.loads(path.read_bytes()); e=named_edges(bank,l)
    with np.load(root/'panel.npz') as f:y,p,g=(f[k][:n] for k in ('gold','baseline','groups'))
    rr=np.arange(n); cap=c['reward']['negative_cap']; floor=c['reward']['positive_floor']
    named=e[y]; wrong=np.where(np.arange(len(l))!=y[:,None],p,-1); rival=wrong.argmax(1)
    hit=named&(p>cap); violation=wrong.max(1)>cap
    out=dict(population=n,declared_edges=sum(len(x['active_peers']) for x in bank['cards'].values()),
             admitted_edges=int(e.sum()),named_negative_rows=int(named.any(1).sum()),
             any_violation=int(violation.sum()),named_violation=int(hit.any(1).sum()),
             strongest_named_violation=int((violation&named[rr,rival]).sum()),
             named_violating_cells=int(hit.sum()),unlisted_only=int((violation&~hit.any(1)).sum()))
    for mode in ('uniform','targeted'):
        replay=BoundaryReplay(y,p,e,spec['sampling'],c['reward']) if mode=='targeted' else None
        s=MenuSampler(l,y,g,p,c['ema'],replay)
        j=np.concatenate([s.draw(c['seed'],t,c['episodes_per_rank']*c['width']) for t in range(c['steps'])]).reshape(-1,4)
        owner=y[j[:,0]]; peer=y[j[:,2]]
        out[mode]=dict(episodes=len(j),directed_episodes=int(e[peer,owner].sum()),unique_recordings=len(np.unique(j)),
                       named_violations_drawn=int(hit[j].any(-1).sum()),low_truth_drawn=int((p[j,y[j]]<floor).sum()))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('config',type=Path);parser.add_argument('panel',type=Path)
    a=parser.parse_args();print(json.dumps(review(a.config,a.panel),indent=2))
