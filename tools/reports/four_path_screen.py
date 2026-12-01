"""One-fold, four-path exploration; no automatic large-scale dispatch."""
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.equal_coverage import evaluate
from multimodal_jev.local_checkpoint import commit_file,commit_json
from tools.reports.business_routing_panel import checked


def prepare(c):
    base=Path(c['sealed_panel']); pins=c['panel_pins']
    meta=json.loads(checked(dict(path=base/'panel.json',sha256=pins['panel.json'])).read_bytes())
    with np.load(checked(dict(path=base/'panel.npz',sha256=pins['panel.npz'])),allow_pickle=False) as f:
        n=meta['hold_offset']; total=len(f['ids']); old_real=c['sealed_real']
        orders=[]
        # Select without reading scores; choose whole source groups consecutively
        # so that pre-existing verified speaker pairs are retained.
        import hashlib
        for lo,hi,num in ((n,n+old_real,c['real_confirm']),(n+old_real,total,c['blind_confirm'])):
            def rank(i):
                return hashlib.sha256(f"{c['seed']}:{frozen_groups[i]}".encode()).digest(),frozen_ids[i]
            frozen_groups=f['groups'];frozen_ids=f['ids']
            ix=sorted(range(lo,hi),key=rank)[:num]
            if len(ix)!=num:raise ValueError('too few screen records')
            orders.extend(ix)
        r,=c['rounds']; hard,equity,replay=[f[f'{k}_{r}'] for k in ('hard','equity','replay')]
        train=np.unique(np.r_[hard.flatten(),replay]); keep=np.r_[train,orders].astype(int)
        lut=np.full(total,-1);lut[keep]=np.arange(len(keep))
        arr={k:f[k][keep] for k in ('ids','gold','groups','baseline')}
        arr.update({f'hard_{r}':lut[hard],f'equity_{r}':equity,f'replay_{r}':lut[replay]})
        for s in (0,1):
            e=f[f'confirm_{s}']; i,j,col=e.T;i=lut[i+n]-len(train);j=lut[j+n]-len(train); good=(i>=0)&(j>=0)
            arr[f'confirm_{s}']=np.column_stack([i[good],j[good],col[good]])
            if not good.any():raise ValueError('missing same-word pair')
    a=np.load(checked(c['reserved_calibration']),allow_pickle=False)
    with a:
        conf=a['baseline'][a['calibrate']].max(1); k=len(conf)*c['statistics']['percent']//100
        cutoff=float(np.sort(conf)[-k])
    root=Path(c['output']);root.mkdir(exist_ok=True,parents=True)
    meta.update(rows=[meta['rows'][i] for i in keep],hold_offset=len(train),route_cutoff=cutoff)
    if set(arr['groups'][:len(train)])&set(arr['groups'][len(train):]):raise ValueError('training and confirm overlap')
    commit_json(root/'panel.json',meta)
    commit_file(root/'panel.npz',lambda f:np.savez(f,**arr))
    return dict(confirm=len(orders),train_manifest=file_hash(checked(c['training_view'])),
                files={k:file_hash(root/k) for k in pins},route_cutoff=cutoff,train=len(train))


def compare(c,full):
    root=Path(c['output']); candidate_rows=[]
    meta=json.loads((root/'panel.json').read_bytes())
    with np.load(root/'panel.npz',allow_pickle=False) as f:
        h=meta['hold_offset']; ids,g,y=[f[k][h:] for k in ('ids','groups','gold')]
    r,=c['rounds']
    with np.load(root/'predictions.npz',allow_pickle=False) as data:
        for left,right in c['probe_pairs']:
            row=dict(control=left,candidate=right)
            for tag,ix in [('pooled',slice(None)),('real',slice(0,c['real_confirm'])),('synthetic',slice(c['real_confirm'],None))]:
                report=full if tag=='pooled' else full['strata']['real' if tag=='real' else 'unseen_synthetic']
                m=report['results'][right][0];checks={}
                for name in dict.fromkeys((left,'baseline')):
                    l=data['baseline'] if name=='baseline' else data[f'{name}_{r}']
                    a,b=l[ix],data[f'{right}_{r}'][ix]
                    v=evaluate(ids[ix],g[ix],np.stack([a.max(1),b.max(1)]),np.stack([a.argmax(1)!=y[ix],b.argmax(1)!=y[ix]]),**c['statistics'])
                    ctrl=report['results'][name][0]
                    checks[name]=dict(fewer_accepted_errors=ctrl['errors']-m['errors'],net_more_correct=m['correct']-ctrl['correct'],
                        true_brier_delta=m['gold_brier']-ctrl['gold_brier'],true_accept_delta=m['true_accept']-ctrl['true_accept'],
                        errors=v['errors'],swaps=v['exchanges_each_way'],paired_delta=v['differences'])
                row[tag]=dict(checks=checks,metrics=m)
            minimum=c['minimum_fewer_errors']
            row['try_three_folds']=all(v['fewer_accepted_errors']>=minimum and v['net_more_correct']>=0 for v in row['pooled']['checks'].values())
            candidate_rows.append(row)
    return candidate_rows
