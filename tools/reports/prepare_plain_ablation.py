"""Project a registered one-epoch template run onto its bare cards and exact length schedule."""
from pathlib import Path
import argparse
import numpy as np
from multimodal_jev.cartesian_harness import episode_plan
from multimodal_jev.joint_templates import TemplatePlan
from multimodal_jev.local_checkpoint import commit_json
from tools.reports.build_stage2_contract_select import pinned,load


def project(root, projection, out, epochs=(0,)):
    proof=load(root/'train.json')
    if not proof['passed']: raise ValueError('expected audited formal run')
    r=pinned(root/'prepare.json',proof['prepare'])
    get=lambda k:pinned(root/k,r['pins'][k])
    d,asset,support,labels,layout=map(get,['contract-select.json','template-assets.json','support.json','menu-order.json','layout.json'])
    ids=sorted(support)
    gold=np.asarray([labels.index(support[i]['positive']) for i in ids])
    index=pinned(projection,layout['projected_sha256'])['entries']
    frames=np.asarray([index[i][4] for i in ids])
    cfg=d['recording_topk']
    plan=TemplatePlan(asset,labels,ids,gold,cfg)
    bare={label:asset['tiles'][label]['base'] for label in labels}
    if d['trainer']['epochs']!=1: raise ValueError('one epoch required')
    schedules={}
    for epoch in epochs:
        lengths=plan.limits(frames,episode_plan(gold,frames,len(labels),cfg,epoch).max_frames+
                            max(sum(map(len,t)) for t in bare.values()),epoch)
        counts=np.bincount(np.searchsorted(d['bucket_training']['max_tokens'][:-1],lengths),minlength=len(r['bucket_counts']))
        if epoch==0 and counts.tolist()!=r['bucket_counts']: raise ValueError('schedule differs from parent')
        schedules[str(epoch)]=lengths.tolist()
    layout = dict(lengths=schedules['0']) if list(epochs)==[0] else dict(epoch_lengths=schedules)
    commit_json(out,dict(base=bare,**layout,support=r['pins']['support.json'],source_design=r['pins']['contract-select.json']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('root','projection','out'):p.add_argument(name,type=Path)
    p.add_argument('--epochs',nargs='+',type=int,default=[0])
    project(**vars(p.parse_args()))
