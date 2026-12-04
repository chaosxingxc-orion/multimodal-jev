"""Paired frozen-score study. Only source TRAIN labels enter the threshold fit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from multimodal_jev import evaluation_blocks as blocks
from multimodal_jev.context_execution import content_key, map_io
from multimodal_jev.evaluation_holdout import selected
from multimodal_jev.harness_decision import decide, fit_interval, fit_utility


def read(p):
    return json.loads(Path(p).read_bytes())


def pinned(p, digest):
    data = Path(p).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f'changed input {p}')
    return json.loads(data)


def cuts(p, y, anchor, cost):
    r = np.arange(len(y))
    n = p.copy()
    n[r, y] = -1
    top = np.partition(p, -2, axis=1)[:, -2:]
    return dict(count=fit_interval(p[r,y], n.max(1), anchor),
                utility=fit_utility(top[:,1], top[:,0], p.argmax(1)==y, anchor, cost))


def counts(a, y):
    return [int((a==y).sum()), int(((a!=y)&(a>=0)).sum()), int((a<0).sum())]


def source(cfg, base):
    root = Path(cfg['source_panel'])
    ref = read(cfg['source_reference'])
    job = pinned(root/'job.json', ref['job_sha256'])
    ids = [r['id'] for r in job['rows']]
    groups = [r['source_group'] for r in job['rows']]
    labels = job['labels']
    y = np.array([labels.index(r['intent']) for r in job['rows']])
    def assemble(payloads):
        d = {}
        for rows in payloads:
            for key, v in rows:
                if key in d:
                    raise ValueError('duplicate prediction')
                d[key] = v
        if len(d)!=len(ids) or set(d)!=set(ids):
            raise ValueError('incomplete TRAIN roster')
        return np.array([d[i] for i in ids])
    def shard(i):
        j=read(root/f'scores-{i}.json')
        assert j['job']==ref['job_sha256'] and j['labels']==labels and j['policy']==ref['policy']
        return zip(j['ids'],j['prob'],strict=True)
    s2=assemble(map(shard,range(job['lanes'])))
    assert (s2.argmax(1)==y).sum()==ref['correct']
    prior=base/'train-score'
    audit=read(prior/'audit.json')
    assert audit['passed'] and audit['policy_id']==cfg['stage1']
    wanted=set(ids)
    def block(f):
        j=read(f)
        if j['sha256']!=content_key(j['payload']):
            raise ValueError('source score block hash mismatch')
        return [(r['id'],r['prob']) for r in j['payload']['records'] if r['id'] in wanted]
    payloads,_=map_io(block,sorted(prior.glob('lane-*/collected/score/worker-*/block-*.json')),workers=cfg['io_workers'])
    s1=assemble(payloads)[:,[audit['labels'].index(k) for k in labels]]
    return y,groups,{'stage1':s1,'paired':s2},ref


def archived(base, package, arm, datasets, policy):
    root=base/package
    entry=root/'union/entry'
    spec=read(entry/'score.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    queue=entry/'outputs/sample-blocks'
    man=blocks.checked_plan(queue,spec['queue']['namespace'])
    assert man['plan']['policies'][arm]==policy
    metrics=read(root/'metrics.json')['datasets']
    result={}
    for ds in datasets:
        port=spec['endpoints'][ds]['cache']
        seal=Path(port['seal']['root'])
        files=pinned(seal/'MANIFEST.json',port['seal']['sha256'])['files']
        def get(rel):
            return pinned(seal/rel,files[rel])
        targets=get(f'scoring/{ds}/targets.json')
        roster=port.get('test_roster')
        if roster:
            targets=selected(targets,dict(roster,path=entry/Path(roster['path']).name),key=lambda x:x['id'])
        panel=f'inference/{ds}/panel.json'
        if panel in files:
            labels=get(panel)['candidate_ids']
        else:
            orders={tuple(q['id'] for q in p['questions']) for p in get(f'inference/{ds}/panels.json').values()}
            assert len(orders)==1
            labels=list(orders.pop())
        pred={}
        for b in man['plan']['blocks']:
            if (b['arm'],b['dataset'])!=(arm,ds):
                continue
            for r in blocks.read_block(queue,man,b)['prob']['records']:
                if r['id'] in pred: raise ValueError('duplicate id')
                pred[r['id']]=r['prob']
        ids=[x['id'] for x in targets]
        assert len(ids)==len(pred) and set(ids)==pred.keys()
        p=np.array([pred[i] for i in ids])
        y=np.array([labels.index(x['gold']) for x in targets])
        assert abs((p.argmax(1)==y).mean()-metrics[ds]['arms'][arm]['top1_accuracy'])<1e-9
        result[ds]=(ids,y,p,man['plan']['inputs'][ds],labels)
    return result


def run(base,cfg):
    cal=read(cfg['evaluation_design'])['harness_calibration']
    cost,anchor=cal['wrong_execution_cost'],cal['tie_anchor']
    y,g,p,ref=source(cfg,base)
    fold=np.array([int(sha256(f"{cfg['seed']}:{v}".encode()).hexdigest(),16)%cfg['folds'] for v in g])
    lock={}; held={}
    for name,prob in p.items():
        lock[name]=cuts(prob,y,anchor,cost)
        total={r:np.zeros(3,dtype=int) for r in lock[name]}
        for i in range(cfg['folds']):
            m=fold==i
            for r,t in cuts(prob[~m],y[~m],anchor,cost).items():
                total[r]+=counts(decide(prob[m],t),y[m])
        held[name]={r:v.tolist() for r,v in total.items()}
    out=dict(policy_ids=dict(stage1=cfg['stage1'],paired=ref['policy']),calibration_population=len(y),
             source_job=ref['job_sha256'],cost=cost,source_oof_CWD=held,frozen_cuts=lock,datasets={})
    old=archived(base,cfg['stage1_package'],'stage1',cfg['datasets'],cfg['stage1'])
    original=read(base/cfg['stage1_package']/'metrics.json')['datasets']
    orig_id=original[cfg['datasets'][0]]['arms']['tpo']['policy_id']
    matched=archived(base,cfg['stage1_package'],'tpo',cfg['datasets'],orig_id)
    paired=archived(base,cfg['paired_package'],'tpo',cfg['datasets'],ref['policy'])
    out['policy_ids']['original_stage2']=orig_id
    for ds in old:
        ids,y,s1,key,labels=old[ds]
        hit=s1.argmax(1)==y
        rec={}
        for name,(uids,gold,s2,k,labs) in [('same_cards_stage2',matched[ds]),('paired_stage2',paired[ds])]:
            assert ids==uids and np.array_equal(y,gold) and labels==labs
            h2=s2.argmax(1)==y
            rec[name]=dict(correct=[int(hit.sum()),int(h2.sum())],n=len(y),fixed=int((~hit&h2).sum()),
                           regressed=int((hit&~h2).sum()),input_differences=sorted(k1 for k1 in set(key)|set(k) if key.get(k1)!=k.get(k1)))
        metrics={}
        for model,s in [('stage1',s1),('paired',paired[ds][2])]:
            metrics[model]={}
            for r,t in lock[model].items():
                metrics[model][r]=counts(decide(s,t),y)
        # Same accepted quota: retain safer accepted decisions from each model; no label enters ordering.
        def state(s,t):
            a=decide(s,t)
            top=np.partition(s,-2,axis=1)[:,-2:]
            m=np.flatnonzero(a>=0)
            order=np.lexsort((np.asarray(ids)[m],-np.minimum(top[m,1]-t,t-top[m,0])))
            return a,m[order]
        acts=[state(s,lock[m]['utility']) for m,s in [('stage1',s1),('paired',paired[ds][2])]]
        n=min(len(order) for _,order in acts)
        rec['equal_quota']=dict(n=n,wrong=[int((a[o[:n]]!=y[o[:n]]).sum()) for a,o in acts])
        states=[np.where(a<0,2,np.where(a==y,0,1)) for a,_ in acts]
        rec['stage1_to_paired_CWD']=np.bincount(states[0]*3+states[1],minlength=9).reshape(3,3).tolist()
        rec['CWD']=metrics
        rec['paired_at_stage1_utility_cut']=counts(decide(paired[ds][2],lock['stage1']['utility']),y)
        out['datasets'][ds]=rec
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('base','config','output'):
        parser.add_argument('--'+key,type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(run(args.base,read(args.config)),indent=2,allow_nan=False)+'\n')
