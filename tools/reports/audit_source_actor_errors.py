"""Compare archived Stage1/A native source calibration predictions; no fitting, no model calls."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np


def read(path, pin=None):
    raw=path.read_bytes()
    if pin and hashlib.sha256(raw).hexdigest()!=pin: raise ValueError(str(path))
    return json.loads(raw)


def run(root, targets, pin):
    cfg=read(root/'entry/calibration-fit.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    cal=cfg['calibration']; truth=read(root/'entry/calibration-roster.json',cal['roster']['sha256'])
    par=read(root/'entry/parent.json',cfg['parent_sha'])
    release=Path(par['release']); rm=read(release/'MANIFEST.json',par['release_sha256'])
    labels=[r['id'] for r in read(release/'tasks.json',rm['files']['tasks.json'])['intent']['schema']['candidates']]
    m=read(targets/'MANIFEST.json',pin); train=read(targets/'rows.json',m['files']['rows.json'])
    keys=[r['id'] for r in truth]; y=np.array([labels.index(r['intent']) for r in truth]); i=np.arange(len(keys))
    if (len(keys)!=cal['recordings'] or len(keys)!=len(set(keys)) or set(keys)&set(train)
        or {r['source_group'] for r in truth}&{r['group'] for r in train.values()}
        or {r['audio_sha256'] for r in truth}&{r['audio_sha256'] for r in train.values()}): raise ValueError('source leakage')
    v={}; pins={}
    for arm in ['stage1','tpo']:
        pred={}
        for shard in cfg['shards']:
            f=root/Path(shard).name/(arm+'.json'); sha=hashlib.sha256(f.read_bytes()).hexdigest();pins[str(f.relative_to(root))]=sha
            o=read(f,sha)
            if o['policy_id']!=cal['policy_ids'][arm]:raise ValueError('endpoint mismatch')
            for r in o['records']:
                if r['id'] in pred:raise ValueError('duplicate')
                pred[r['id']]=r['prob']
        if set(pred)!=set(keys):raise ValueError('roster incomplete')
        p=np.array([pred[k] for k in keys]);q=p.copy()
        if p.shape!=(len(keys),len(labels)) or not np.all((p>=0)&(p<=1)): raise ValueError('score geometry')
        q[i,y]=-np.inf
        rank=1+(p>p[i,y,None]).sum(1)+((p==p[i,y,None])&(np.arange(len(labels))<y[:,None])).sum(1)
        v[arm]=(p.argmax(1)==y,p[i,y],q.max(1),rank)
    s,a=v['stage1'],v['tpo']; lost=s[0]&~a[0]; wrong=~a[0]
    return dict(n=len(keys),labels=len(labels),groups=len(set(r['source_group'] for r in truth)),
        policies=cal['policy_ids'],roster_sha=cal['roster']['sha256'],shards=pins, stage1_wrong=int((~s[0]).sum()),
        a_wrong=int(wrong.sum()),both_wrong=int((~s[0]&wrong).sum()),fixed=int((~s[0]&a[0]).sum()),
        lost=int(lost.sum()),lost_gold_down=int((lost&(a[1]<s[1])).sum()),
        lost_wrong_up=int((lost&(a[2]>s[2])).sum()),
        a_wrong_rank2=int((wrong&(a[3]==2)).sum()),a_wrong_rank3=int((wrong&(a[3]==3)).sum()),
        a_wrong_rank4plus=int((wrong&(a[3]>=4)).sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('targets',type=Path);p.add_argument('source_pin')
    a=p.parse_args();print(json.dumps(run(a.root,a.targets,a.source_pin),indent=2))
