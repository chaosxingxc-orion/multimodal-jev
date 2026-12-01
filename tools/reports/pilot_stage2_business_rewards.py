"""Train a shared residual readout with business rewards on grouped source TRAIN recordings."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tools.reports.audit_choice_select_credit import read
from tools.reports.audit_stage2_business_rewards import paired_risk
from tools.reports.audit_card_scoring_benchmark import validate_block
from tools.reports.card_scoring_multihost import block_tasks


def key(*v):
    return hashlib.sha256(json.dumps(v, ensure_ascii=False).encode()).hexdigest()


def load(path, sha=None):
    return json.loads(read(path,sha))


def partitions(pkg, cfg, meta_path, release):
    targets=pkg/'targets'
    rec=load(pkg/'actor/ops/tpo-collected.json')
    assert rec['passed']
    m=load(targets/'MANIFEST.json',rec['binding']['target_sha'])
    rows=load(targets/'rows.json',m['files']['rows.json'])
    rows={u:r for u,r in rows.items() if not r['synthetic']}
    bank=load(targets/'cards.json',m['files']['cards.json'])
    pm=load(pkg/'pool/MANIFEST.json',m['fixed_card_select']['pool_sha256'])
    pool=load(pkg/'pool/pool.json',pm['files']['pool.json'])
    labels=m['candidate_ids']
    assert bank['labels']==pm['labels']==labels
    recording=pool['recordings']
    cohort=sorted(set(rows)|set(recording))
    source=load(release/'MANIFEST.json',pm['sources']['release'])
    real={r['id']:r for line in read(release/'learning.jsonl',source['files']['learning.jsonl']).splitlines() if (r:=json.loads(line))}
    by_file=defaultdict(set)
    for line in read(meta_path,pm['sources']['annotation']).splitlines():
        annotation=json.loads(line)
        for sample in annotation['recordings']:
            by_file['slurp:'+sample['file']].add(' '.join(annotation['sentence'].casefold().split()))
    parents={}
    def root(k):
        parents.setdefault(k,k)
        while parents[k]!=k:
            parents[k]=parents[parents[k]]
            k=parents[k]
        return k
    for u in cohort:
        r=real[u]
        assert r['role']=='learning' and r['official_split']=='train' and not r['known_pending_source']
        assert r['audio_sha256']==(rows.get(u) or recording[u])['audio_sha256']
        assert by_file[u]
        names=[('group',r['source_group']),('audio',r['audio_sha256'])]+[('text',v) for v in by_file[u]]
        rr=sorted({root(k) for k in names})
        for child in rr[1:]:parents[child]=rr[0]
    group={u:str(root(('group',real[u]['source_group']))) for u in cohort}
    seed=cfg['seed']
    fold={u:int(key(seed,group[u]),16)%cfg['folds'] for u in cohort}
    all_edges=defaultdict(set)
    for u,links in pool['candidates'].items():
        for link in links:
            v,cell,peer=link['id'],link['cell'],link['peer']
            g=recording[u]['label']; assert g==real[u]['intent']
            if cell.startswith('boundary'):
                assert peer==recording[v]['label'] and g!=peer
                for c in (g,peer):all_edges[cell].add((*sorted((u,v)),labels.index(c)))
            else:
                assert g==recording[v]['label']
                all_edges[cell+'/1'].add((*sorted((u,v)),labels.index(g)))
                if peer is not None and cell.startswith('exact:'):
                    all_edges[cell+'/0'].add((*sorted((u,v)),labels.index(peer)))
    def sample(vals,count):
        return sorted(vals,key=lambda v:key(seed,'sample',v))[:count]
    panels={}
    for phase in ('train','holdout'):
        folds=set(cfg[phase+'_folds'])
        inside=lambda u:fold[u] in folds
        size=cfg['max_choice_'+phase]
        hard=round(size*cfg['hard_fraction'])
        choice=sample((u for u,r in rows.items() if inside(u) and r['stratum']!='replay'),hard)
        choice+=sample((u for u,r in rows.items() if inside(u) and r['stratum']=='replay'),size-hard)
        member=sample((u for u in recording if inside(u)),cfg['max_member_'+phase])
        pairs={k:sample((t for t in edges if inside(t[0]) and inside(t[1])),cfg['max_pairs_'+phase+'_per_cell']) for k,edges in all_edges.items()}
        ids=sorted(set(choice+member)|{u for es in pairs.values() for l,r,_ in es for u in (l,r)})
        panels[phase]=dict(ids=ids,choice=choice,member=member,pairs=pairs)
    left,right=[panels[k]['ids'] for k in ('train','holdout')]
    for identity in [group, {u:real[u]['audio_sha256'] for u in cohort}]:
        assert set(map(identity.get,left)).isdisjoint(map(identity.get,right))
    return panels,group,labels,real,bank


def assemble(pkg, speech, cfg, panels, labels, bank, real):
    ids=sorted({u for r in panels.values() for u in r['ids']})
    need=set(ids); idx={u:i for i,u in enumerate(ids)}
    score=pkg/'train-score'; audit=load(score/'audit.json')
    assert audit['passed'] and audit['container_exited']
    spec=load(score/'entry/score.json',audit['score_sha256'])['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    full=load(score/'entry/full.json',audit['full_sha256'])
    assert labels==full['labels']==audit['labels'] and audit['policy_id']==spec['formal']['policy_id']
    for r in full['rows']:
        if r['id'] in need: assert r['audio_sha256']==real[r['id']]['audio_sha256']
    p={}
    def selected(task):
        pin,path=task[:2]
        read(path,pin)
        prob=validate_block(task[1:])
        return [(u,v) for u,v in zip(task[3],prob,strict=True) if u in need]
    tasks=[t for t in block_tasks(score,spec,full,audit) if need.intersection(t[3])]
    with ThreadPoolExecutor(max_workers=cfg['audit_io_workers']) as pool:
        for pairs in pool.map(selected,tasks):
            for u,v in pairs:
                assert u not in p
                p[u]=v
    assert set(p)==need
    proof=load(speech/'audit.json')
    acoustic=load(pkg/'actor/package/entry/optimizer-buckets.json')['cache']['sha256']
    assert proof['acoustic_sha256']==acoustic
    assert proof['recordings']==len(full['rows'])
    vectors={}
    for b in proof['blocks']:
        path=speech/'collected'/b['name']
        r=load(path/'receipt.json',b['receipt_sha256'])
        assert r['policy_id']==proof['policy_id'] and r['vectors_sha256']==b['vectors_sha256'] and r['acoustic_sha256']==acoustic
        read(path/'vectors.npy',b['vectors_sha256'])
        mat=np.load(path/'vectors.npy',mmap_mode='r')
        vectors.update({u:mat[i].copy() for i,u in enumerate(r['ids']) if u in need})
    assert set(vectors)==need
    rng=np.random.default_rng(cfg['seed'])
    train=[idx[u] for u in panels['train']['ids']]
    X=np.array([vectors[u] for u in ids])
    X=X-X[train].mean(0)
    # Random projection and standardisation retain a fixed, modest readout capacity.
    X=X@rng.normal(0,1/np.sqrt(X.shape[1]),(X.shape[1],cfg['speech_width'])).astype('f')
    X=X/np.maximum(X[train].std(0),1e-5)
    X/=np.sqrt(X.shape[1])
    tokens=np.zeros((len(labels),cfg['card_hash_bins']),dtype=np.float32)
    for j,card in enumerate(bank['arms']['rules']):
        row=bank['catalog'][card];assert row['id']==labels[j]
        for token in row['prefix']:
            tokens[j,int(key(cfg['seed'],'token',token),16)%tokens.shape[1]]+=1
    tokens-=tokens.mean(0)
    U,S,_=np.linalg.svd(tokens,full_matrices=False)
    H=(U*S)[:,:cfg['card_width']];H/=np.maximum(np.linalg.norm(H,axis=1,keepdims=True),1e-8)
    probs=np.array([p[u] for u in ids],dtype='f')
    assert np.all((probs>0)&(probs<1))
    def indices(panel):
        return dict(choice=torch.tensor([idx[u] for u in panel['choice']]),member=torch.tensor([idx[u] for u in panel['member']]),
          pairs={k:torch.tensor([(idx[u],idx[v],c) for u,v,c in es],dtype=torch.long).reshape(-1,3) for k,es in panel['pairs'].items()})
    return ([torch.tensor(a,dtype=torch.float32) for a in [probs,X,H]],torch.tensor([labels.index(real[u]['intent']) for u in ids]),
            {k:indices(v) for k,v in panels.items()},ids,dict(source_policy=audit['policy_id'],speech_policy=proof['policy_id'],
            acoustic_sha256=acoustic,training_score_sha256=audit['score_sha256']))


class Actor(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        self.bilinear=nn.Parameter(torch.zeros(d,c))
        self.bias=nn.Parameter(torch.zeros(c))
        self.slope=nn.Parameter(torch.zeros(c))
        self.shared=nn.Parameter(torch.zeros(2))

    def forward(self,z,x,h):
        return z+(x@self.bilinear)@h.T+(h@self.bias+self.shared[0])+(h@self.slope+self.shared[1])*z


def risk(p, truth, tol):
    s=torch.where(truth,p,1-p)
    diff=(s[:,0]-s[:,1]).abs()
    return (1-s.mean(1)+(diff-tol).relu()/2).square()


def weights_and_objective(p, gold, panel, tolerances, reward, arm):
    n,k=p.shape
    ix=panel['choice']; members=panel['member']; rho=torch.zeros_like(p)
    loss=p.sum()*0
    if arm in ('joint','choice'):
        loss=loss-reward['choice_weight']*(p[ix,gold[ix]].log()-p[ix].sum(1).log()).mean()
        rho[ix]+=reward['choice_weight']/len(ix)
    if arm in ('joint','select'):
        w=reward['select_weight']*reward['select_member_share']
        y=torch.arange(k)[None,:]==gold[members,None]
        loss=loss+w*(p[members]-y.float()).square().mean()
        rho[members]+=w/(k*len(members))
        for name,edges in panel['pairs'].items():
            i,j,c=edges.T
            if not len(c): continue
            pp=torch.stack([p[i,c],p[j,c]],1)
            yy=torch.stack([gold[i]==c,gold[j]==c],1)
            w=reward['select_weight']*reward['select_pair_share']*reward['pair_mass'][name]
            loss=loss+w*risk(pp,yy,tolerances[name]).mean()
            wv=torch.full_like(c,w/len(c),dtype=p.dtype)
            rho.index_put_((i,c),wv,accumulate=True);rho.index_put_((j,c),wv,accumulate=True)
    return loss,rho


def train(data,gold,panel,reward,cfg,arm,tol):
    prob,x,h=data;z=prob.logit()
    model=Actor(x.shape[1],h.shape[1])
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    trace=[]
    for step in range(cfg['iterations']):
        logits=model(z,x,h)
        current=logits.detach().sigmoid().requires_grad_()
        cost,rho=weights_and_objective(current,gold,panel,tol,reward,arm)
        credit=-torch.autograd.grad(cost,current)[0]
        with torch.no_grad():
            step_signal=torch.where(rho>0,credit/rho.clamp_min(1e-20)/reward['kl_strength'],0.)
            shift=step_signal.clamp(-reward['max_logit_step'],reward['max_logit_step'])
            target=(logits.detach()+shift).sigmoid()
        kl=torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
        obj=(rho*kl).sum()/rho.sum()
        opt.zero_grad();obj.backward();opt.step()
        trace.append(float(cost.detach()))
    with torch.no_grad(): return model(z,x,h).sigmoid().numpy(),trace,model


def metrics(p,gold,panel):
    g=gold.numpy();k=p.shape[1];ix=panel['choice'].numpy();pred=p[ix].argmax(1)
    def f1(ids):
        y=g[ix][ids];yp=pred[ids]
        count=np.bincount(y,minlength=k);ret=np.bincount(yp,minlength=k);tp=np.bincount(y[y==yp],minlength=k)
        keep=count>0
        return float((2*tp[keep]/(count+ret)[keep]).mean())
    mi=panel['member'].numpy();ym=np.arange(k)[None,:]==g[mi,None]
    b=(p[mi]-ym)**2
    m=dict(choice_f1=f1(np.arange(len(ix))),accuracy=float((pred==g[ix]).mean()),choice_n=len(ix),
        positive_brier=float(b[ym].mean()),negative_brier=float(b[~ym].mean()),member_n=len(mi),cells={})
    for name,edges in panel['pairs'].items():
        i,j,c=edges.numpy().T
        if not len(c):continue
        a,b=p[i,c],p[j,c]
        if name.startswith('boundary'):
            gap=np.where(g[i]==c,a-b,b-a)
            m['cells'][name]=dict(n=len(c),wrong=int((gap<=0).sum()),p10=float(np.quantile(gap,.1,method='inverted_cdf')))
        else:
            m['cells'][name]=dict(n=len(c),p90=float(np.quantile(abs(a-b),.9,method='inverted_cdf')),
                                  weak=float((np.minimum(a,b) if name.endswith('/1') else 1-np.maximum(a,b)).mean()))
    return m


def intervals(p0,p1,gold,panel,groups,cfg):
    g=gold.numpy(); ix=panel['choice'].numpy()
    group_names,group_index=np.unique(np.asarray(groups)[ix],return_inverse=True)
    k=p0.shape[1]
    def hist(p):
        pred=p[ix].argmax(1); y=g[ix]; ok=pred==y
        h=np.zeros((len(group_names),3,k),dtype=int)
        for axis,val,ind in [(0,y,group_index),(1,pred,group_index),(2,y[ok],group_index[ok])]:
            np.add.at(h[:,axis],(ind,val),1)
        return h
    hist0,hist1=hist(p0),hist(p1)
    def f1(h,m):
        sup,ret,tp=np.tensordot(m,h,axes=1)
        keep=sup>0
        return (2*tp[keep]/(sup[keep]+ret[keep])).mean()
    i,j,c=panel['pairs']['exact:different/1'].numpy().T
    assert all(groups[x]==groups[y] for x,y in zip(i,j,strict=True))
    names,keys=np.unique(np.asarray(groups)[i],return_inverse=True)
    gaps=[abs(p[i,c]-p[j,c]) for p in (p0,p1)]
    weak=[np.minimum(p[i,c],p[j,c]) for p in (p0,p1)]
    rng=np.random.default_rng(cfg['seed'])
    diffs=[]
    for _ in range(cfg['bootstrap_draws']):
        m=np.bincount(rng.integers(len(group_names),size=len(group_names)),minlength=len(group_names))
        w=np.bincount(rng.integers(len(names),size=len(names)),minlength=len(names))[keys]
        qs=[np.quantile(np.repeat(z,w),.9,method='inverted_cdf') for z in gaps]
        diffs.append([f1(hist1,m)-f1(hist0,m),qs[1]-qs[0],np.average(weak[1]-weak[0],weights=w)])
    return dict(choice_groups=len(group_names),pair_groups=len(names),columns=['f1','gap_p90','weak'],
                percentile95=np.quantile(diffs,[.025,.975],axis=0).T.tolist())


def execute(args):
    cfg=load(args.config); reward=load(args.reward); torch.set_num_threads(cfg['threads'])
    panels,group,labels,real,bank=partitions(args.package,cfg,args.annotation,args.release)
    data,gold,ix,ids,proof=assemble(args.package,args.speech,cfg,panels,labels,bank,real)
    groups=[group[u] for u in ids]; p=data[0].numpy()
    tol={}
    for name,es in ix['train']['pairs'].items():
        i,j,c=es.numpy().T
        tol[name]=reward['boundary_tolerance'] if name.startswith('boundary') else float(np.quantile(
            np.abs(p[i,c]-p[j,c]),reward['equivalence_reference_quantile'],method='inverted_cdf'))
    result=dict(evidence=proof,protocol_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                reward_sha256=hashlib.sha256(args.reward.read_bytes()).hexdigest(),tolerances=tol,
                splits={k:dict(n=len(v['ids']),ids_sha=key(v['ids']),groups=len({group[u] for u in v['ids']}),
                               choice=len(v['choice']),member=len(v['member']),
                               pairs={n:len(e) for n,e in v['pairs'].items()}) for k,v in panels.items()},
                arms={'baseline':metrics(p,gold,ix['holdout'])})
    for arm in ('choice','select','joint'):
        pred,trace,model=train(data,gold,ix['train'],reward,cfg,arm,tol)
        result['arms'][arm]=metrics(pred,gold,ix['holdout'])
        result['arms'][arm]['train_objective']=[trace[0],trace[-1]]
        if arm=='joint':
            result['intervals']=intervals(p,pred,gold,ix['holdout'],groups,cfg)
            rr=ix['holdout']['choice'].numpy();g=gold.numpy()[rr];a=p[rr].argmax(1)==g;b=pred[rr].argmax(1)==g
            result['flips']=dict(fixed=int((~a&b).sum()),regressed=int((a&~b).sum()),by_card={labels[c]:[int((~a&b&(g==c)).sum()),int((a&~b&(g==c)).sum())] for c in np.unique(g)})
            result['parameters']=sum(x.numel() for x in model.parameters())
            args.artifacts.mkdir(parents=True,exist_ok=True)
            torch.save(model.state_dict(),args.artifacts/'pilot-head.pt')
            np.savez(args.artifacts/'frozen-predictions.npz',uids=ids,baseline=p,joint=pred,gold=g if len(g)==len(ids) else gold.numpy())
    base,joint=[result['arms'][k] for k in ('baseline','joint')]
    cell='exact:different/1'
    result['gates']=dict(choice=joint['choice_f1']>base['choice_f1']+cfg['choice_threshold'],
        select=joint['cells'][cell]['p90']<base['cells'][cell]['p90']-cfg['gap_threshold'],
        weak=joint['cells'][cell]['weak']>=base['cells'][cell]['weak'],
        positive_brier=joint['positive_brier']<=base['positive_brier']+cfg['positive_brier_tolerance'],
        negative_brier=joint['negative_brier']<=base['negative_brier']+cfg['max_negative_brier_increase'])
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('package','speech','annotation','release','reward','config','artifacts','output'):
        ap.add_argument(arg,type=Path)
    execute(ap.parse_args())
