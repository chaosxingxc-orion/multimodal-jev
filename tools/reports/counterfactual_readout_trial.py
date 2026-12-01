"""Frozen-feature, source-TRAIN trial of matched independent and counterfactual credit."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from multimodal_jev.counterfactual_decision import crossed_edges, paired_utility, validate_credit
from multimodal_jev.equal_coverage import evaluate
from multimodal_jev.local_checkpoint import commit_file, commit_json
from multimodal_jev.local_config import load_config
from tools.reports.confirm_stage2_business_rewards import BoundedActor


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def load_inputs(cfg):
    for key in ('factors','panels'):
        if digest(cfg[key]) != cfg[key+'_sha']:
            raise ValueError('changed input: '+key)
    with np.load(cfg['factors'],allow_pickle=False) as f, np.load(cfg['panels'],allow_pickle=False) as panels:
        p,x,h,y = [torch.from_numpy(f[key]) for key in ('prob','x','h','gold')]
        ids, groups, folds, confirm = f['ids'], f['groups'], f['folds'], panels['confirm']
        if (not np.array_equal(y,panels['gold']) or not np.array_equal(groups,panels['group'])
                or not np.array_equal(p,panels['baseline']) or len(set(ids))!=len(ids)
                or len(set(confirm))!=cfg['confirmation_population']):
            raise ValueError('confirmation inputs differ')
        populations = [confirm]+[np.flatnonzero(folds==r) for r in cfg['rounds']]
        sets = [set(groups[idx]) for idx in populations]
        if sum(map(len,sets)) != len(set.union(*sets)):
            raise ValueError('semantic group crossing')
        edges = {}
        for prefix, bundle, idx in [('confirm',panels,confirm)]+[(str(r),f,ix) for r,ix in zip(cfg['rounds'],populations[1:])]:
            local = np.full(len(ids),-1)
            local[idx] = np.arange(len(idx))
            result = []
            for label in (0,1):
                key = ('confirm_' if prefix=='confirm' else 'pair_')+cfg['invariance_cell']+'/'+str(label)
                i,j,c = bundle[key].T
                keep = (local[i]>=0)&(local[j]>=0)
                i,j,c = i[keep],j[keep],c[keep]
                if not len(i) or not np.all((y.numpy()[i]==c)==label) or not np.all((y.numpy()[j]==c)==label):
                    raise ValueError('invalid invariance panel')
                result.append(torch.from_numpy(np.stack([local[i],local[j],c],axis=1)))
            edges[prefix]=result
    return p,x,h,y,ids,groups,populations,edges


def partners(p, y, groups, cfg, seed, hard):
    rng = np.random.default_rng(seed)
    out = []
    for i,label in enumerate(y):
        use_hard = hard and rng.random()<cfg['hard_fraction']
        possible = np.flatnonzero((y!=label)&(groups!=groups[i]))
        if not len(possible):
            raise ValueError('missing negative pool')
        if use_hard:
            # Sample the rival class first, then an audio it owns. Both choices
            # use the frozen probabilities, with all observed classes eligible.
            classes = np.unique(y[possible])
            w = p[i,classes].astype(float)**cfg['sampling_power']
            rival = rng.choice(classes,p=w/w.sum())
            possible = possible[y[possible]==rival]
            w = p[possible,label].astype(float)**cfg['sampling_power']
            j = rng.choice(possible,p=w/w.sum())
        else:
            j = rng.choice(possible)
        out.append((i,j))
    return torch.tensor(out)


def equiv_score(p, edges, joint, gap_cost):
    parts=[]
    for label,triples in enumerate(edges):
        i,j,c=triples.T
        both=torch.stack((p[i,c],p[j,c]),1)
        parts.append((paired_utility(both if label else 1-both,joint)
                      -gap_cost*(both[:,0]-both[:,1]).square()).mean())
    return torch.stack(parts).mean()


def fit(cfg):
    p,x,h,y,ids,groups,pops,edges=load_inputs(cfg)
    ck=validate_credit()
    confirm=pops[0]
    saved={'baseline':p[confirm].numpy()}
    traces={}
    for r,idx in zip(cfg['rounds'],pops[1:]):
        truth=y[idx]
        z=p[idx].logit()
        random,hard=[partners(p[idx].numpy(),truth.numpy(),groups[idx],cfg,cfg['seed']+r,b) for b in (False,True)]
        for arm,spec in cfg['arms'].items():
            actor=BoundedActor(x.shape[1],h.shape[1],cfg)
            opt=torch.optim.Adam(actor.parameters(),lr=cfg['learning_rate'])
            pairs=hard if spec['hard'] else random
            for _ in range(cfg['steps']):
                logits=actor(z,x[idx],h)
                prob=logits.sigmoid()
                loss=F.binary_cross_entropy_with_logits(logits,F.one_hot(truth,h.shape[0]).float())
                if spec['choice']:
                    lp=F.logsigmoid(logits)
                    loss=loss+cfg['choice_weight']*(lp.logsumexp(1)-lp.gather(1,truth[:,None]).flatten()).mean()
                if spec['pair']:
                    joint=spec['joint']
                    cross=paired_utility(crossed_edges(prob,truth,pairs),joint).mean()
                    eq=equiv_score(prob,edges[str(r)],joint,cfg['equiv_gap_cost'])
                    loss=loss-cfg['pair_weight']*(cfg['cross_share']*cross+(1-cfg['cross_share'])*eq)
                opt.zero_grad()
                loss.backward()
                old=[v.detach().clone() for v in actor.parameters()]
                opt.step()
                with torch.no_grad():
                    new=[v.clone() for v in actor.parameters()]
                    for back in range(cfg['max_backtracks']+1):
                        for v,b,a in zip(actor.parameters(),new,old):
                            v.copy_(a+(b-a)*(.5**back))
                        u=actor(z,x[idx],h)
                        kl=(F.softplus(u)-F.softplus(logits.detach())-prob.detach()*(u-logits.detach())).mean()
                        if torch.isfinite(kl) and kl <= cfg['max_step_kl']:
                            break
                    else:
                        raise ValueError('actual update exceeds trust budget')
            with torch.no_grad():
                saved[f'{arm}_{r}']=actor(p[confirm].logit(),x[confirm],h).sigmoid().numpy()
            traces[f'{arm}_{r}']=dict(n=len(idx),pairs=len(pairs),steps=cfg['steps'])
    out=Path(cfg['output'])
    out.mkdir(parents=True,exist_ok=True)
    commit_file(out/'confirmation.npz',lambda f:np.savez(f,**saved))
    commit_json(out/'fit.json',dict(gradient_error=ck,traces=traces,predictions=digest(out/'confirmation.npz')))


def assess(cfg):
    import json
    p,_,_,y,ids,groups,pops,edges=load_inputs(cfg)
    out=Path(cfg['output'])
    fit_proof=json.loads((out/'fit.json').read_bytes())
    if digest(out/'confirmation.npz')!=fit_proof['predictions']:
        raise ValueError('confirmation predictions changed')
    idx=pops[0]
    gold=y[idx].numpy()
    rows=np.arange(len(gold))
    pairs=partners(p[idx].numpy(),gold,groups[idx],cfg,cfg['confirmation_seed'],True)
    def metrics(mat):
        if not np.isfinite(mat).all() or (mat<0).any() or (mat>1).any():
            raise ValueError('invalid readout')
        confidence=mat.max(1)
        hit=mat.argmax(1)==gold
        order=np.lexsort((ids[idx],-confidence))
        accepted=order[:len(gold)*cfg['statistics']['percent']//100]
        i,j=pairs.numpy().T
        a,b=gold[i],gold[j]
        gap=np.minimum(mat[i,a],mat[j,b])-np.maximum(mat[i,b],mat[j,a])
        gaps=[]
        for triples in edges['confirm']:
            i,j,c=triples.numpy().T
            gaps.append(float(np.mean(abs(mat[i,c]-mat[j,c]))))
        return dict(accuracy=float(hit.mean()),accepted_accuracy=float(hit[accepted].mean()),
                    errors=int((~hit[accepted]).sum()),accepted=len(accepted),cross=float((gap>0).mean()),
                    positive_brier=float(((1-mat[rows,gold])**2).mean()),negative_brier=float((mat**2).sum(1).mean()-np.mean(mat[rows,gold]**2))/(mat.shape[1]-1),
                    equiv_negative_gap=gaps[0],equiv_positive_gap=gaps[1])
    with np.load(out/'confirmation.npz',allow_pickle=False) as raw:
        if not np.array_equal(raw['baseline'],p[idx].numpy()):
            raise ValueError('baseline differs')
        by_arm={}
        comparisons={}
        base=metrics(raw['baseline'])
        for arm in cfg['arms']:
            by_arm[arm]=[metrics(raw[f'{arm}_{r}']) for r in cfg['rounds']]
        for ref in ('baseline','independent','uniform_cf','choice'):
            comparisons[ref]=[]
            for r in cfg['rounds']:
                l=raw[ref if ref=='baseline' else f'{ref}_{r}']
                v=raw[f'counterfactual_{r}']
                result=evaluate(ids[idx],groups[idx],np.stack([m.max(1) for m in (l,v)]),
                                np.stack([m.argmax(1)!=gold for m in (l,v)]),**cfg['statistics'])
                comparisons[ref].append(result['differences']['system'])
        def summary(arm, rows_):
            policies=[raw['baseline'] if arm=='baseline' else raw[f'{arm}_{r}'] for r in cfg['rounds']]
            identity=sha256(b''.join(m.tobytes() for m in policies)).hexdigest()
            return dict(queries=len(idx),policy_id=identity,**{k:float(np.mean([v[k] for v in rows_])) for k in rows_[0]})
        summaries={a:summary(a,v) for a,v in by_arm.items()}
        summaries['baseline']=summary('baseline',[base])
        gates={}
        for ref in ['baseline','independent','choice']:
            c=summaries['counterfactual']
            b=summaries[ref]
            gates[ref]=dict(routing=all(s['ci'][1]<0 for s in comparisons[ref]),
                            choice=c['accuracy']>=b['accuracy'],cross=c['cross']>b['cross'],
                            positive=c['positive_brier']<=b['positive_brier'],
                            consistency=c['equiv_positive_gap']<=b['equiv_positive_gap'])
        commit_json(out/'audit.json',dict(audited=True,promote=all(all(row.values()) for row in gates.values()),
                    gates=gates,arms=summaries,rounds=by_arm,baseline=base,paired_risk=comparisons,
                    cross_pairs=len(pairs),equivalent_pairs=[len(t) for t in edges['confirm']],
                    fit=fit_proof,confirm_groups=len(set(groups[idx]))))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config')
    ap.add_argument('local')
    ap.add_argument('phase',choices=('fit','assess'))
    args=ap.parse_args()
    cfg,_=load_config(args.config,args.local)
    torch.set_num_threads(cfg['threads'])
    (fit if args.phase=='fit' else assess)(cfg)
