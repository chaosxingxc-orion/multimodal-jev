"""Confirm the revised shared policy on source TRAIN groups isolated from the first pilot."""
import argparse
from collections import defaultdict
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from multimodal_jev.fixed_card_sampling import alternatives, identify, norm
from tools.reports.audit_choice_select_credit import read
from tools.reports.pilot_stage2_business_rewards import (
    Actor, assemble, intervals, key, load, metrics, partitions, risk,
)


def confirmation_panel(args, cfg, revision, panels, group, real, labels, folds):
    root=args.package
    receipt=load(root/'actor/ops/tpo-collected.json')
    manifest=load(root/'targets/MANIFEST.json',receipt['binding']['target_sha'])
    calibration=load(root/'targets/calibration.json',manifest['files']['calibration.json'])
    pool=load(root/'pool/MANIFEST.json',manifest['fixed_card_select']['pool_sha256'])
    annotations=[json.loads(line) for line in read(args.annotation,pool['sources']['annotation']).splitlines()]
    people=load(args.speakers,pool['sources']['speaker_metadata'])
    business=load(args.cards,pool['sources']['business_cards'])
    texts=defaultdict(set)
    for annotation in annotations:
        for recording in annotation['recordings']:
            texts['slurp:'+recording['file']].add(norm(annotation['sentence']))
    seen={u for v in panels.values() for u in v['ids']}
    seen_sha={real[u]['audio_sha256'] for u in seen}
    seen_group={real[u]['source_group'] for u in seen}
    seen_text={w for u in seen for w in texts[u]}
    eligible={}
    for record in calibration:
        uid=record['id']
        if uid not in real or len(texts[uid])!=1:
            continue
        source=real[uid]
        assert source['intent']==record['intent'] and source['audio_sha256']==record['audio_sha256']
        assert source['source_group']==record['source_group'] and not source['known_pending_source']
        word,=texts[uid]
        if word in seen_text or source['source_group'] in seen_group or source['audio_sha256'] in seen_sha or uid in seen:
            continue
        eligible[uid]=dict(source,synthetic=False,text=word)
    # Union source group, wording and audio identities before fold assignment.
    parent={}
    def head(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for source in eligible.values():
        keys=sorted({head((field,source[field])) for field in ['source_group','text','audio_sha256']})
        for field in keys[1:]:
            parent[field]=keys[0]
    for uid,source in eligible.items():
        group[uid]=str(head(('source_group',source['source_group'])))
    clean={u:v for u,v in eligible.items() if int(key(cfg['seed'],'confirmation',group[u]),16)%cfg['folds'] in folds}
    checked,_=identify(clean,annotations,people,pool['rules'])
    mates,_=alternatives(checked,{k:v['active_peers'] for k,v in business['cards'].items()},pool['rules'])
    edges=defaultdict(set)
    for uid,records in mates.items():
        for rec in records:
            partner,cell,peer=rec['id'],rec['cell'],rec['peer']
            label=checked[uid]['label']
            ends=sorted((uid,partner))
            if cell.startswith('boundary'):
                for name in (label,peer):
                    edges[cell].add((*ends,labels.index(name)))
            else:
                edges[cell+'/1'].add((*ends,labels.index(label)))
                if peer and cell.startswith('exact'):
                    edges[cell+'/0'].add((*ends,labels.index(peer)))
    select=lambda vals,cap: sorted(vals,key=lambda x:key(cfg['seed'],'confirm-sample',x))[:cap]
    choice=select(clean,revision['max_confirm_choice'])
    member=select(clean,revision['max_confirm_member'])
    pairs={k:select(e,revision['max_confirm_pairs_per_cell']) for k,e in edges.items()}
    ids=sorted(set(choice+member)|{u for es in pairs.values() for a,b,_ in es for u in [a,b]})
    assert not set(ids)&seen
    return dict(ids=ids,choice=choice,member=member,pairs=pairs)


class BoundedActor(Actor):
    def __init__(self,d,c,revision):
        super().__init__(d,c)
        self.offset_limit=revision['max_interaction_logit']
        self.scale_limit=revision['max_scale_increment']

    def forward(self,z,x,h):
        scale=1+self.scale_limit*torch.tanh(self.shared[1])
        adjustment=self.offset_limit*torch.tanh((x@self.bilinear)@h.T+h@self.bias+(h@self.slope)*z+self.shared[0])
        return scale*z+adjustment


def step_rewards(prob,gold,panel,tol,weights,revision,arm):
    n,k=prob.shape
    rho=torch.zeros_like(prob)
    cost=prob.sum()*0
    if arm in ('choice','joint'):
        ix=panel['choice']; y=gold[ix]; z=prob[ix].logit()
        row=torch.arange(len(ix))
        neg=z.masked_fill(F.one_hot(y,k).bool(),-torch.inf)
        rival=neg.argmax(1)
        counts=y.bincount(minlength=k)
        alpha=revision['class_mixture_uniform']
        mass=(1-alpha)/len(y)+alpha/(counts.gt(0).sum()*counts[y])
        temp=revision['choice_temperature']
        cost=cost+(mass*temp*F.softplus((revision['margin_log_odds']-z[row,y]+z[row,rival])/temp)).sum()
        # The trust cost uses the same mass for each of the two participants.
        rho[ix,y]+=mass;rho[ix,rival]+=mass
    if arm in ('select','joint'):
        ix=panel['member']; y=F.one_hot(gold[ix],k).bool()
        multiplier=revision['select_multiplier']*weights['select_member_share']
        neg_share=revision['wrong_card_share']
        mass=torch.where(y,(1-neg_share)/len(ix),neg_share/(len(ix)*(k-1)))*multiplier
        cost=cost+(mass*(prob[ix]-y.float()).square()).sum()
        rho[ix]+=mass
        for name,edges in panel['pairs'].items():
            i,j,c=edges.T
            pp=torch.stack((prob[i,c],prob[j,c]),1)
            yy=torch.stack((gold[i]==c,gold[j]==c),1)
            multiplier=weights['select_pair_share']*weights['pair_mass'][name]*revision['select_multiplier']
            pair=risk(pp,yy,tol[name])
            if not name.startswith('boundary'):
                d=(pp[:,0]-pp[:,1]).abs()
                pair=(revision['weak_pair_share']*pair+revision['tail_gap_share']*
                      (d-tol[name]).relu().square()/(1-revision['tail_probability_tolerance']))
            cost=cost+multiplier*pair.mean()
            w=torch.full_like(c,multiplier/len(c),dtype=prob.dtype)
            rho.index_put_((i,c),w,accumulate=True);rho.index_put_((j,c),w,accumulate=True)
    return cost,rho


def fit(data,gold,panel,weights,cfg,rev,arm,tol):
    prob,x,h=data; z=prob.logit()
    model=BoundedActor(x.shape[1],h.shape[1],rev)
    opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    for _ in range(cfg['iterations']):
        logits=model(z,x,h)
        cur=logits.detach().sigmoid().requires_grad_()
        cost,rho=step_rewards(cur,gold,panel,tol,weights,rev,arm)
        credit=-torch.autograd.grad(cost,cur)[0]
        with torch.no_grad():
            shift=torch.where(rho>0,credit/rho.clamp_min(1e-20)/weights['kl_strength'],0)
            target=(logits.detach()+shift.clamp(-weights['max_logit_step'],weights['max_logit_step'])).sigmoid()
        loss=(rho*F.binary_cross_entropy_with_logits(logits,target,reduction='none')).sum()/rho.sum()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        scale=(1+model.scale_limit*torch.tanh(model.shared[1])).item()
        return model(z,x,h).sigmoid().numpy(),scale,model



def protected_fit(data,gold,panel,weights,cfg,rev,assignment,arm,tol, reward_fn=step_rewards, choice_enabled=None, actor_device=None):
    prob,x,h=data
    model=BoundedActor(x.shape[1],h.shape[1],rev)
    params=list(model.parameters())
    z=prob.logit()
    opt=torch.optim.Adam(params,lr=cfg['learning_rate'])
    history=[]
    def flat(tensors):
        return torch.cat([v.reshape(-1) for v in tensors])
    mask=flat([torch.full_like(v,0. if v is model.shared else 1.) for v in params])
    def actor_forward():
        if actor_device is None:
            return model(z,x,h)
        parameters = {name: parameter.to(actor_device) for name, parameter in model.named_parameters()}
        return torch.func.functional_call(model, parameters, actor_inputs).cpu()

    if actor_device is not None:
        actor_inputs = tuple(t.to(actor_device) for t in (z,x,h))
    for step in range(1,cfg['iterations']+1):
        logits=actor_forward()
        def credit(branch):
            p=logits.detach().sigmoid().requires_grad_()
            cost,rho=reward_fn(p,gold,panel,tol,weights,rev,branch)
            grad=torch.autograd.grad(cost,p)[0]
            with torch.no_grad():
                delta=torch.where(rho>0,-grad/rho.clamp_min(1e-20)/weights['kl_strength'],0.)
                target=(logits.detach()+delta.clamp(-weights['max_logit_step'],weights['max_logit_step'])).sigmoid()
                u=(p.detach()-target)*rho/rho.sum()
            surrogate=flat(torch.autograd.grad(logits,params,grad_outputs=u,retain_graph=True))
            true=flat(torch.autograd.grad(logits,params,grad_outputs=grad*p.detach()*(1-p.detach()),retain_graph=True))
            return surrogate,true
        main='choice' if arm=='choice' else 'select'
        g,actual=credit(main)
        if main=='choice':
            g=g*mask
        if arm=='scale':
            # BoundedActor.shared stores the global offset followed by the slope.
            scale_mask = flat([torch.tensor([0., 1.]) if v is model.shared else torch.zeros_like(v) for v in params])
            g = g * scale_mask
        use_choice = arm == 'joint' and (choice_enabled is None or choice_enabled(logits.detach().sigmoid()))
        choice=credit('choice')[0] if use_choice else None
        before=flat([v.detach() for v in params])
        for v,part in zip(params,g.split([v.numel() for v in params]),strict=True):
            v.grad=part.reshape_as(v).clone()
        opt.step()
        with torch.no_grad():
            ds=flat([v.detach() for v in params])-before
            if choice is not None:
                scale=flat([opt.state[v]['exp_avg_sq'].sqrt()/np.sqrt(1-opt.param_groups[0]['betas'][1]**step) for v in params])
                proposed=(-choice/(scale+opt.param_groups[0]['eps'])*mask).double()
                # Closest correction in the intersection of two halfspaces in the
                # restricted (ranking) subspace. The origin is always feasible.
                normals=torch.stack([(-actual*mask).double(),(ds*mask).double()])
                normals=normals/normals.norm(dim=1,keepdim=True).clamp_min(assignment['epsilon'])
                candidates=[proposed,torch.zeros_like(proposed)]
                for a in normals:
                    candidates.append(proposed-proposed.dot(a)*a)
                candidates.append(proposed-normals.T@(torch.linalg.pinv(normals@normals.T)@(normals@proposed)))
                ok=[d for d in candidates if bool((normals@d>=-1e-9).all())]
                dc=min(ok,key=lambda d:float((d-proposed).square().sum()))
                radius=assignment['choice_relative_radius']*ds.norm()
                dc=(dc*min(1.,float(radius/dc.norm().clamp_min(1e-15)))).float()
                for v,part in zip(params,dc.split([v.numel() for v in params]),strict=True):
                    v.add_(part.reshape_as(v))
                history.append(dict(select_step=float(ds.norm()),choice_step=float(dc.norm()),
                    true_select_gradient_dot_extra=float(actual.dot(dc)),choice_gradient_dot_extra=float(choice.dot(dc)),
                    select_gradient_dot_base=float(actual.dot(ds))))
    with torch.no_grad():
        scale=(1+model.scale_limit*torch.tanh(model.shared[1])).item()
        return actor_forward().sigmoid().numpy(),scale,model,history

def run(args):
    cfg=load(args.config); rev=load(args.revision); weights=load(args.reward)
    torch.set_num_threads(cfg['threads'])
    panels,groups,labels,real,bank=partitions(args.package,cfg,args.annotation,args.release)
    assign=load(args.assignment) if getattr(args,'assignment',None) else None
    folds=assign['confirmation_folds'] if assign else rev['final_source_calibration_folds']
    confirm=confirmation_panel(args,cfg,rev,panels,groups,real,labels,folds)
    panels['holdout']=confirm
    data,gold,ix,ids,proof=assemble(args.package,args.speech,cfg,panels,labels,bank,real)
    probs=data[0].numpy()
    tol={}
    for name,es in ix['train']['pairs'].items():
        i,j,c=es.numpy().T
        tol[name]=0. if name.startswith('boundary') else float(np.quantile(abs(probs[i,c]-probs[j,c]),.9,method='inverted_cdf'))
    outputs={'baseline':metrics(probs,gold,ix['holdout'])}
    result=dict(evidence=proof,arms=outputs,confirmation_roster_sha=key(confirm['ids']),tolerances=tol)
    if assign:
        result['config_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  [args.config,args.revision,args.reward,args.assignment]}
        result['folds']=folds
    for arm in ('choice','select','joint'):
        if assign:
            pred,scale,model,history=protected_fit(data,gold,ix['train'],weights,cfg,rev,assign,arm,tol)
            if history: result['gradient_audit']=history
        else:
            pred,scale,model=fit(data,gold,ix['train'],weights,cfg,rev,arm,tol)
        outputs[arm]=metrics(pred,gold,ix['holdout'])
        outputs[arm]['shared_scale']=scale
        if arm=='joint':
            result['intervals']=intervals(probs,pred,gold,ix['holdout'],[groups[u] for u in ids],cfg)
            scaled=(data[0].logit()*scale).sigmoid().numpy()
            outputs['common_scale_only']=metrics(scaled,gold,ix['holdout'])
            rr=ix['holdout']['choice'].numpy(); y=gold.numpy()[rr]
            hit0=probs[rr].argmax(1)==y;hit1=pred[rr].argmax(1)==y
            result['choice_flips']={labels[c]:[int((~hit0&hit1&(y==c)).sum()),int((hit0&~hit1&(y==c)).sum())] for c in np.unique(y)}
            result['parameters']=sum(p.numel() for p in model.parameters())
            args.artifacts.mkdir(exist_ok=True,parents=True)
            torch.save(model.state_dict(),args.artifacts/'head.pt')
            np.savez(args.artifacts/'predictions.npz',ids=ids,gold=gold.numpy(),baseline=probs,joint=pred)
            (args.artifacts/'panels.json').write_text(json.dumps(confirm))
    base,joint=outputs['baseline'],outputs['joint']; c='exact:different/1'
    result['gates']=dict(choice=joint['choice_f1']>base['choice_f1'],select=joint['cells'][c]['p90']<base['cells'][c]['p90'],
            weak=joint['cells'][c]['weak']>=base['cells'][c]['weak'],positive_brier=joint['positive_brier']<=base['positive_brier']+cfg['positive_brier_tolerance'],
            negative_brier=joint['negative_brier']<=base['negative_brier']+cfg['max_negative_brier_increase'])
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for keyname in ('package','speech','annotation','speakers','cards','release','reward','config','revision','artifacts','output'):
        ap.add_argument(keyname,type=Path)
    ap.add_argument('--assignment',type=Path)
    run(ap.parse_args())
