"""Recompute business credit and its gradient on every published source TRAIN hard pair."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.paired_routing_reward import episode_objective, greedy_routing_utility, paired_utility


def audit(root, cfg):
    manifest = json.loads((root/'manifest.json').read_bytes())
    for name, expected in manifest['files'].items():
        if file_hash(root/name) != expected:
            raise ValueError('training view changed')
    records = [json.loads(line) for line in (root/'episodes.jsonl').read_bytes().splitlines()]
    with np.load(root/'reference.npz', allow_pickle=False) as data:
        ids = {uid:i for i,uid in enumerate(data['ids'])}
        probabilities, gold = data['frozen_probability'],data['gold']
    hard = [r for r in records if r['role']=='hard']
    pairs = np.array([[ids[r['anchor']],ids[r['guard']]] for r in hard])
    if len(pairs)!=manifest['by_role']['hard']:
        raise ValueError('incomplete hard population')
    prob = torch.tensor(probabilities[pairs],dtype=torch.float64)
    if not torch.all((prob>0)&(prob<1)):
        raise ValueError('an exact endpoint requires its original finite logit')
    logits = prob.logit().requires_grad_()
    y = torch.from_numpy(gold[pairs])
    opts = {k:cfg[k] for k in ('choice_temperature','routing_temperature')}
    reward, control, route = paired_utility(logits,y,**opts)
    # Independent enumeration of which request is accepted and which card gets returned.
    winner = prob.argmax(-1)
    if not ((winner[:,0]!=y[:,0]) & (winner[:,1]==y[:,1])).all():
        raise ValueError('training pair does not describe an actual error and a correct guard')
    q = prob.pow(1/opts['choice_temperature'])
    q = q/q.sum(-1,keepdim=True)
    correct = torch.nn.functional.one_hot(y,prob.shape[-1]).double()
    select_left = torch.sigmoid((prob[:,0].max(-1).values-prob[:,1].max(-1).values)/opts['routing_temperature'])
    enumerated = ((select_left[:,None]*q[:,0]*correct[:,0])+
                  ((1-select_left)[:,None]*q[:,1]*correct[:,1])).sum(-1)
    actual, = torch.autograd.grad(reward.sum(), logits)
    right_prob = (correct*q).sum(-1)
    # dJ/dz = sum_i route_i*dq_iy/dz + (q_0y-q_1y)*droute_0/dz.
    route_weights = torch.stack([select_left,1-select_left],-1)
    label_credit = (route_weights*right_prob)[:,:,None]*(correct-q)*(1-prob)/opts['choice_temperature']
    confidence = prob.max(-1).values
    swap = select_left*(1-select_left)*(right_prob[:,0]-right_prob[:,1])/opts['routing_temperature']
    route_credit = (torch.stack([swap,-swap],-1)*confidence*(1-confidence))[:,:,None]*torch.nn.functional.one_hot(winner,prob.shape[-1])
    analytic = label_credit+route_credit
    # One deterministic direction per pair. For tied winners test a smooth direction
    # with identical perturbations on equal logits so the max stays differentiable along it.
    direction = logits.detach().cos()
    eps = cfg['finite_difference_step']
    with torch.no_grad():
        up = paired_utility(logits+eps*direction,y,**opts)[0]
        down = paired_utility(logits-eps*direction,y,**opts)[0]
    fd = ((up-down)/(2*eps)-(analytic*direction).sum((-2,-1))).abs().max().item()
    value_error=(reward-enumerated).abs().max().item()
    grad_error=(actual-analytic).abs().max().item()
    if max(value_error,grad_error)>cfg['gradient_tolerance'] or fd>cfg['finite_difference_tolerance']:
        raise ValueError(f'credit differs from explicit policy: {value_error}, {grad_error}, {fd}')
    # Audit the deployed-answer alternative on the identical audio, rewards and budget.
    business, indifferent, route_g = greedy_routing_utility(logits,y,routing_temperature=opts['routing_temperature'])
    hit = (winner == y).double()
    business_gradient, = torch.autograd.grad(business.sum(),logits)
    exact_g = (select_left[:,None]*(1-select_left[:,None])*(hit[:,0]-hit[:,1])[:,None]*
               torch.tensor([1.,-1.])*confidence*(1-confidence)/opts['routing_temperature'])
    actual_error = (exact_g[:,:,None]*torch.nn.functional.one_hot(winner,prob.shape[-1])-business_gradient).abs().max().item()
    if (actual_error>cfg['gradient_tolerance'] or not torch.all(exact_g[:,0]<0)
            or not torch.all(exact_g[:,1]>0) or not torch.all(indifferent==.5)
            or not torch.allclose(business,route_g[:,1])):
        raise ValueError('swap credit opposes the observed greedy outcome')
    # Before and after a real Choice repair, or for two equally successful answers,
    # exchanging the acceptance cannot improve utility. There must be no incentive.
    joint_hit = winner.clone()
    joint_miss = (winner+1)%prob.shape[-1]
    for targets in (joint_hit,joint_miss):
        neutral,_,_ = greedy_routing_utility(logits,targets,routing_temperature=opts['routing_temperature'])
        same, = torch.autograd.grad(neutral.sum(),logits)
        if same.abs().max().item()>cfg['gradient_tolerance']:
            raise ValueError('nonzero routing credit for equally correct outcomes')
    folds=np.array([r['fold'] for r in hard])
    losses={}
    signs={}
    for fold in sorted(set(folds)):
        examples=[r for r in hard if r['fold']==fold]
        ix=np.array([[ids[r['anchor']],ids[r['reverse']],ids[r['guard']],
                      ids[r['equivalent'][0]],ids[r['equivalent'][1]]] for r in examples])
        rep=np.array([ids[r['anchor']] for r in records if r['fold']==fold and r['role']=='uniform'])
        ref=torch.tensor(probabilities[ix],dtype=torch.float64)
        z=ref.logit().requires_grad_(); zr=torch.tensor(probabilities[rep],dtype=torch.float64).logit().requires_grad_()
        e=torch.tensor([r['equivalent'][2] for r in examples]); yy=torch.from_numpy(gold[ix]); yr=torch.from_numpy(gold[rep])
        vals={}
        directions={}
        unique,inverse=np.unique(np.r_[ix.ravel(),rep],return_inverse=True)
        zi=torch.tensor(probabilities[unique],dtype=torch.float64).logit().requires_grad_()
        mapped=inverse[:ix.size].reshape(ix.shape); replay_rows=inverse[ix.size:]
        top_rival=np.where(np.arange(probabilities.shape[1])!=gold[unique,None],probabilities[unique],-1).argmax(-1)
        for arm in cfg['arms']:
            loss,terms=episode_objective(z,yy,ref,e,zr,yr,cfg,arm)
            grads=torch.autograd.grad(loss,(z,zr),allow_unused=True)
            if not all(torch.isfinite(v).all() for v in (loss,*[t for t in grads if t is not None])):
                raise ValueError('nonfinite TRAIN objective')
            vals[arm]={k:float(v.detach()) for k,v in terms.items()}
            aliased,_=episode_objective(zi[mapped],yy,ref,e,zi[replay_rows],yr,cfg,arm)
            gradient,=torch.autograd.grad(aliased,zi)
            delta=(-gradient*zi.sigmoid()*(1-zi.sigmoid())).detach().numpy()
            if not np.isfinite(delta).all():
                raise ValueError('invalid unit-logit direction')
            strata={}
            for role,col in [('wrong',0),('correct_guard',2)]:
                ii=mapped[:,col]; dy=delta[ii,gold[unique[ii]]]; dr=delta[ii,top_rival[ii]]
                strata[role]=dict(n=len(ii),margin_up=int((dy>dr).sum()),margin_down=int((dy<dr).sum()),
                                      margin_flat=int((dy==dr).sum()),gold_down=int((dy<0).sum()),
                                      rival_up=int((dr>0).sum()))
            directions[arm]=strata
        signs[str(fold)]=directions
        if any(vals['business'][k]!=v for k,v in vals['edge_guard'].items()):
            raise ValueError('business-only ablation changed uncontrolled terms')
        losses[str(fold)]=vals
    rows=[]
    for fold in sorted(set(folds)):
        take=folds==fold
        rows.append(dict(fold=int(fold),pairs=int(sum(take)),
                    wrong_more_confident=int((confidence[take,0]>confidence[take,1]).sum()),
                    soft_reward_prefers_correct=int((right_prob[take,1]>right_prob[take,0]).sum()),
                    soft_reward_prefers_wrong=int((right_prob[take,1]<right_prob[take,0]).sum()),
                    utility=float(reward[take].detach().mean()),equal_credit=float(control[take].mean().detach())))
    return dict(unit_logit_gradient_direction=signs,objective_terms_on_frozen_input=losses,source_view=file_hash(root/'manifest.json'),cases=len(hard),rounds=rows,
                enumeration_max_error=value_error,analytic_gradient_max_error=grad_error,
                directional_fd_max_error=fd,greedy_route_gradient_max_error=actual_error,
                greedy_correct_credit=int((exact_g[:,1]>0).sum()),greedy_wrong_credit=int((exact_g[:,0]<0).sum()),npu_executed=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for field in ('view','config','output'):
        cli.add_argument(field,type=Path)
    args=cli.parse_args()
    cfg=json.loads(args.config.read_bytes())
    torch.set_num_threads(cfg['threads'])
    report=audit(args.view,cfg)
    report['config_sha256']=file_hash(args.config)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
