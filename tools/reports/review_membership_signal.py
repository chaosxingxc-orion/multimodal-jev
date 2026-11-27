"""Decompose the fixed TRAIN risk and independently verify a collected finite actor readout."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from multimodal_jev.baseline import file_hash
from multimodal_jev.context_tpo_membership import losses, targets, verify_update
from multimodal_jev.frozen_probability import reference_logits, transform
from tools.reports.build_membership_tpo import checked, read
from tools.reports.membership_readout import audit as readout


def components(z,u,g,spec):
    h=transform(z,spec['scale'])
    q=h.sigmoid()
    lq=F.logsigmoid(h); logu=u.clamp_min(torch.finfo(u.dtype).tiny).log()
    kl=u*(logu-lq)+(1-u)*((1-u).clamp_min(torch.finfo(u.dtype).tiny).log()-F.logsigmoid(-h))
    member,comp=losses(z,u,spec)
    if not torch.allclose(kl.mean(-1),member,rtol=1e-5,atol=1e-8): raise ValueError('component sum differs')
    yes=kl.gather(1,g[:,None])[:,0]
    K=kl.shape[1]
    # The two derivatives include different normalization; neither is a parameter gradient.
    a=spec['scale']['a']
    dm=(q-u)*a/K
    dc=(q/q.sum(-1,keepdim=True)*u.sum(-1,keepdim=True)-u)*(1-q)*a
    both=dm+spec['competition_weight']*dc
    return dict(loss=member+spec['competition_weight']*comp,positive_kl=yes,
                negative_kl=(kl.sum(-1)-yes)/(K-1),member=member,
                positive_score=q.gather(1,g[:,None])[:,0],target_positive=u.gather(1,g[:,None])[:,0],
                positive_raw_logit_gradient=both.gather(1,g[:,None])[:,0],
                common_bias_gradient=both.sum(-1))


def review(pool,root,out):
    ops=root/'ops-admission'; receipt=read(ops/'finite-collected.json')
    entry=root/'package/entry'; data=entry/'targets'; bind=receipt['binding']
    plan=read(checked(entry/'optimizer-buckets.json',bind['optimizer_sha']))
    m=read(checked(data/'MANIFEST.json',bind['target_sha'])); spec=m['membership_objective']
    base=read(checked(pool/'MANIFEST.json',m['pool_manifest_sha256']))
    if not (read(ops/'terminal.json')['exit_code']==0 and receipt['passed'] and receipt['window']=='finite'
            and read(out/'result.json')['policy']==receipt['endpoint']
            and file_hash(out/'policy/MANIFEST.json')==receipt['manifest_sha256']
            and base['source_policy']==m['source_policy']):
        raise ValueError('endpoint or target identity differs')
    for name in ('finite','infer-0','infer-1'):
        seal=read(ops/(name+'-inspect.json')); launch=read(ops/(name+'-launch.json'))
        if seal['Id']!=launch['container_id'] or (seal['State']['Status'],seal['State']['ExitCode'])!=('exited',0):
            raise ValueError('window did not exit cleanly')
    for f in ('rows.json','targets.pt','reference.pt'):checked(data/f,m['files'][f])
    r=readout(data,out,plan,m); old=receipt['membership_readout']
    if r.get('readiness') != old.get('readiness'):
        raise ValueError('independent research decision does not match the finite receipt')
    if any(r[k]!=old[k] for k in ('rows','strata','groups')) or any(
        not math.isclose(v,old[s][k],abs_tol=1e-6,rel_tol=1e-5) for s in ('parent','endpoint') for k,v in r[s].items()):
        raise ValueError('readout does not reproduce')
    pop=read(checked(pool/'rows.json',base['files']['rows.json']))
    ref=torch.load(checked(pool/'reference.pt',base['files']['reference.pt']),weights_only=True)
    keys=sorted(pop,key=lambda k:pop[k]['index']); gold=torch.tensor([pop[k]['gold'] for k in keys])
    z=reference_logits(ref,spec['scale']).float();u=targets(ref,gold,spec);c=components(z,u,gold,spec)
    gap=z.gather(1,gold[:,None]).flatten()-z.scatter(1,gold[:,None],-torch.inf).amax(-1)
    def summary(mask):
        return dict(n=int(mask.sum()),**{k:float(x[mask].double().mean()) for k,x in c.items()})
    strata={k:summary(v) for k,v in dict(all=torch.ones_like(gap,dtype=torch.bool),wrong=gap<0,
                                          tie=gap==0,strict_correct=gap>0).items()}
    rec=[v for i in range(bind['world_size']) for v in read(out/f'rank-{i}/membership-readout.json')]
    idx=[pop[v['id']]['index'] for v in rec];g=gold[idx]
    z0=z[idx].double();z1=reference_logits(torch.tensor([v['prob'] for v in rec]),spec['scale']).double()
    dz=z1-z0;d=dz.mean(1);ys=torch.arange(len(idx)); shift=dz.mean()
    def raw(p):
        q=transform(p,spec['scale']).sigmoid()
        return dict(mean_positive=float(q[ys,g].mean()),max_positive=float(q[ys,g].max()),
                    mean_negative=float(q.masked_select(~F.one_hot(g,q.shape[-1]).bool()).mean()),
                    strict_correct=int((p[ys,g]>p.scatter(1,g[:,None],-torch.inf).amax(1)).sum()),
                    top1_correct=int((p.argmax(1)==g).sum()))
    batch=[]
    for ordinal,n in enumerate(plan['finite'],1):
        b=plan['updates'][n];step=read(out/f'update-{ordinal:04d}.json')
        verify_update(step,ordinal,[plan['updates'][v]['real'] for v in plan['finite']],spec)
        ids=[s['id'] for s in b['slots'] if not s['padding']];ix=[pop[k]['index'] for k in ids]
        vr=read(data/'rows.json');w=torch.tensor([vr[k]['population_weight'] for k in ids],dtype=torch.float64)*len(plan['updates'])/m['real_exposures']
        init=float(c['loss'][ix].double()@w)
        if ordinal==1 and abs(init-step['metrics']['jev/tpo_loss'])>1e-6:raise ValueError('step one parent objective differs')
        batch.append(dict(real=b['real'],formal_position=n+1,parent=init,pre_update=step['metrics']['jev/tpo_loss'],
                          grad_norm=step['metrics']['actor/grad_norm'],initial_common_bias_gradient=float(c['common_bias_gradient'][ix].double()@w)))
    # Negative control: restore only the pre-update mean from these same
    # recordings. This uses paired reference scores, not a deployable calibrator.
    wt={k['stratum']: k['eligible']/k['real'] for k in plan['membership_readout']}
    vr=read(data/'rows.json')
    area=torch.tensor([wt[vr[v['id']]['stratum']]*vr[v['id']]['population_weight'] for v in rec],dtype=torch.float64)
    def loss_at(p):
        mem,cmp=losses(p.float(),u[idx],spec)
        return float((area*(mem+spec['competition_weight']*cmp)).sum()/area.sum())
    remove_common=dict(weighted_parent=loss_at(z0),weighted_endpoint=loss_at(z1),
                       weighted_endpoint_recentered=loss_at(z1-shift),unweighted_recentered=raw(z1-shift))
    # Train a single shared output-bias coordinate *only on the first update batch*.
    # This calibrator does not consume readout observations and cannot change rank.
    # Use the nearest stationary point in the descent direction, not a global claim.
    from scipy.optimize import brentq
    ids=[s['id'] for s in plan['updates'][plan['finite'][0]]['slots'] if not s['padding']]
    ix=[pop[k]['index'] for k in ids]
    gw=torch.tensor([vr[k]['population_weight'] for k in ids],dtype=torch.float64)
    za=z[ix].double();ua=u[ix].double();sa=spec['scale']['a'];lam=spec['competition_weight']
    def derivative(offset):
        h=transform(za+offset,spec['scale']);q=h.sigmoid()
        share=F.logsigmoid(h).softmax(-1)
        grad=(q-ua).mean(-1)+lam*((share*ua.sum(-1,keepdim=True)-ua)*(1-q)).sum(-1)
        return float(sa*(gw@grad)/gw.sum())
    direction=-math.copysign(1,derivative(0))
    bracket=direction/sa
    while derivative(0)*derivative(bracket)>0:
        bracket*=2
        if abs(bracket)>float((za.abs().max()+1)*16): raise ValueError('bias stationary point not bracketed')
    delta=brentq(derivative,min(0,bracket),max(0,bracket))
    def row_average(offset):
        aa,bb=losses((za+offset).float(),ua.float(),spec);return float((aa+lam*bb).double()@gw/gw.sum())
    control=dict(fitted_rows=len(ids),raw_bias_from_first_batch=delta,first_batch_before=row_average(0.),
                 first_batch_after=row_average(delta),readout_before=loss_at(z0),readout_after=loss_at(z0+delta),
                 changed_rankings=0,observed_readout_mean_shift=float(shift))
    # An affine change with positive slope can make negative gaps less negative
    # without changing one ranking. Keep this diagnostic separate from the frozen gate.
    hard=torch.tensor([vr[v['id']]['stratum']=='rank_error' for v in rec])
    def margin(p):
        return p[ys,g]-p.scatter(1,g[:,None],-torch.inf).amax(1)
    centered0=z0-z0.mean(1,keepdim=True); centered1=z1-z1.mean(1,keepdim=True)
    var0=centered0.square().sum(1)
    if (var0<=0).any():raise ValueError('unidentifiable per-row affine control')
    slopes=(centered0*centered1).sum(1)/var0
    affine=z1.mean(1,keepdim=True)+centered0*slopes[:,None]
    def rank(p):
        gold_log=p[ys,g,None];cols=torch.arange(p.shape[1])
        return 1+(p>gold_log).sum(1)+((p==gold_log)&(cols[None,:]<g[:,None])).sum(1)
    rr0,rr1=rank(z0),rank(z1)
    relative=dict(hard_rows=int(hard.sum()),all_slopes_positive=bool((slopes>0).all()),
                  mean_row_slope=float(slopes.mean()),hard_raw_gap_change=float((margin(z1)-margin(z0))[hard].mean()),
                  hard_gap_beyond_affine=float((margin(z1)-margin(affine))[hard].mean()),
                  hard_better_rank=int((rr1[hard]<rr0[hard]).sum()),hard_worse_rank=int((rr1[hard]>rr0[hard]).sum()),
                  hard_equal_rank=int((rr1[hard]==rr0[hard]).sum()))
    # Exact directional derivative at the frozen logits on this fixed panel.
    # Endpoints supply an output chord, not an extrapolation of Adam's parameter path.
    hz=transform(z0,spec['scale']);q=hz.sigmoid();uu=u[idx].double()
    gm=sa*(q-uu)/uu.shape[-1]
    gc=sa*(F.logsigmoid(hz).softmax(-1)*uu.sum(-1,keepdim=True)-uu)*(1-q)
    def derivative_part(grad,delta):
        return float((area*(grad*delta).sum(1)).sum()/area.sum())
    direction=z1-z0;grad=gm+lam*gc
    # Weighted across recording×cards for this population's affine decomposition.
    scalar=(area*direction.mean(1)).sum()/area.sum()
    affine_delta=affine-z0
    direct=derivative_part(grad,direction)
    common=derivative_part(grad,scalar)
    row_affine=derivative_part(grad,affine_delta)
    ray=dict(directional_derivative=direct,member=derivative_part(gm,direction),
             weighted_competition=derivative_part(lam*gc,direction),common_offset=common,
             row_affine_minus_common=row_affine-common,residual_after_row_affine=direct-row_affine,
             total_observed_change=loss_at(z1)-loss_at(z0),
             higher_order_remainder=loss_at(z1)-loss_at(z0)-direct,
             interpretation='positive derivative rules out improvement for sufficiently small positive moves on this output chord only')
    return dict(output_chord=ray,relative_readout=relative,first_batch_bias_control=control,output_offset_control=remove_common,binding=bind,endpoint=receipt['endpoint'],receipt_sha256=file_hash(ops/'finite-collected.json'),
                training_population=strata,finite_updates=batch,readout=r,unweighted=dict(before=raw(z0),after=raw(z1),
                all_logits_decreased=int((dz<0).sum()),total_pairs=dz.numel(),
                mean_raw_shift=float(shift),mean_calibrated_shift=float(spec['scale']['a']*shift),
                energy_fraction_global_shift=float(shift.square()/dz.square().mean()),
                per_audio_mean_shift_range=[float(d.min()),float(d.max())],
                fixes=int(((z0.argmax(1)!=g)&(z1.argmax(1)==g)).sum()),regressions=int(((z0.argmax(1)==g)&(z1.argmax(1)!=g)).sum())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pool','root','finite_files'):p.add_argument(k,type=Path)
    p.add_argument('--threads',required=True,type=int);args=p.parse_args();torch.set_num_threads(args.threads)
    print(json.dumps(review(args.pool,args.root,args.finite_files),indent=2,allow_nan=False))
