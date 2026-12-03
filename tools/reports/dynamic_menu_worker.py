"""One native data-parallel optimizer on four devices, with synchronized online EMA."""
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch
import torch.distributed as dist

from multimodal_jev.baseline import file_hash
from multimodal_jev.card_acoustic_pack import PackedAcoustics
from multimodal_jev.context_policy_artifacts import read_execution_bundle
from multimodal_jev.dynamic_menu_reward import MenuSampler, reward_terms
from multimodal_jev.local_checkpoint import commit_file, commit_json
from multimodal_jev.policy_identity import checkpoint_identity
from multimodal_jev.stage2_step_control import CONTROL_FILE, enabled, worker_scale, audit_updates
from multimodal_jev.model_provider import resolve_provider
from tools.reports.card_scoring_benchmark import render
from tools.reports.context_transfer_macro_parity import load_native_reference
from tools.reports.native_boundary_worker import get


def train(root,arm,finite=False,*,inputs=None):
    import torch_npu
    inputs = inputs or root
    if arm == 'stage2-contract-select':
        from tools.reports.fit_contract_select import train as train_contract
        return train_contract(root, arm, finite, inputs=inputs)
    config_sha = file_hash(inputs/'config.json')
    source_sha = file_hash(inputs/'source.tgz')
    c=json.loads((inputs/'config.json').read_bytes())
    control_sha = step_scale = None
    if not finite and enabled(c):
        path = inputs/CONTROL_FILE
        step_scale = worker_scale(json.loads(path.read_bytes()), c, config_sha, source_sha)
        control_sha = file_hash(path)
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world = int(os.environ['WORLD_SIZE'])
    local_world = int(os.environ['LOCAL_WORLD_SIZE'])
    mounted = {int(p.name.removeprefix('davinci')) for p in Path('/dev').glob('davinci[0-9]*')}
    nodes = c.get('distributed_devices')
    if (world != c['width'] or len(mounted) != local_world or
            (nodes is None and world != local_world) or
            (nodes is not None and mounted != set(nodes[rank // local_world]))):
        raise ValueError('Stage2 device geometry differs from the frozen assignment')
    device=torch.device('npu',local_rank);torch.npu.set_device(device);torch.npu.matmul.allow_hf32=False
    torch.set_num_threads(c['threads']);torch.manual_seed(c['seed']);torch.npu.manual_seed_all(c['seed'])
    dist.init_process_group('gloo')
    def average(value):
        reduced=value.detach().cpu().clone()
        dist.all_reduce(reduced);return reduced.div_(world)
    def gather(value):
        value=value.detach().cpu()
        out=[torch.empty_like(value) for _ in range(world)]
        dist.all_gather(out,value.contiguous());return torch.cat(out)
    base=inputs/'frozen' if nodes is not None else Path('/frozen')
    parent=get(base/'parent.json',c['parent_sha'])
    cards=get(base/'targets/cards.json',c['cards_sha'])
    panel=get(inputs/'panel.json',c['panel_sha']); n=panel['hold_offset']
    if file_hash(inputs/'panel.npz')!=c['arrays_sha'] or panel['source_policy']!=parent['source_policy_id'] or panel['labels']!=cards['labels']:
        raise ValueError('incompatible stage1 population')
    with np.load(inputs/'panel.npz',allow_pickle=False) as f:
        y,groups,ref,ids=[f[k] for k in ('gold','groups','baseline','ids')]
    rows=panel['rows']
    if set(groups[:n]) & set(groups[n:]):raise ValueError('training and validation groups overlap')
    held=np.sort(np.random.default_rng(c['validation_seed']).choice(np.arange(n,len(rows)),size=c['validation_queries'],replace=False))
    if list(ids)!=[a['id'] for a in rows]:raise ValueError('TRAIN order differs')
    edge=replay=None
    if 'boundary_policy' in c:
        from multimodal_jev.named_boundary import named_edges,BoundaryReplay
        if c['card_arm']!='rules':raise ValueError('boundary supervision requires the frozen rules menu')
        policy=c['boundary_policy']
        if cards['config']['train_derived']['bank']['sha256']!=policy['bank_sha256']:raise ValueError('bank not used by the actor')
        e=named_edges(policy['bank'],panel['labels'])
        edge=torch.as_tensor(e,device=device)
        if c['arms'][arm].get('boundary_sampling'):
            replay=BoundaryReplay(y[:n],ref[:n],e,policy['sampling'],c['reward'])
    sampler=MenuSampler(panel['labels'],y[:n],groups[:n],ref[:n],c['ema'],replay)
    start=sampler.ema.receipt(c['ema'])
    pid=parent['source_policy_id']
    if rank==0 and checkpoint_identity(parent['model'])[0]!=parent['base_id']:raise ValueError('base identity differs')
    dist.barrier()
    is_linear = parent['source_contract']['branch'].get('kind') == 'linear_marker'
    scope = c.get('train_from_stage1_scope')
    if scope:
        contract = parent['source_contract']
        settings = {(x['rank'], x['alpha']) for x in contract['lora'].values()}
        if (not is_linear or contract['branch']['hidden_size'] != scope['hidden_size']
                or settings != {(scope['lora_rank'], scope['lora_alpha'])}):
            raise ValueError('Stage1 endpoint does not match the Stage2 model profile')
    training_graph = c.get('training_graph')
    spec=dict(model=parent['model'],snapshot=parent['source_policy'],policy_id=pid,contract=parent['source_contract'],
              eval_single_validation=not is_linear and training_graph is None,base_id=parent['base_id'])
    bundle=read_execution_bundle(spec['snapshot'],expected_policy_id=pid,expected_contract=spec['contract'],expected_base_id=spec['base_id'])
    dest=root/(arm+'-finite' if finite else arm);dest.mkdir(exist_ok=True)
    runtime=dest/f'rank-{rank}';runtime.mkdir()
    provider=resolve_provider(spec)
    model,_,backbone,handle=load_native_reference(spec,bundle,runtime,device,training_graph=training_graph)
    processor=provider.processor(bundle['processor'])
    opt=provider.collation(backbone,processor,model)
    inputs_config = get(base/'optimizer-buckets.json',c['buckets_sha'])
    population = {r['id']:r for r in rows}
    projected = 'projected_audio' in inputs_config
    if projected:
        from multimodal_jev.projected_audio_pack import ProjectedAudioPack
        from multimodal_jev.card_training_acoustics import collate_projected, release_frozen_tower
        pin = inputs_config['projected_audio']
        if pin['binding']['base_id'] != parent['base_id'] or 'bucket_training' not in c:
            raise ValueError('projected Stage2 requires a matching base and bucketed worker')
        pack = ProjectedAudioPack(pin, population, opt['audio_token_id'], allow_subset=True)
        release_frozen_tower(model.backbone)
        torch.npu.empty_cache()
    else:
        pack = PackedAcoustics(inputs_config['cache'], population, opt['audio_token_id'], allow_subset=True)
    tiles=[tuple(torch.tensor(cards['catalog'][j][s]) for s in ('prefix','suffix')) for j in cards['arms'][c['card_arm']]]
    cf_tiles={}
    use_cf=c['arms'][arm].get('counterfactual',False)
    if use_cf:
        from multimodal_jev.named_boundary import control_tile,suppression_cost
        bank=policy['bank']['cards']; labels=panel['labels']; cf_cfg=policy['suppression']
        if cf_cfg['cap']!=c['reward']['negative_cap'] or not 0<cf_cfg['weight']<=1:
            raise ValueError('incompatible counterfactual budget')
        for peer,owner in np.argwhere(e):
            name=labels[peer]
            clause=' Distinguish from '+name.replace('_',' ')+': '+bank[name]['membership']
            cf_tiles[peer,owner]=control_tile(processor.tokenizer,tiles[owner],clause)
    def cf_pairs(local):
        # For each directed pair present in this episode, score both negative and true-member audio.
        out=[]
        for start in range(0,len(local),4):
            for pos,other in ((start,start+2),(start+2,start)):
                owner,peer=y[local[pos]],y[local[other]]
                if (peer,owner) in cf_tiles:
                    for j in (pos,pos+1,other,other+1):
                        out.append((j,owner,peer,j in (pos,pos+1)))
        return out
    experiment=policy.get('interventions') if 'boundary_policy' in c else None
    if experiment:
        from multimodal_jev.boundary_interventions import Interventions,paired_cost,pair_summary,edited_select_cost
        edited_select=experiment=='edited-positive-select-v2'
        effects=Interventions(panel['labels'],policy['bank']['cards'],e,processor.tokenizer,tiles,cards['config']['question'],
                              c['reward']['negative_cap'] if edited_select else None)
        cf_cfg=policy['suppression']
        train_pool={j:np.flatnonzero(y[:n]==j) for j in np.unique(y[:n])}
        hold_pool={j:held[y[held]==j] for j in np.unique(y[held])}
    def interventions(local,raw,selection,pool,with_temp):
        all_cases=[]; batches=[]; anchors=[]
        for j,i in enumerate(local):
            cases=effects.cases(int(i),y,selection[j],pool,with_temp)
            for r,o,b,kind,positive in cases:
                # Temporary true-member guards can be outside this batch. Compute their
                # original score at this very checkpoint, never use a stored parent score.
                t=effects.edited(o,b,kind)
                item=pack.read(ids[r])
                batches.append(next(render(item,[t],opt,ids[r],pid)))
                batches[-1]['request_id']+=f':intervention-{len(batches)}'
                if r==i:anchors.append(raw[j,o])
                else:
                    with torch.no_grad():anchors.append(native(list(render(item,[tiles[o]],opt,ids[r],pid)))[0])
            all_cases.extend(cases)
        return all_cases,batches,anchors
    def logits_for(items):
        return torch.cat([native(items[i:i+c['forward_cards']]) for i in range(0,len(items),c['forward_cards'])])
    def pair_values(cases,edits,anchors):
        orig=torch.stack(anchors).sigmoid()
        edited=edits.sigmoid()
        listed=torch.tensor([k=='listed' for _,_,_,k,_ in cases],device=device)
        return torch.where(listed,orig,edited),torch.where(listed,edited,orig)
    params={}
    for name,p in model.named_parameters():
        layer=re.search(r'language_model\.layers\.(\d+)\.',name)
        active=name.startswith('decision_head.projection.') or (layer is not None and int(layer[1])>=len(model.backbone.language_model.layers)-c['layer_count'] and ('.lora_A.' in name or '.lora_B.' in name))
        p.requires_grad_(active)
        if active:params[name]=p
    if len(params)!=2+4*c['layer_count']:raise ValueError('unexpected trainable parameters')
    if scope:
        snapshot = {name: tensor for name, tensor in bundle['tensors'].items()
                    if name != 'decision_token_row'}
        if (not is_linear or c['layer_count'] != len(model.backbone.language_model.layers)
                or params.keys() != snapshot.keys()
                or any(p.shape != snapshot[k].shape or p.dtype != snapshot[k].dtype
                       for k, p in params.items())):
            raise ValueError('Stage2 trainable tensors differ from the declared Stage1 scope')
    master=[torch.nn.Parameter(p.detach().float().clone()) for p in params.values()]
    optimizer=torch.optim.Adam(master,lr=c['lr'])
    def native(batch):
        if projected:
            tensors, pos = collate_projected(batch, policy_id=pid, **opt)
            tensors = {k:v.to(device) for k,v in tensors.items()}
            return model(tensors, pos.to(device), return_logits=True).flatten().float()
        return provider.forward(model,batch,device=device,dtype=torch.bfloat16,policy_id=pid,**opt).flatten().float()
    trace=[]; k=len(tiles)
    formal=c.get('formal')
    bucketed = 'bucket_training' in c
    if bucketed:
        from multimodal_jev.bucket_menu_training import fit_epoch
        trace = fit_epoch(c,arm,rows,ids,y,ref,n,sampler,replay,model,pack,tiles,effects,train_pool,
                          edge,opt,pid,device,params,master,optimizer,rank,world,average,gather,
                          dest,config_sha,render,finite,step_scale=step_scale)
        if step_scale is not None:
            audit_updates(c, trace, step_scale)
        if finite:
            if rank==0:
                commit_json(dest/'finite.json',dict(trace=trace,world=world,config=config_sha,source=source_sha))
            dist.barrier()
            handle.remove();dist.destroy_process_group()
            return
    elif formal:
        order=np.random.default_rng(c['seed']).permutation(n)
        if len(sampler.classes)!=len(set(y[:n])) or c['episodes_per_rank']!=1:raise ValueError('incomplete formal anchor support')
    for step in range(0 if bucketed else c['steps']):
        anchors=None;active=world;scale=1.
        if formal:
            part=order[step*world:(step+1)*world];active=len(part)
            anchors=np.resize(part,world)
            scale=world/active if rank<active else 0.
        roster=sampler.draw(c['seed'],step,c['episodes_per_rank']*world,anchors)
        local=np.split(roster,world)[rank]
        chunks=[]
        for i in local:
            seq=list(render(pack.read(ids[i]),tiles,opt,ids[i],pid))
            chunks.extend(seq[a:a+c['forward_cards']] for a in range(0,k,c['forward_cards']))
        with torch.no_grad():old=torch.cat([native(b) for b in chunks]).reshape(-1,k)
        if step==0 and float(np.abs(old.sigmoid().cpu().numpy()-ref[local]).max())>c['projection_parity']:raise ValueError('native pre-update logits differ')
        z=old.detach().requires_grad_()
        loss,terms=reward_terms(z,torch.tensor(y[local],device=device),c['reward'],c['arms'][arm],edge)
        cf_stats={}
        extra_batches=[]; extra_credit=None
        if experiment and use_cf:
            selection=(old.sigmoid() if edited_select else old).detach().cpu().numpy()
            cases,extra_batches,anchors=interventions(local,z,selection,train_pool,c['arms'][arm]['temporary'])
            if cases:
                with torch.no_grad():extra_raw=torch.cat([native([v]) for v in extra_batches])
                edit=extra_raw.detach().requires_grad_()
                on,off=pair_values(cases,edit,anchors)
                positive=torch.tensor([v[4] for v in cases],device=device)
                # Equal budget per anchor regardless of its number of directed edges.
                weights=[]
                for i,row in enumerate(local):
                    count=len(effects.cases(int(row),y,selection[i],train_pool,c['arms'][arm]['temporary']))
                    weights.extend([1/(len(local)*max(count,1))]*count)
                if edited_select:
                    pc=edited_select_cost(edit,on,off,positive,cf_cfg,c['reward'])
                elif c['arms'][arm]['positive_guard']:
                    pc=paired_cost(on,off,positive,cf_cfg)
                else:
                    pc=torch.where(positive,torch.zeros_like(on),suppression_cost(on,off,positive,cf_cfg))
                paired=(pc*torch.tensor(weights,device=device)).sum()*cf_cfg['weight']
                # Deleted-clause controls are detached in paired_cost; added-clause ON needs backprop.
                extra_credit=torch.autograd.grad(paired,edit,retain_graph=True)[0].detach()
                loss=loss+paired
                cf_stats={'rank0_pairs':len(cases),'rank0_true':int(positive.sum())}
        elif use_cf:
            pairs=cf_pairs(local)
            # The macro denominator is fixed, including episodes with no admitted edge.
            # At most two directions * four recordings per episode.
            if pairs:
                controls=[next(render(pack.read(ids[local[j]]),[cf_tiles[peer,owner]],opt,ids[local[j]],pid))
                          for j,owner,peer,_ in pairs]
                with torch.no_grad():
                    off=torch.cat([native(controls[i:i+c['forward_cards']]) for i in range(0,len(controls),c['forward_cards'])]).sigmoid()
                on=torch.stack([z[j,owner] for j,owner,_,_ in pairs]).sigmoid()
                positive=torch.tensor([v[3] for v in pairs],device=device)
                loss=loss+cf_cfg['weight']*suppression_cost(on,off,positive,cf_cfg).sum()/(2*len(local))
                neg=~positive
                cf_stats=dict(negative=int(neg.sum()),positive=int(positive.sum()),
                              delta=float((off[neg]-on[neg]).detach().sum()),
                              off_sum=float(off[neg].sum()),on_sum=float(on[neg].detach().sum()),
                              true_drop=float((off[positive]-on[positive]).detach().sum()),
                              excess_off=float((off[neg]-cf_cfg['cap']).relu().sum()),
                              excess_on=float((on[neg]-cf_cfg['cap']).detach().relu().sum()),
                              rescued=int(((off[neg]>cf_cfg['cap'])&(on[neg]<=cf_cfg['cap'])).sum()),
                              at_risk=int((off[neg]>cf_cfg['cap']).sum()),
                              new_breaches=int(((off[neg]<=cf_cfg['cap'])&(on[neg]>cf_cfg['cap'])).sum()),
                              true_harm=int((on[positive]<off[positive]-cf_cfg['positive_tolerance']).sum()))
            # Log whole-macro sums, including ranks without a pair.
            keys=('negative','positive','delta','off_sum','on_sum','true_drop','excess_off','excess_on','rescued','at_risk','new_breaches','true_harm')
            totals=torch.tensor([cf_stats.get(k,0) for k in keys],dtype=torch.float64)
            dist.all_reduce(totals);cf_stats=dict(zip(keys,totals.tolist()))
        loss=loss*scale
        if extra_credit is not None:extra_credit=extra_credit*scale
        credit=torch.autograd.grad(loss,z)[0].flatten()
        for p in params.values():p.grad=None
        for b,g in zip(chunks,credit.split([len(b) for b in chunks]),strict=True):native(b).backward(g)
        if extra_credit is not None:
            for v,g in zip(extra_batches,extra_credit.split(1),strict=True):
                if g.any():native([v]).backward(g)
        optimizer.zero_grad()
        prev=[v.detach().clone() for v in master]
        for p,v in zip(params.values(),master,strict=True):
            v.grad=average(p.grad.float()).to(device)
        norm=torch.nn.utils.clip_grad_norm_(master,c['grad_clip'],error_if_nonfinite=True);optimizer.step()
        with torch.no_grad():
            delta=[v-a for v,a in zip(master,prev)]
            for back in range(c['max_backtracks']+1):
                for p,v,a,d in zip(params.values(),master,prev,delta):v.copy_(a+2**(-back)*d);p.copy_(v)
                new=torch.cat([native(b) for b in chunks]).reshape_as(old)
                kl=(torch.nn.functional.softplus(new)-torch.nn.functional.softplus(old)-old.sigmoid()*(new-old)).mean()
                kl=average(kl*scale)
                if -c['projection_parity']<=kl.item()<=c['max_step_kl']:break
            else:raise ValueError('global KL exceeded')
            global_logits=gather(new)
            observed=roster[:active*4] if formal else roster
            sampler.observe(y[observed],global_logits[:len(observed)])
            if replay is not None:replay.refresh(observed,global_logits[:len(observed)])
            mean=average(loss).item()
        trace.append(dict(step=step+1,loss=mean,kl=kl.item(),norm=norm.item(),ema_updates=sampler.ema.updates,
                          roster=roster.tolist(),**({'counterfactual':cf_stats} if use_cf else {})))
        if rank==0:
            if formal and (step+1)%formal['save_every']==0:
                commit_file(dest/f'update-{step+1}.pt',lambda f:torch.save(dict(step=step+1,master=[v.detach().cpu() for v in master],
                    optimizer=optimizer.state_dict(),ema=sampler.ema.state_dict(),replay=replay.p,config=config_sha),f))
            print(arm,step+1,mean,kl.item(),flush=True)
    with torch.no_grad():
        vals=[]; local_pairs=[]
        for i in np.array_split(held,world)[rank]:
            seq=list(render(pack.read(ids[i]),tiles,opt,ids[i],pid))
            raw=logits_for(seq)
            vals.append(raw.sigmoid())
            if experiment:
                # Use frozen Stage1 winners for identical held-out interventions across arms.
                cases,items,anchors=interventions([i],raw[None],[ref[i]],hold_pool,True)
                if cases:
                    on,off=pair_values(cases,torch.cat([native([v]) for v in items]),anchors)
                    for row,a,b in zip(cases,on.cpu().tolist(),off.cpu().tolist(),strict=True):
                        r,o,peer,kind,pos=row
                        local_pairs.append([int(r),int(o),int(peer),kind,pos,a,b])
        if experiment:
            collected=[None]*world
            dist.all_gather_object(collected,local_pairs)
            held_pairs=[v for part in collected for v in part]
        if nodes is None and len(held) % world == 0:
            valid=gather(torch.stack(vals)).numpy()
        else:
            chunks = [None] * world
            dist.all_gather_object(chunks, torch.stack(vals).cpu().numpy() if vals else np.empty((0, k)))
            valid = np.concatenate(chunks)
    state={k:p.detach().cpu().clone() for k,p in params.items()}
    from multimodal_jev.span_request_identity import tensor_identity
    import hashlib
    ident=hashlib.sha256(''.join(tensor_identity(p)['sha256'] for p in state.values()).encode()).hexdigest()
    finish=sampler.ema.receipt(c['ema'])
    done = dict(policy=ident,ema=finish['values_sha256'],rank=rank,world=world,steps=len(trace))
    if step_scale is not None:
        done['formal_optimizer_sha256'] = control_sha
    commit_json(runtime/'done.json', done)
    ranks = [None] * world
    dist.all_gather_object(ranks, done)
    if rank==0:
        if any(v['policy']!=ident or v['ema']!=finish['values_sha256'] for v in ranks):raise ValueError('DP ranks disagree')
        commit_file(dest/'weights.pt',lambda f:torch.save({arm:state},f))
        endpoint = {}
        if nodes is not None:
            from multimodal_jev.context_checkpoint_policy import export_checkpoint_policy
            from multimodal_jev.context_fsdp_export import canonical_execution

            bundle = export_checkpoint_policy(spec['snapshot'], dest/'policy', canonical_execution(state),
                    policy_id=pid, contract=spec['contract'], base_id=spec['base_id'])
            manifest = file_hash(dest/'policy/MANIFEST.json')
            endpoint = dict(policy_id=bundle['policy_id'], policy_manifest_sha256=manifest)
            commit_json(dest/'receipt.json', dict(endpoint=bundle['policy_id'], manifest_sha256=manifest,
                        source_policy_id=pid,
                        passed=True, window='formal', updates=len(trace)))
        commit_json(dest/'fit.json',dict(trace=trace,initial=start,final=finish,ranks=ranks,weights=file_hash(dest/'weights.pt'),
                                         validation=dict(indices=held.tolist(),prob=valid.tolist(),**(dict(pairs=held_pairs,pair_summary=pair_summary(held_pairs,cf_cfg['cap'],cf_cfg['positive_tolerance'])) if experiment else {})),eligible=sampler.classes.tolist(),config=config_sha,source=source_sha,**endpoint))
    handle.remove();dist.destroy_process_group()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm')
    parser.add_argument('--finite', action='store_true')
    parser.add_argument('--work', type=Path, default=Path('/work'))
    parser.add_argument('--inputs', type=Path)
    args = parser.parse_args()
    train(args.work, args.arm, args.finite, inputs=args.inputs)
