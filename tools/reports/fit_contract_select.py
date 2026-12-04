"""Use the finite worker's scorer and optimizer for a distributed contract-only epoch."""
import os
from datetime import timedelta
import math
from pathlib import Path

import torch
import torch.distributed as dist

from multimodal_jev.baseline import file_hash
from multimodal_jev.contract_margin import roster_digest
from multimodal_jev.bucket_menu_training import RecordingScorer
from multimodal_jev.context_checkpoint_policy import export_checkpoint_policy
from multimodal_jev.contract_select_training import epoch_batches, optimizer_step, support_objective
from multimodal_jev.grouped_menu_training import average_gradients
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.contract_partner_sampling import PartnerPool, epoch_view, pack_rows
from tools.reports.build_stage2_contract_select import load, pinned
from tools.reports.card_scoring_benchmark import render
from tools.reports.contract_select_worker import load_trainer


def train(work, arm, finite, *, inputs):
    import torch_npu
    spec_path = inputs/'contract-select.json'
    design = load(spec_path)
    geometry = design['bucket_training']
    cfg = dict(design['trainer'], layout_sha256=geometry['layout_sha256'])
    if design['arm'] != arm:
        raise ValueError('contract-select design and arm differ')
    rank, local, world = (int(os.environ[k]) for k in ('RANK','LOCAL_RANK','WORLD_SIZE'))
    c = load(inputs/'config.json')
    topk = design.get('recording_topk')
    independent = 'paired_design' in design or topk is not None
    allocation = load(inputs/'paired-devices.json') if independent else c
    if world != allocation['width'] or torch.npu.device_count() != int(os.environ['LOCAL_WORLD_SIZE']):
        raise ValueError('contract-select device assignment differs')
    device = torch.device('npu',local)
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    backend = cfg['collective_backend']
    if backend not in ('gloo','hccl'):
        raise ValueError('explicit gloo or hccl backend required')
    margin_cfg = design.get('margin_training')
    weights = (list((topk or margin_cfg)['weights'].values()) if topk or margin_cfg else
               [design['select']['weights'][k] for k in ('positive','negative','consistency')])
    if not all(math.isfinite(v) and (v>=0 if topk and topk.get('mode')=='global_actor_harness' else v>0) for v in weights):
        raise ValueError('positive finite contract weights required')
    dist.init_process_group(backend,timeout=timedelta(seconds=cfg['collective_timeout_seconds']))
    out = work/(arm+'-finite' if finite else arm)
    runtime = out/f'rank-{rank}'
    runtime.mkdir(parents=True)
    try:
        layout,pairs,pack,model,tiles,params,master,optimizer,opt,parent,handle,c = load_trainer(
            cfg, inputs, inputs, runtime, device)
        if not independent and geometry['max_tokens'] != [*layout['bounds'],None]:
            raise ValueError('bucket geometry belongs to a different layout')
        support = pinned(inputs/'support.json',design['sampling']['support_sha256'])
        if any(pack.entries[u][3] != row['audio_sha256'] for u,row in support.items()):
            raise ValueError('source support recording differs from projected bank')
        pool = None if topk or margin_cfg else PartnerPool(support)
        micros = geometry['microbatch_per_rank']
        trace = []
        def sum_tensor(x):
            t = x.detach().to(device if backend=='hccl' else 'cpu',copy=True).contiguous()
            dist.all_reduce(t)
            return t
        def sum_grads(values):
            average_gradients(values,sum_tensor,c['bucket_training']['grouped_menus']['gradient_bucket_bytes'])
        margin_run = None
        if topk is not None:
            from tools.reports.recording_topk_worker import RecordingTopKRun
            margin_run = RecordingTopKRun(inputs,design,pairs,support,pack,model,tiles,opt,parent,device)
        elif margin_cfg:
            from tools.reports.contract_margin_worker import MarginRun
            if 'paired_design' in design:
                from tools.reports.paired_contract_worker import PairedRun
                design['paired_contract'] = load(inputs/'paired-design.json')
                margin_run = PairedRun(inputs,design,pairs,support,pack,model,tiles,opt,parent,device)
            else:
                margin_run = MarginRun(inputs,design,pairs,support,pack,model,tiles,opt,parent,device)
        coverage = []
        for epoch in range(cfg['epochs']):
            if margin_run is not None:
                seen = []
                margin_run.epoch(seed=c['seed'],epoch=epoch,bounds=geometry['max_tokens'][:-1],
                    micros=micros,world=world,rank=rank,limit=design['sampling']['context_limit'],
                    finite=finite,params=params,master=master,optimizer=optimizer,clip=c['grad_clip'],
                    reduce_grads=sum_grads,sum_tensor=sum_tensor,trace=trace,seen=seen)
                if not finite and (len(seen)!=len(pairs) or set(seen)!=pairs.keys()):
                    raise ValueError('margin epoch coverage differs from frozen anchors')
                coverage.append(roster_digest(seen))
                if finite: break
                continue
            episodes,lengths = epoch_view(pairs,pool,pack,tiles,c['seed'],epoch,design['sampling']['context_limit'])
            batches = epoch_batches(lengths,layout['bounds'],micros,world,c['seed']+epoch)
            if finite:
                # Exercise full capacity and an uneven real tail before admitting the epoch.
                full = max((item for item in batches if len(item[1]) == world*micros[item[0]]),
                           key=lambda item:sum(lengths[k] for k in item[1]))
                tail = min((item for item in batches if len(item[1]) % world),key=lambda item:len(item[1]))
                batches = [full,tail]
            for bucket, macro in batches:
                uids = macro[rank::world]
                widths,unique,restore = pack_rows([episodes[k] for k in uids])
                audio = list(dict.fromkeys(r for r,_ in unique))
                audio_i = {k:j for j,k in enumerate(audio)}
                requests = [(audio_i[r],tiles[k]) for r,k in unique]
                scorer = RecordingScorer(model,pack,audio,list(tiles.values()),None,opt,parent['policy_id'],
                    device,max(1,len(requests)),render,recompute=geometry['activation_checkpointing'],
                    compact_inputs=True,exact_length_attention=geometry['exact_length_attention'])
                logits = scorer.sparse(requests).index_select(0,torch.tensor(restore,
                                          device=device,dtype=torch.long))
                pair_count = sum(len(episodes[k][0]) == 2 for k in macro)
                parts, local_loss = support_objective(logits,widths,len(macro),pair_count,weights,
                                                      negative_loss=design['select']['negative_loss'])
                _,norm = optimizer_step(logits,widths,params,master,optimizer,c['grad_clip'],
                    macro_count=len(macro),reduce_sum=sum_grads,objective=local_loss)
                stats = sum_tensor(torch.cat((local_loss.detach().reshape(1),parts.detach()))).tolist()
                trace.append(dict(step=len(trace)+1,bucket=bucket,anchors=len(macro),loss=stats[0],
                                  positive=stats[1],negative=stats[2],consistency=stats[3],
                                  pair_count=pair_count,norm=float(norm)))
                if rank==0:
                    print(arm,trace[-1],flush=True)
                scorer.clear()
                if finite and len(trace) == cfg['finite_updates']:
                    break
            if finite and len(trace) >= cfg['finite_updates']:
                break
        if rank == 0:
            receipt = dict(trace=trace,world=world,backend=backend,layout=cfg['layout_sha256'],config=file_hash(spec_path))
            if margin_run is not None:
                receipt.update(anchor_digests=coverage)
            state = {k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}
            endpoint = export_checkpoint_policy(parent['snapshot'],out/'policy',state,
                policy_id=parent['policy_id'],contract=parent['contract'],base_id=parent['base_id'])
            receipt.update(endpoint=endpoint['policy_id'],source_policy_id=parent['policy_id'],
                           passed=True,window='finite' if finite else 'formal',updates=len(trace),
                           manifest_sha256=file_hash(out/'policy/MANIFEST.json'))
            commit_json(out/('finite.json' if finite else 'receipt.json'),receipt)
        if backend == 'hccl': dist.barrier(device_ids=[local])
        else: dist.barrier()
        handle.remove()
    finally:
        dist.destroy_process_group()
