"""Use the finite worker's scorer and optimizer for a distributed contract-only epoch."""
import os
from pathlib import Path

import torch
import torch.distributed as dist

from multimodal_jev.baseline import file_hash
from multimodal_jev.bucket_menu_training import RecordingScorer
from multimodal_jev.context_checkpoint_policy import export_checkpoint_policy
from multimodal_jev.contract_select_training import epoch_batches, optimizer_step
from multimodal_jev.grouped_menu_training import average_gradients
from multimodal_jev.local_checkpoint import commit_json
from tools.reports.build_stage2_contract_select import load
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
    if world != c['width'] or torch.npu.device_count() != int(os.environ['LOCAL_WORLD_SIZE']):
        raise ValueError('contract-select device assignment differs')
    device = torch.device('npu',local)
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    dist.init_process_group('gloo')
    out = work/(arm+'-finite' if finite else arm)
    runtime = out/f'rank-{rank}'
    runtime.mkdir(parents=True)
    try:
        layout,pairs,pack,model,tiles,params,master,optimizer,opt,parent,handle,c = load_trainer(
            cfg, inputs, inputs, runtime, device)
        if geometry['max_tokens'] != [*layout['bounds'],None]:
            raise ValueError('bucket geometry belongs to a different layout')
        micros = geometry['microbatch_per_rank']
        trace = []
        def sum_tensor(x):
            t = x.detach().cpu().clone()
            dist.all_reduce(t)
            return t
        def sum_grads(values):
            average_gradients(values,sum_tensor,c['bucket_training']['grouped_menus']['gradient_bucket_bytes'])
        for epoch in range(cfg['epochs']):
            batches = epoch_batches(layout['lengths'],layout['bounds'],micros,world,c['seed']+epoch)
            for bucket, macro in batches:
                uids = macro[rank::world]
                cols = [[pairs[k]['positive'],*pairs[k]['negative']] for k in uids]
                requests = [(i,tiles[k]) for i,labels in enumerate(cols) for k in labels]
                scorer = RecordingScorer(model,pack,uids,list(tiles.values()),None,opt,parent['policy_id'],
                    device,max(1,len(requests)),render,recompute=geometry['activation_checkpointing'],
                    compact_inputs=True,exact_length_attention=geometry['exact_length_attention'])
                loss,norm = optimizer_step(scorer.sparse(requests),list(map(len,cols)),params,master,optimizer,
                    c['grad_clip'],macro_count=len(macro),reduce_sum=sum_grads)
                value = float(sum_tensor(loss*len(uids)) / len(macro))
                trace.append(dict(step=len(trace)+1,bucket=bucket,anchors=len(macro),loss=value,norm=float(norm)))
                if rank==0:
                    print(arm,trace[-1],flush=True)
                scorer.clear()
                if finite and len(trace) == cfg['finite_updates']:
                    break
            if finite and len(trace) >= cfg['finite_updates']:
                break
        if rank == 0:
            receipt = dict(trace=trace,world=world,layout=cfg['layout_sha256'],config=file_hash(spec_path))
            if not finite:
                state = {k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}
                endpoint = export_checkpoint_policy(parent['snapshot'],out/'policy',state,
                    policy_id=parent['policy_id'],contract=parent['contract'],base_id=parent['base_id'])
                receipt.update(endpoint=endpoint['policy_id'],source_policy_id=parent['policy_id'])
            commit_json(out/('finite.json' if finite else 'receipt.json'),receipt)
        dist.barrier()
        handle.remove()
    finally:
        dist.destroy_process_group()
