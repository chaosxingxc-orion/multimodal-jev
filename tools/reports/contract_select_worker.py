"""Train real source contract pairs from the frozen Stage1 endpoint, or time a finite lane."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.bucket_menu_training import RecordingScorer
from multimodal_jev.card_training_acoustics import release_frozen_tower
from multimodal_jev.context_policy_artifacts import read_execution_bundle
from multimodal_jev.contract_select_training import optimizer_step, support_objective
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.model_provider import resolve_provider
from multimodal_jev.projected_audio_pack import ProjectedAudioPack
from tools.reports.build_stage2_contract_select import load, pinned
from tools.reports.card_scoring_benchmark import render
from tools.reports.context_transfer_macro_parity import load_native_reference


def load_trainer(task, entry, data, output, device):
    layout = pinned(data/'layout.json', task['layout_sha256'])
    pairs = pinned(data/'pairs.json', layout['pairs_sha256'])
    c = pinned(entry/'config.json', layout['config_sha256'])
    torch.set_num_threads(c['threads'])
    torch.manual_seed(c['seed'])
    torch.npu.manual_seed_all(c['seed'])
    base = entry/'frozen'
    parent = pinned(base/'parent.json', c['parent_sha'])
    pid = parent['source_policy_id']
    if pid != layout['stage1']:
        raise ValueError('rules mined on a different endpoint')
    spec = dict(model=parent['model'],snapshot=parent['source_policy'],policy_id=pid,
                contract=parent['source_contract'],base_id=parent['base_id'])
    bundle = read_execution_bundle(spec['snapshot'],expected_policy_id=pid,
                                   expected_contract=spec['contract'],expected_base_id=spec['base_id'])
    model, _, backbone, handle = load_native_reference(spec,bundle,output,device,training_graph=c['training_graph'])
    provider = resolve_provider(spec)
    opt = provider.collation(backbone,provider.processor(bundle['processor']),model)
    pin = pinned(base/'optimizer-buckets.json', c['buckets_sha'])['projected_audio']
    panel = pinned(entry/'panel.json', c['panel_sha'])
    population = {r['id']:r for r in panel['rows'][:panel['hold_offset']]}
    if pin['sha256'] != layout['projected_sha256'] or pin['binding']['base_id'] != spec['base_id']:
        raise ValueError('incompatible projected feature bank')
    pack = ProjectedAudioPack(pin,population,opt['audio_token_id'],allow_subset=True)
    release_frozen_tower(model.backbone)
    expected = dict(bundle['tensors'])
    del expected['decision_token_row']
    params = []
    for k,p in model.named_parameters():
        p.requires_grad_(k in expected)
        if p.requires_grad:
            t = expected.pop(k)
            if t.shape != p.shape or t.dtype != p.dtype:
                raise ValueError('endpoint and trainable tensor scopes differ')
            params.append(p)
    if expected or not params:
        raise ValueError('incomplete trainable scope')
    master = [torch.nn.Parameter(p.detach().float().clone()) for p in params]
    optimizer = torch.optim.Adam(master,lr=c['lr'] * task['lr_scale'])
    tiles = {k: tuple(torch.tensor(t) for t in pair) for k,pair in layout['tiles'].items()}
    return layout, pairs, pack, model, tiles, params, master, optimizer, opt, spec, handle, c


def run(task, entry, data, output):
    import torch_npu
    device = torch.device('npu', 0)
    if torch.npu.device_count() != 1:
        raise ValueError('one isolated NPU required')
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    (layout, pairs, pack, model, tiles, params, master, optimizer, opt, spec, handle, c
     ) = load_trainer(task, entry, data, output, device)
    pid = spec['policy_id']
    keys = list(tiles)
    micro, bucket = task['micro'], task['bucket']
    from multimodal_jev.contract_partner_sampling import PartnerPool, epoch_view, pack_rows
    support = pinned(data/'support.json',task['support_sha256'])
    if any(pack.entries[u][3] != row['audio_sha256'] for u,row in support.items()):
        raise ValueError('source support differs from feature bank')
    episodes,lengths = epoch_view(pairs,PartnerPool(support),pack,tiles,c['seed'],0,task['context_limit'])
    pool = sorted(k for k in pairs if np.searchsorted(layout['bounds'],lengths[k]) == bucket)
    rng = np.random.default_rng([task['seed'],bucket])
    rng.shuffle(pool)
    exposure = task['measured_anchors_per_bucket']
    if exposure % micro or exposure < 2*micro or exposure + micro > len(pool):
        raise ValueError('incomparable probe exposure')
    # Include the longest real member among the measured anchors for every micro.
    hardest = max(pool, key=lengths.__getitem__)
    j = pool.index(hardest)
    pool[0],pool[j] = pool[j],pool[0]
    ids = pool[:exposure+micro]
    audio = list(dict.fromkeys(u for uid in ids for side in episodes[uid] for u,k in side))
    ix = {u:i for i,u in enumerate(audio)}
    bank = [pack.read(uid) for uid in audio]
    def block(group):
        sides, unique, restore = pack_rows([episodes[ids[j]] for j in group])
        return sides,[(ix[u],tiles[k]) for u,k in unique],torch.tensor(restore,device=device,dtype=torch.long)
    max_rows = max(len(block(range(i,i+micro))[1]) for i in range(0,len(ids),micro))
    scorer = RecordingScorer(model,pack,audio,list(tiles.values()),None,opt,pid,device,max_rows,render,
                recording_source=lambda i:(bank[i],bank[i]['projected_audio']),
                recompute=task['activation_checkpointing'], compact_inputs=True, exact_length_attention=True)
    with torch.no_grad():
        sides, requests, restore = block(range(micro))
        picked = scorer.sparse(requests).index_select(0,restore)
        witness = sum(episodes[ids[0]],[])
        references = {u:scorer.menus([(ix[u],list(range(len(keys))))])[0] for u in dict.fromkeys(u for u,k in witness)}
        ref = torch.stack([references[u][keys.index(k)] for u,k in witness])
        delta = float((picked[:len(ref)].sigmoid()-ref.sigmoid()).abs().max())
    parity_ok = delta <= task['parity_atol']
    commit_json(output/'parity.json',dict(max_probability_error=delta,passed=parity_ok))
    torch.npu.empty_cache()
    trace = []
    groups = [range(exposure,exposure+micro)] * task['warmup_updates'] + [
        range(i,i+micro) for i in range(0,exposure,micro)]
    for step, group in enumerate(groups):
        widths,requests,restore = block(group)
        scorer.clear()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        started = time.monotonic()
        prev_pad = scorer.padded_tokens
        scores = scorer.sparse(requests).index_select(0,restore)
        weights = [task['objective_weights'][k] for k in ('positive','negative','consistency')]
        _,objective = support_objective(scores,widths,len(group),sum(a==2 for a,b in widths),weights,
                                        negative_loss=task['negative_loss'])
        loss, norm = optimizer_step(scores,widths,params,master,optimizer,c['grad_clip'],objective=objective)
        torch.npu.synchronize()
        duration = time.monotonic() - started
        actual = sum(bank[j]['input_ids'].numel()+len(pre)+len(post) for j,(pre,post) in requests)
        trace.append(dict(loss=float(loss),norm=float(norm),seconds=duration,anchors=len(group),pairs=len(requests),
                          padded_tokens=scorer.padded_tokens-prev_pad,real_tokens=actual,
                          peak_allocated=int(torch.npu.max_memory_allocated()),peak_reserved=int(torch.npu.max_memory_reserved())))
        print('update',step+1,trace[-1],flush=True)
    measured = trace[task['warmup_updates']:]
    commit_json(output/'result.json',dict(task=task,trace=trace,parity=delta,passed=parity_ok,
                sample_sha256=hashlib.sha256(json.dumps(ids[:exposure]).encode()).hexdigest(),
                anchors_per_second=exposure/sum(r['seconds'] for r in measured),
                population=len(pool),epoch_bucket_counts=np.bincount(np.searchsorted(layout['bounds'],list(lengths.values())),minlength=len(layout['bounds'])+1).tolist(),epoch_max_tokens=max(lengths.values()),max_sample_tokens=max(lengths[u] for u in ids)))
    handle.remove()


if __name__ == '__main__':
    import sys
    task, entry, data, output = map(Path,sys.argv[1:])
    run(load(task),entry,data,output)
