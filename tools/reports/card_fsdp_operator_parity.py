"""Two-rank pre-update actor forward versus both inference candidates, no optimizer."""
import json
import os
from pathlib import Path
import subprocess
import sys

from multimodal_jev.local_checkpoint import commit_json


def launch(spec, bindings):
    root = Path(spec['output'])
    root.mkdir()
    args = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone', '--nnodes=1',
            '--nproc-per-node', str(len(spec['devices'])), '--max-restarts=0', '-m',
            __spec__.name, str(bindings)]
    subprocess.run(args, check=True)
    ranks = [json.loads((root/f'rank-{i}.json').read_bytes()) for i in range(len(spec['devices']))]
    if len(ranks) != 2 or any(r != ranks[0] for r in ranks):
        raise ValueError('actor reference or candidate differs across ranks')
    result = dict(world_size=len(ranks), optimizer_steps=0, observations=ranks[0],
                  scope='frozen eval inputs replayed in BF16 two-rank training wrapper; no update')
    result['passed'] = all(all(s[k] == 0 for k in ('candidate_logit_differences','candidate_probability_differences',
                                                       'actor_mixed_logit_differences','actor_mixed_probability_differences'))
                           for r in ranks[0] for s in r['parity'].values())
    if spec['actor_probe'].get('aligned_actor'):
        result['aligned_actor_passed'] = all(
            all(row[field] == 0 for field in ('logit_differences', 'probability_differences',
                                              'singleton_logit_differences', 'singleton_probability_differences'))
            for observation in ranks[0] for row in observation['aligned_actor'].values())
    commit_json(Path(spec['result_path']), result)
    return result


def rank_main(spec):
    import torch
    import torch_npu
    import torch.distributed as dist
    from multimodal_jev import evaluation_blocks as blocks
    from multimodal_jev.context_audio_collate import forward_context_audio_batch
    from multimodal_jev.context_policy_artifacts import read_execution_bundle
    from multimodal_jev.model_provider import resolve_provider
    from tools.reports.evaluate_single_cards import SingleCardScorer
    from tools.reports.evaluate_tpo_endpoints import endpoint_config, load, policy_sources, read_parent
    from tools.reports.context_transfer_macro_parity import load_native_reference
    from tools.reports.stage2_view_actor import wrap_actor
    from itertools import islice
    from datetime import timedelta

    rank = int(os.environ['LOCAL_RANK'])
    assert int(os.environ['WORLD_SIZE']) == len(spec['devices']) == 2
    if sorted(int(p.name[7:]) for p in Path('/dev').glob('davinci[0-9]*')) != sorted(spec['devices']):
        raise ValueError('unexpected mounted device set')
    torch.npu.set_device(rank)
    device = torch.device('npu', rank)
    torch.set_num_threads(2)
    torch.manual_seed(317)
    torch.npu.manual_seed_all(317)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group('hccl', timeout=timedelta(seconds=spec['actor_probe']['timeout_seconds']))
    try:
        root = Path(spec['output']) / f'replay-{rank}'
        root.mkdir()
        manifest = blocks.checked_plan(spec['queue']['root'],spec['queue']['namespace'])
        plan = manifest['plan']
        arm = spec['actor_probe']['arm']
        chosen = [b for b in plan['blocks'] if b['arm']==arm]
        if len(chosen) != 1 or len({b['dataset'] for b in chosen}) != 1:
            raise ValueError('expected one original block per endpoint')
        block, = chosen
        dataset=block['dataset']
        parent=read_parent(spec)
        c=endpoint_config(spec,parent,spec['endpoints'][dataset])
        path,pid=policy_sources(spec,c,[arm])[arm]
        if plan['policies'][arm] != pid:
            raise ValueError('policy differs from plan')
        c.update(snapshot=path,policy_id=pid)
        bundle=read_execution_bundle(path,expected_policy_id=pid,expected_contract=c['contract'],expected_base_id=c['base_id'])
        provider=resolve_provider(c)
        provider.initialize_actor_runtime()
        model,_,base,handle=load_native_reference(c,bundle,root,device)
        processor=provider.processor(bundle['processor'])
        collate=provider.collation(base,processor,model)
        assets,candidates,encode,requests=load(c,include_requests=True,expected_cache=plan['inputs'][dataset])
        assets={item['id']:item for item in assets}
        scorer=SingleCardScorer(spec['single_card'],processor,candidates,collate,requests=requests)
        rows=((assets[uid],encode(assets[uid])[0]) for uid in block['ids'])
        groups=list(islice(scorer.groups(pid,rows,{}),spec['actor_probe']['batches']))
        if len(groups)!=spec['actor_probe']['batches']:
            raise ValueError('insufficient batches')
        observations=[]
        with torch.no_grad():
            predictions=[]
            for group in groups:
                arms={}
                for mode in spec['actor_probe']['modes']:
                    scorer.mode=mode
                    z=scorer.evaluation_forward(model,device,provider,pid)(group).detach()
                    arms[mode]=(z.float().cpu(),z.sigmoid().float().cpu())
                predictions.append(arms)
            wrapped,optimizer,types=wrap_actor(model,device,{},build_optimizer=False)
            assert optimizer is None
            wrapped.eval()
            for group,pred in zip(groups,predictions,strict=True):
                def actor(items):
                    return forward_context_audio_batch(wrapped,items,device=device,dtype=torch.bfloat16,policy_id=pid,**collate)
                # Separate canonical unit geometry from shape effects in a training batch.
                singleton=torch.cat([actor(group[i:i+1]) for i in range(len(group))])
                mixed=actor(group)
                z,p=singleton.float().cpu(),singleton.sigmoid().float().cpu()
                parity={}
                for name,(other,prob) in pred.items():
                    parity[name]=dict(candidate_logit_differences=int((other!=z).sum()),
                        candidate_probability_differences=int((prob!=p).sum()),
                        max_abs_logit=float((other-z).abs().max()),
                        actor_mixed_logit_differences=int((other!=mixed.float().cpu()).sum()),
                        actor_mixed_probability_differences=int((prob!=mixed.sigmoid().float().cpu()).sum()))
                extra = {}
                if spec['actor_probe'].get('aligned_actor'):
                    from multimodal_jev.card_attention_groups import by_length
                    from multimodal_jev.context_audio_collate import collate_context_audio
                    inputs, markers = collate_context_audio(group, policy_id=pid, **collate)
                    inputs = {k:v.to(device=device, dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
                              for k,v in inputs.items()}
                    markers = markers.to(device)
                    corrected = {}
                    # Execute the actor itself with its original audio path and
                    # all FSDP hooks. Change only the text attention batching.
                    for mode,(other,prob) in pred.items():
                        if mode not in ('reuse_audio_attention', 'reuse_audio_indexed'):
                            raise ValueError('aligned actor grouping unknown')
                        with by_length(indexed=mode == 'reuse_audio_indexed'):
                            result = wrapped(inputs, markers, return_logits=True, return_marker=arm=='stage1')
                        if arm=='stage1':
                            result, representation = result
                            if (representation.shape[:2] != markers.shape
                                    or not torch.isfinite(representation).all()):
                                raise ValueError('invalid actor marker output')
                        aligned_z = result.float().cpu()
                        aligned_p = result.sigmoid().float().cpu()
                        if aligned_z.shape != other.shape or not torch.isfinite(aligned_z).all():
                            raise ValueError('aligned actor returned invalid logits')
                        corrected[mode] = dict(logit_differences=int((other != aligned_z).sum()),
                            probability_differences=int((prob != aligned_p).sum()),
                            singleton_logit_differences=int((aligned_z != z).sum()),
                            singleton_probability_differences=int((aligned_p != p).sum()),
                            max_abs_logit=float((other-aligned_z).abs().max()))
                    extra = dict(aligned_actor=corrected)
                observations.append(dict(**extra,policy=pid,arm=arm,block=block['key'],ids=[i['request_id'] for i in group],
                    execution_dtype=sorted(set(types.values())),parity=parity))
        if not types or set(types.values())!={'bfloat16'}:
            raise ValueError('missing BF16 actor execution evidence')
        commit_json(Path(spec['output'])/f'rank-{rank}.json',observations)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    rank_main(json.loads(Path(sys.argv[1]).read_bytes())['macros']['NATIVE_SEAL_CONTAINER_CONFIG'])
