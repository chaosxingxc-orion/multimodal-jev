"""Isolated attribution pass. Device events measure current-stream elapsed time, not kernel busy time."""
from collections import defaultdict
from contextlib import ExitStack, contextmanager
import copy
import time

import torch


def locations(model):
    base = model.backbone
    tower = base.audio_tower
    yield 'audio.encoder', tower
    yield 'audio.projector', base.multi_modal_projector
    for name in ('conv2d1', 'conv2d2', 'conv2d3', 'conv_out'):
        yield 'audio.' + name, getattr(tower, name)
    for i, layer in enumerate(tower.layers):
        yield f'audio.layer.{i}', layer
    for i, layer in enumerate(base.language_model.layers):
        for name in ('self_attn', 'mlp', 'input_layernorm', 'post_attention_layernorm'):
            yield f'language.layer.{i}.{name}', getattr(layer, name)
    yield 'decision.head', model.decision_head


def measure(model, function):
    intervals = defaultdict(list)
    pending = {}
    def event():
        ev = torch.npu.Event(enable_timing=True)
        ev.record()
        return ev
    from multimodal_jev.card_attention_groups import observe_regions
    @contextmanager
    def observe(key):
        start, host = event(), time.perf_counter()
        try:
            yield
        finally:
            intervals[key].append((start, event(), time.perf_counter()-host))

    with ExitStack() as stack:
        stack.enter_context(observe_regions(observe))
        for name, module in locations(model):
            def pre(m, args, key=name):
                pending[key] = (event(), time.perf_counter())
            def post(m, args, result, key=name):
                start, host = pending.pop(key)
                intervals[key].append((start, event(), time.perf_counter()-host))
            stack.callback(module.register_forward_pre_hook(pre).remove)
            stack.callback(module.register_forward_hook(post).remove)
        torch.npu.synchronize()
        tick = time.perf_counter()
        logits = function()
        host_submit = time.perf_counter() - tick
        # Include the actual probability transform and host-visible result.
        prob = logits.sigmoid().float().flatten().cpu()
        z = logits.float().flatten().cpu()
        torch.npu.synchronize()
        wall = time.perf_counter()-tick
    if pending or not intervals:
        raise ValueError('empty or unbalanced device events')
    ops = {name:dict(calls=len(rows), stream_ms=sum(a.elapsed_time(b) for a,b,_ in rows),
                     host_ms=sum(t for _,_,t in rows)*1000) for name,rows in intervals.items()}
    return z, prob, dict(host_submit_ms=host_submit*1000, instrumented_host_visible_ms=wall*1000, locations=ops)


@torch.inference_mode()
def profile(scorer, model, device, provider, policy, group, modes):
    from multimodal_jev.context_audio_collate import forward_context_audio_batch
    # Exact same per-request collation and forward function as the actor on rendered
    # cards. No FSDP or update here; this is deliberately not a distributed parity claim.
    single = [forward_context_audio_batch(model,[item],device=device,dtype=torch.bfloat16,
              policy_id=policy,**scorer.collate).detach() for item in group]
    ref_z = torch.cat(single)
    ref_p = ref_z.sigmoid().float().flatten().cpu()
    ref_z = ref_z.float().flatten().cpu()
    results = {}
    for mode in modes:
        local = copy.copy(scorer)
        local.mode = mode
        forward = local.evaluation_forward(model,device,provider,policy)
        def run():
            return forward(group)
        warm = run().float().flatten().cpu()
        z,p,stats = measure(model,run)
        if not torch.equal(warm,z):
            raise ValueError('instrumentation changed model results')
        stats.update(logit_differences=int((z != ref_z).sum()), probability_differences=int((p != ref_p).sum()),
                     max_abs_logit=float((z-ref_z).abs().max()))
        results[mode]=stats
    return dict(reference='actor forward function; eval mode, single pair, unwrapped', pairs=len(group), modes=results)
