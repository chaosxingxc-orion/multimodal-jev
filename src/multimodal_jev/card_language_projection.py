"""Scoped BF16 inference alternative; the acoustic stack and task head are untouched."""
from contextlib import contextmanager
from types import MethodType

import torch
from torch.nn import functional as F


def leaves(model):
    if model.training or not torch.is_inference_mode_enabled():
        raise ValueError('evaluation-only projection')
    modules = [(name, m) for name, m in model.backbone.language_model.named_modules()
               if type(m) is torch.nn.Linear]
    if not modules or any(m.weight.dtype != torch.bfloat16 for _, m in modules):
        raise ValueError('BF16 language projections required')
    return modules


def dense(module, x):
    # Keep the separate bias rounding of the fixed-tile operation. The PEFT
    # wrapper still performs its original base, adapter and scaling operations.
    out = F.linear(x, module.weight)
    return out if module.bias is None else out + module.bias


@contextmanager
def dense_language(model):
    saved = []
    try:
        for _, module in leaves(model):
            saved.append((module, vars(module).get('forward')))
            module.forward = MethodType(dense, module)
        yield
    finally:
        for module, original in reversed(saved):
            if original is None:
                del module.forward
            else:
                module.forward = original


@torch.inference_mode()
def profile_group(model, group, forward, device):
    """Time the disjoint linear leaves on one real untimed forward."""
    from collections import defaultdict
    events, handles = [], []
    def begin(module, args):
        start = torch.npu.Event(enable_timing=True)
        start.record()
        events.append([module, tuple(args[0].shape), start, None])
    def end(module, args, result):
        if events[-1][0] is not module or events[-1][3] is not None:
            raise ValueError('expected nonoverlapping language linear leaves')
        stop = torch.npu.Event(enable_timing=True)
        stop.record()
        events[-1][3] = stop
    try:
        for _, module in leaves(model):
            handles.extend((module.register_forward_pre_hook(begin), module.register_forward_hook(end)))
        logits = forward(group).float().cpu()
        torch.npu.synchronize(device)
    finally:
        for handle in handles:
            handle.remove()
    totals = defaultdict(float)
    for module, shape, start, stop in events:
        batch, length = (1, shape[0]) if len(shape) == 2 else shape[:2]
        # Fixed-shape control uses 128 rows per tile, eight tiles per bmm.
        calls = (batch * ((length + 127) // 128) + 7) // 8
        totals['linear_calls'] += 1
        totals['real_rows'] += batch * length
        totals['control_bmm_calls'] += calls
        totals['control_tiled_rows'] += calls * 1024
        totals['linear_stream_ms'] += start.elapsed_time(stop)
    if not totals:
        raise ValueError('no language projections measured')
    return dict(totals), logits
