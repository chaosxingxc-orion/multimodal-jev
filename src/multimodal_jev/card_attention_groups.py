"""Scope length grouping to the diagnostic language attention, not its projections."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import lru_cache

import torch
from torch.nn import functional as F

_ACTIVE = ContextVar("single_card_attention_lengths", default=None)


_OBSERVER = ContextVar("single_card_operator_observer", default=None)


@contextmanager
def observe_regions(callback):
    token = _OBSERVER.set(callback)
    try:
        yield
    finally:
        _OBSERVER.reset(token)


def region(name):
    observer = _OBSERVER.get()
    return observer(name) if observer is not None else nullcontext()


@contextmanager
def by_length(*, indexed=False):
    token = _ACTIVE.set((indexed, {}))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def active():
    return _ACTIVE.get() is not None


@lru_cache(maxsize=16)
def causal_mask(device):
    # An inference call may populate the cache before an autograd-enabled actor
    # sees it. Backward kernels are allowed to save this non-trainable mask.
    with torch.inference_mode(False):
        return torch.ones((2048, 2048), device=device, dtype=torch.bool).triu(1)


def grouped(q, k, v, lengths, scaling, kernel):
    # Same TND geometry as the equal-length reference. All linear, norm and
    # MLP work continues to use the full batch; restore the original row order.
    indexed, cache = _ACTIVE.get()
    if indexed:
        # Reuse only integer row maps within this forward; never cache activations.
        key = (tuple(lengths), q.device)
        if key not in cache:
            buckets = {}
            for i, width in enumerate(lengths):
                buckets.setdefault(width, []).append(i)
            cache[key] = [(width, torch.tensor(rows, device=q.device, dtype=torch.long),
                           torch.arange(len(rows)+1, dtype=torch.int32)*width)
                          for width, rows in buckets.items()]
        result = q.new_zeros((q.shape[0], q.shape[2], q.shape[1], q.shape[3]))
        for width, rows, cu in cache[key]:
            with region('attention.gather_qkv'):
                packed = [t[:, :, :width].index_select(0, rows).transpose(1, 2)
                      .reshape(-1, t.shape[1], t.shape[3]).contiguous() for t in (q,k,v)]
            with region('attention.tnd'):
                out = kernel(*packed, cu, cu, max_seqlen_q=width, max_seqlen_k=width,
                         dropout_p=0., softmax_scale=scaling, causal=True)
            # Full rows have unique destinations, no accumulation/reordering of sums.
            with region('attention.restore'):
                result[:, :width].index_copy_(0, rows, out.reshape(-1,width,q.shape[1],q.shape[3]))
        return result
    by_width = {}
    for index, width in enumerate(lengths):
        by_width.setdefault(width, []).append(index)
    outputs = [None] * len(lengths)
    for width, rows in by_width.items():
        with region('attention.gather_qkv'):
            packed = [torch.cat([t[i, :, :width].transpose(0, 1) for i in rows])
                  for t in (q, k, v)]
        cu = torch.arange(len(rows) + 1, dtype=torch.int32) * width
        with region('attention.tnd'):
            out = kernel(*packed, cu, cu, max_seqlen_q=width, max_seqlen_k=width,
                         dropout_p=0., softmax_scale=scaling, causal=True)
        with region('attention.restore'):
            for i, part in zip(rows, out.split(width), strict=True):
                outputs[i] = F.pad(part, (0, 0, 0, 0, 0, q.shape[2] - width))
    return torch.stack(outputs)
