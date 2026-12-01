"""Exclusive wall time on one training rank; synchronize only in a finite diagnostic."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic
import torch

active = ContextVar('finite_actor_timer', default=None)


class Timer:
    def __init__(self):
        self.stack = []
        self.times = Counter()
        self.calls = Counter()
        self.rows = 0
        self.tokens = 0

    def enter(self, name):
        torch.npu.synchronize()
        now = monotonic()
        if self.stack:
            self.times[self.stack[-1]] += now-self.last
        self.last = now
        self.stack.append(name)
        self.calls[name] += 1

    def leave(self, name):
        torch.npu.synchronize()
        now = monotonic()
        if self.stack.pop() != name:
            raise ValueError('unexpected timing scope: '+name)
        self.times[name] += now-self.last
        self.last = now

    def backward_hook(self, grad):
        self.enter('backward_including_fsdp')
        torch.autograd.Variable._execution_engine.queue_callback(lambda: self.leave('backward_including_fsdp'))
        return grad


@contextmanager
def measured(model, optimizer):
    t = Timer()
    token = active.set(t)
    handles = []
    def module_hooks(module, label):
        handles.append(module.register_forward_pre_hook(lambda *args: t.enter(label)))
        handles.append(module.register_forward_hook(lambda *args: t.leave(label)))
    try:
        for mod, label in [(model.backbone.audio_tower,'audio'),(model.backbone.multi_modal_projector,'audio_projector'),
                           (model.backbone.language_model,'language_forward'),(model.decision_head,'decision_head')]:
            module_hooks(mod, label)
        handles.append(optimizer.register_step_pre_hook(lambda *args: t.enter('adamw')))
        handles.append(optimizer.register_step_post_hook(lambda *args: t.leave('adamw')))
        t.enter('actor_other')
        yield t
        t.leave('actor_other')
    finally:
        for h in handles:
            h.remove()
        active.reset(token)
