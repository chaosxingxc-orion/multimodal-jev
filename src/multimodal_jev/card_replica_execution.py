"""Replicated BF16 actor with FP32 optimizer masters and Gloo DP reduction."""
import torch
from torch import nn


class CardReplicas(nn.Module):
    def __init__(self, actor, dist, world, bucket_bytes):
        super().__init__()
        if type(bucket_bytes) is not int or bucket_bytes < 1:
            raise ValueError('positive gradient bucket byte budget required')
        self.actor = actor
        self.dist = dist
        self.world = world
        self.live = {name: p for name, p in actor.named_parameters() if p.requires_grad}
        if not self.live or any(p.dtype != torch.bfloat16 for p in self.live.values()):
            raise ValueError('replicated actor requires BF16 execution parameters')
        self.masters = {name: nn.Parameter(p.detach().float()) for name, p in self.live.items()}
        self.buckets = []
        bucket, size = [], 0
        for name, p in self.masters.items():
            if bucket and size + p.numel() * 4 > bucket_bytes:
                self.buckets.append(bucket)
                bucket, size = [], 0
            bucket.append(name)
            size += p.numel() * 4
        if bucket:
            self.buckets.append(bucket)

    def forward(self, *args, **kwargs):
        return self.actor(*args, **kwargs)

    def clear_execution_gradients(self):
        for p in self.live.values():
            p.grad = None

    @torch.no_grad()
    def clip_grad_norm_(self, limit):
        for bucket in self.buckets:
            params = [self.live[name] for name in bucket]
            if any(p.grad is None for p in params):
                raise ValueError('replicated trainable tensor has no gradient')
            flat = torch.cat([p.grad.detach().flatten().float() for p in params])
            if self.world > 1:
                cpu = flat.cpu()
                self.dist.all_reduce(cpu)
                flat = cpu.div_(self.world).to(flat.device)
            for name, value in zip(bucket, flat.split([p.numel() for p in params]), strict=True):
                self.masters[name].grad = value.view_as(self.masters[name])
        return nn.utils.clip_grad_norm_(list(self.masters.values()), limit, error_if_nonfinite=True)

    @torch.no_grad()
    def publish(self):
        for name, parameter in self.live.items():
            parameter.copy_(self.masters[name])


def sum_tensor(value, dist):
    """Reduce NPU data through CPU only when the active process group is Gloo."""
    if dist.get_backend() == 'gloo' and value.device.type != 'cpu':
        cpu = value.cpu()
        dist.all_reduce(cpu)
        value.copy_(cpu)
    else:
        dist.all_reduce(value)
    return value
