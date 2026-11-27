"""Fixed probability targets shared by Bernoulli membership and closed-set competition."""
import math
import torch
from torch.nn import functional as F
from .frozen_probability import reference_logits, transform


def validate(spec):
    if (set(spec) != {'kind','rho','competition_weight','scale','scope'}
            or spec['kind'] != 'shared_membership' or spec['scope'] != 'complete_single_gold'
            or not 0 < spec['rho'] <= 1 or not math.isfinite(spec['competition_weight'])
            or spec['competition_weight'] <= 0):
        raise ValueError('invalid shared membership objective')
    scale = spec['scale']
    if (set(scale) != {'a','b','reference_logit_dtype'} or scale['reference_logit_dtype'] != 'bfloat16'
            or not math.isfinite(scale['a']) or scale['a'] <= 0 or not math.isfinite(scale['b'])):
        raise ValueError('invalid frozen membership coordinates')


def targets(prob, gold, spec):
    validate(spec)
    z = reference_logits(prob, spec['scale'])
    q0 = transform(z, spec['scale']).sigmoid()
    y = F.one_hot(gold, prob.shape[-1])
    return ((1-spec['rho'])*q0 + spec['rho']*y).float()


def losses(logits, u, spec):
    # Finite entropy at exact zero/one; use the same primitive logs on CPU and NPU.
    h = transform(logits.float(), spec['scale'])
    u = u.detach().float()
    lq = F.logsigmoid(h)
    tiny = torch.finfo(u.dtype).tiny
    logu = u.clamp_min(tiny).log()
    member = (u*(logu-lq) + (1-u)*((1-u).clamp_min(tiny).log()-F.logsigmoid(-h))).mean(-1)
    mass = u.sum(-1, keepdim=True)
    # Subtract the target-only entropy; nonnegative, zero when q == u.
    contest = (u*(logu-mass.log()-F.log_softmax(lq, dim=-1))).sum(-1)
    return member, contest


def verify_update(record, step, counts, spec):
    m = record['metrics']
    a, b, total = (m['jev/'+k] for k in ('membership_kl','competition_kl','tpo_loss'))
    if (record['step'] != step or record['real'] != counts[step-1]
            or not all(math.isfinite(v) and v >= -1e-6 for v in (a,b,total))
            or not math.isclose(total, a+spec['competition_weight']*b, rel_tol=1e-5, abs_tol=1e-7)
            or 'jev/calibrated_kl' in m or 'jev/probability_gap' in m):
        raise ValueError('inconsistent shared membership update')
