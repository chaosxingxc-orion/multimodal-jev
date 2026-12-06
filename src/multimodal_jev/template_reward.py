"""Paired binary action utilities. Reference and untreated arms are not gradient targets."""
import torch
import torch.nn.functional as F


def threshold_loss(edited, base_correct, ref_correct, positive, margin, slack):
    h = torch.maximum(base_correct.detach(), ref_correct.detach())
    room = 1 - margin - h
    target = torch.where(room > 0, h + margin + (room / 2).clamp(max=slack), h)
    return F.relu(target.log() - F.logsigmoid(edited if positive else -edited))


def interval_kl(edited, base, radius):
    p = edited.detach().sigmoid()
    center = base.detach().sigmoid()
    c = p.clamp(min=(center-radius).clamp_min(0), max=(center+radius).clamp_max(1))
    # xlogy(0,0)=0; no logit(0) or logit(1) at saturation.
    kl = c*F.softplus(-edited)+(1-c)*F.softplus(edited)+torch.xlogy(c,c)+torch.xlogy(1-c,1-c)
    return torch.where(c != p, kl.clamp_min(0), 0.)


def paired_terms(base_a, base_b, edit_a, edit_b, neutral_a, neutral_b, ref_a, ref_b, *, few, cfg):
    """Matching rows describe the exact same (A,a,b); refs are acceptance probabilities."""
    # Resolve sub-percentage probability differences in at least FP32.
    if cfg.get('confusion_mode') == 'joint_top_k':
        base_a,base_b,edit_a,edit_b,neutral_a,neutral_b = (
            v.float() if v.dtype in (torch.bfloat16,torch.float16) else v
            for v in (base_a,base_b,edit_a,edit_b,neutral_a,neutral_b))
    ua, ub = base_a.detach().sigmoid(), base_b.detach().sigmoid()
    va, vb = edit_a.sigmoid(), edit_b.sigmoid()
    m = cfg['margin']
    if few:
        q0, qref, q1 = ua, ref_a, va
        target = threshold_loss(edit_a,q0,qref,True,m,cfg['strict_slack'])
        safe = F.relu(torch.maximum(1-ub,1-ref_b.detach()).log()-F.logsigmoid(-edit_b))
        protected = vb <= ub
    else:
        q0, qref, q1 = 1-ub, 1-ref_b, 1-vb
        target = threshold_loss(edit_b,q0,qref,False,m,cfg['strict_slack'])
        safe = interval_kl(edit_a,base_a,cfg['protection_inner'])
        protected = (va-ua).abs() < cfg['protection_outer']
    neutral = sum(F.relu((z.sigmoid()-u).abs()-cfg['neutral_radius']).square()
                  for z,u in ((neutral_a,ua),(neutral_b,ub))) / 2
    hit = q1-q0 > m
    return (target,neutral,safe), (hit,protected,hit & protected,q0 < 1-m,qref < 1-m)
