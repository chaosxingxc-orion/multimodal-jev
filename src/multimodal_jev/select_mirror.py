"""Single Bernoulli mirror update for full-menu members and sampled same-card partners."""
from collections import Counter
import math
import torch
import torch.nn.functional as F


def relation(s):
    if s['relation'] == 'boundary':
        return 'boundary'
    if s['relation'] == 'equivalent':
        return 'positive' if s['member'] else 'negative'
    return None


def counts(pairs):
    return dict(Counter(k for pair in pairs for s in pair['supervision'] if (k := relation(s))))


def validate(c):
    if (set(c) != {'beta','step_limit','member_share','pair_shares','minimum_edges'}
            or not 0 < c['member_share'] < 1 or not 0 < c['beta'] < math.inf
            or not 0 < c['step_limit'] < math.inf or type(c['minimum_edges']) != int
            or c['minimum_edges'] < 1 or set(c['pair_shares']) != {'positive','negative','boundary'}
            or not all(0 < w < 1 for w in c['pair_shares'].values())
            or not math.isclose(sum(c['pair_shares'].values()),1.)):
        raise ValueError('invalid Select mirror configuration')


def objective(logits, items, n, c):
    z = logits.float()
    b = len(items)
    if z.shape[0] != b or n < 2:
        raise ValueError('invalid full card menu')
    with torch.no_grad():
        p = z.detach().sigmoid()
        share = c['member_share']
        truth = F.one_hot(torch.tensor([x['gold'] for x in items],device=z.device),n).float()
        error = p[:,:n]-truth
        mass = torch.zeros_like(p)
        grad = torch.zeros_like(p)
        mass[:,:n] = share/n
        grad[:,:n] = 2*share/n*error
        terms = {'member_brier':error.square().mean(1)}
        rows = []
        for item in items:
            row = []
            for pair in item['select_pairs']:
                for s in pair['supervision']:
                    k = relation(s)
                    w = ((1-share)*c['pair_shares'][k]*item['global_real']
                         / max(item['business_counts'][k], c['minimum_edges'])) if k and item['real_request'] else 0.
                    row.append((s['column'],s['member'],s['partner_member'],w,int(k=='boundary')))
            rows.append(row)
        width = max(map(len,rows))
        if z.shape[1] != n+width:
            raise ValueError('partner logits do not match declared edges')
        terms['pair_risk'] = z.new_zeros(b)
        if width:
            col,y,other,w,boundary=z.new_tensor([v+[(0,)*5]*(width-len(v)) for v in rows]).unbind(-1)
            col=col.long()
            a=p[:,:n].gather(1,col)
            other_p=p[:,n:]
            # Both equivalent endpoints have the same truth; send all pair credit to the weaker one.
            weak_a=torch.where(y.bool(),a<=other_p,a>=other_p)
            aw=w*torch.where(boundary.bool(),0.5,weak_a.float())
            bw=w*torch.where(boundary.bool(),0.5,(~weak_a).float())
            ae=torch.where(boundary.bool(),a-y,a-other_p)
            be=torch.where(boundary.bool(),other_p-other,other_p-a)
            mass[:,:n].scatter_add_(1,col,aw)
            grad[:,:n].scatter_add_(1,col,2*aw*ae)
            mass[:,n:]=bw
            grad[:,n:]=2*bw*be
            terms['pair_risk']=(aw*ae.square()+bw*be.square()).sum(1)
        delta=(-grad/(mass.clamp_min(1e-20)*c['beta'])).clamp(-c['step_limit'],c['step_limit'])
        target=z.detach()+delta
        q=target.sigmoid()
    # KL(Ber(q)||Ber(p)); both log-probabilities are stable in float32.
    kl=q*(F.logsigmoid(target)-F.logsigmoid(z))+(1-q)*(F.logsigmoid(-target)-F.logsigmoid(-z))
    value=(mass*kl).sum(1)
    return value,dict(terms,select_mirror_kl=value)


def verify(row, step, real):
    m=row['metrics']
    if (row['step']!=step or row['real']!=real or not all(math.isfinite(x) for x in m.values())
            or m['actor/grad_norm']<=0 or not 0<m['jev/member_brier']<=1.00001
            or m['jev/pair_risk']<0 or not m['jev/select_mirror_kl']>0
            or not math.isclose(m['jev/select_mirror_kl'],m['jev/tpo_loss'],rel_tol=1e-6,abs_tol=1e-10)
            or any(k in m for k in ('jev/probability_gap','jev/select_cost','jev/reward_projection_kl'))):
        raise ValueError('Select-only objective or macro denominator differs')
