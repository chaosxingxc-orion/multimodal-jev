"""Decision scores for four observed cells of a reciprocal audio/specification pair."""
import torch
import torch.nn.functional as F


def endpoint_logits(z, gold, pairs):
    i, j = pairs.T
    a, b = gold[i], gold[j]
    aa, ab, ba, bb = z[i, a], z[i, b], z[j, a], z[j, b]
    return torch.stack((aa, bb, aa, bb), dim=1), torch.stack((ab, ba, ba, ab), dim=1)


def pair_cost(z, gold, pairs, mode, temperature):
    pos, neg = endpoint_logits(z, gold, pairs)
    if mode == 'independent':
        return (F.softplus(-pos) + F.softplus(neg)).mean() / 2
    edge_loss = F.softplus(neg - pos)
    return ((edge_loss / temperature).logsumexp(1) - z.new_tensor(edge_loss.shape[1]).log()).mean() * temperature


def decision_loss(z, gold, selected, threshold_logit, pairs, equiv, spec, cfg):
    truth = F.one_hot(gold, z.shape[1]).to(z.dtype)
    loss = F.binary_cross_entropy_with_logits(z, truth)
    if spec['choice']:
        lp = F.logsigmoid(z)
        loss = loss + cfg['choice_weight'] * (lp.logsumexp(1) - lp.gather(1, gold[:, None]).flatten()).mean()
    if spec['operating']:
        work_logits = (z.gather(1, selected) - threshold_logit) / cfg['work_temperature']
        loss = loss + cfg['work_weight'] * F.binary_cross_entropy_with_logits(work_logits, truth.gather(1, selected))
    if spec['operating'] and spec.get('equiv',True):
        p = z.sigmoid()
        costs = [(p[i,c]-p[j,c]).square().mean() for i,j,c in (t.T for t in equiv)]
        loss = loss + cfg['equiv_weight'] * torch.stack(costs).mean()
    if spec['pair']:
        loss = loss + cfg['pair_weight'] * pair_cost(z, gold, pairs, spec['pair'], cfg['edge_temperature'])
    return loss
