"""One independent sigmoid per (recording, frozen rule), equal credit to both sides."""
import torch


def select_loss(logits, widths):
    if not widths or any(n < 2 for n in widths) or logits.shape != (sum(widths),):
        raise ValueError('expected one positive followed by one or more contract negatives')
    target = [v for n in widths for v in (1., *([0.] * (n-1)))]
    weight = [v for n in widths for v in (.5, *([.5/(n-1)] * (n-1)))]
    p = logits.float().sigmoid()
    return ((p - p.new_tensor(target)).square() * p.new_tensor(weight)).sum() / len(widths)


def same_card_pairs(labels, identities):
    """Pair distinct recordings once, in shuffled global macro order."""
    if len(labels) != len(identities) or len(set(identities)) != len(identities):
        raise ValueError('expected unique macro recordings')
    pending, pairs = {}, []
    for i, label in enumerate(labels):
        if label in pending:
            pairs.append((pending.pop(label), i))
        else:
            pending[label] = i
    return pairs


def positive_logits(logits, widths):
    from itertools import accumulate
    if logits.shape != (sum(widths),) or any(n < 2 for n in widths):
        raise ValueError('invalid sparse contract layout')
    offsets = list(accumulate([0, *widths]))[:-1]
    return logits.float().index_select(0,torch.tensor(offsets,device=logits.device,dtype=torch.long))


def macro_objective(logits, widths, positions, whole_z, pairs, weights):
    """Local contributions, divided by GLOBAL counts before gradient SUM."""
    import torch.nn.functional as F
    z = positive_logits(logits,widths)
    if len(positions) != len(widths) or not len(whole_z):
        raise ValueError('expected global anchor positions')
    positive = F.softplus(-z).sum() / len(whole_z)
    neg_weights = [v for n in widths for v in (0., *([1./(n-1)]*(n-1)))]
    negative = (logits.float().sigmoid().square()*logits.new_tensor(neg_weights,dtype=torch.float32)).sum()/len(whole_z)
    # One directed KL per disjoint pair. Equal logits have exactly zero gradient.
    peers = {i:j for a,b in pairs for i,j in ((a,b),(b,a))}
    local = [i for i,k in enumerate(positions) if k in peers]
    if local:
        src = torch.tensor(local,dtype=torch.long,device=z.device)
        dst = torch.tensor([peers[positions[i]] for i in local],dtype=torch.long,device=z.device)
        w = z.index_select(0,src)
        v = whole_z.detach().index_select(0,dst)
        t = v.sigmoid()
        kl = t*(F.logsigmoid(v)-F.logsigmoid(w)) + (1-t)*(F.logsigmoid(-v)-F.logsigmoid(-w))
        aux = torch.where(w.detach()<v,kl,0.).sum()/len(pairs)
    else:
        aux = z.new_zeros(())
    parts = torch.stack((positive,negative,aux))
    return parts, (parts*parts.new_tensor(weights)).sum()


def optimizer_step(logits, widths, params, master, optimizer, clip, *, macro_count=None, reduce_sum=None, objective=None):
    optimizer.zero_grad(set_to_none=True)
    for p in params:
        p.grad = None
    if (macro_count is None) != (reduce_sum is None):
        raise ValueError('global anchor denominator and gradient sum must be supplied together')
    if objective is None:
        loss = select_loss(logits, widths) if widths else master[0].new_zeros(())
        value = loss if macro_count is None else loss * (len(widths) / macro_count)
    else:
        value = loss = objective
    if widths:
        value.backward()
    for p, m in zip(params, master, strict=True):
        if widths and p.grad is None:
            raise ValueError('contract select lost a trainable gradient')
        m.grad = p.grad.detach().float() if widths else torch.zeros_like(m)
        p.grad = None
    if reduce_sum is not None:
        reduce_sum(master)
    norm = torch.nn.utils.clip_grad_norm_(master, clip, error_if_nonfinite=True)
    optimizer.step()
    with torch.no_grad():
        for p, m in zip(params, master, strict=True):
            p.copy_(m)
    return loss.detach(), norm


def epoch_batches(lengths, bounds, micros, world, seed):
    """Shuffle complete bucket batches. Keep every real anchor and the final uneven batch."""
    from bisect import bisect_left
    import random
    if (len(micros) != len(bounds)+1 or sorted(set(bounds)) != list(bounds)
            or min(micros) < 1 or world < 1):
        raise ValueError('invalid contract bucket geometry')
    pools = [[] for _ in micros]
    for uid in sorted(lengths):
        pools[bisect_left(bounds, lengths[uid])].append(uid)
    rng = random.Random(seed)
    schedule = []
    for b,pool in enumerate(pools):
        rng.shuffle(pool)
        size = world * micros[b]
        schedule.extend((b,pool[i:i+size]) for i in range(0,len(pool),size))
    rng.shuffle(schedule)
    return schedule


def support_objective(scores, sides, macro_count, pair_count, weights, *, negative_loss):
    """Equal anchor mass per side, even if a source partner is unavailable."""
    import torch.nn.functional as F
    if len(scores) != sum(a+b for a,b in sides) or any(a not in (1,2) or b<1 for a,b in sides):
        raise ValueError('invalid support episode')
    positives, negatives, pairs, pw, nw = [], [], [], [], []
    cursor = 0
    for a,b in sides:
        positives.extend(range(cursor,cursor+a))
        negatives.extend(range(cursor+a,cursor+a+b))
        if a==2:
            pairs.append((cursor,cursor+1))
        pw.extend([1/a]*a)
        nw.extend([1/b]*b)
        cursor += a+b
    z = scores.float()
    take = lambda ix: z.index_select(0,torch.tensor(ix,device=z.device,dtype=torch.long))
    pos = (F.softplus(-take(positives))*z.new_tensor(pw)).sum()/macro_count
    negative_logits = take(negatives)
    if negative_loss == 'mean_contract_negative_probability_squared':
        penalties = negative_logits.sigmoid().square()
    elif negative_loss == 'mean_contract_negative_softplus_logit':
        penalties = F.softplus(negative_logits)
    else:
        raise ValueError(f'unknown contract negative loss: {negative_loss}')
    neg = (penalties*z.new_tensor(nw)).sum()/macro_count
    aux = z.new_zeros(())
    if pairs:
        left,right = (take(ix) for ix in zip(*pairs))
        w,v = torch.minimum(left,right),torch.maximum(left,right).detach()
        t = v.sigmoid()
        aux = (t*(F.logsigmoid(v)-F.logsigmoid(w))+(1-t)*(F.logsigmoid(-v)-F.logsigmoid(-w))).sum()/pair_count
    parts = torch.stack((pos,neg,aux))
    return parts,(parts*parts.new_tensor(weights)).sum()
