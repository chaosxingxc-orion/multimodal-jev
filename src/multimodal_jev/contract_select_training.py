"""One independent sigmoid per (recording, frozen rule), equal credit to both sides."""
import torch


def select_loss(logits, widths):
    if not widths or any(n < 2 for n in widths) or logits.shape != (sum(widths),):
        raise ValueError('expected one positive followed by one or more contract negatives')
    target = [v for n in widths for v in (1., *([0.] * (n-1)))]
    weight = [v for n in widths for v in (.5, *([.5/(n-1)] * (n-1)))]
    p = logits.float().sigmoid()
    return ((p - p.new_tensor(target)).square() * p.new_tensor(weight)).sum() / len(widths)


def optimizer_step(logits, widths, params, master, optimizer, clip, *, macro_count=None, reduce_sum=None):
    optimizer.zero_grad(set_to_none=True)
    for p in params:
        p.grad = None
    if (macro_count is None) != (reduce_sum is None):
        raise ValueError('global anchor denominator and gradient sum must be supplied together')
    loss = select_loss(logits, widths) if widths else master[0].new_zeros(())
    if widths:
        (loss if macro_count is None else loss * (len(widths) / macro_count)).backward()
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
