"""Paired fixed-quota routing from frozen endpoint scores; no model dependency."""
import hashlib

import numpy as np


def prefix_counts(order, weight, k):
    """Count copies accepted in sorted order; the boundary ID may be partly taken."""
    counts = weight[order]
    return np.minimum(counts, np.maximum(0, k - (counts.cumsum() - counts)))


def evaluate(ids, groups, scores, errors, *, percent, draws, seed, confidence, explicit=False):
    """errors and scores have two rows: reference, candidate. All deltas are risks."""
    ids = np.asarray(ids)
    n = len(ids)
    group_names, group = np.unique(groups, return_inverse=True)
    g = len(group_names)
    if (not n or len(set(ids)) != n or len(group) != n or scores.shape != (2, n)
            or errors.shape != scores.shape or not 0 < percent <= 100 or not 0 < confidence < 1):
        raise ValueError('Invalid paired routing panel')
    orders = [np.lexsort((ids, -p)) for p in scores]
    if any(not np.array_equal(o, np.lexsort((ids, -p**2))) for o, p in zip(orders, scores)):
        raise ValueError('Strictly increasing transform changed the order')

    def counts(weight, k):
        if not k:
            raise ValueError('Empty acceptance set')
        if explicit:
            # Independent audit: expand all copies and sort the actual draws again.
            copies = np.repeat(np.arange(n), weight)
            a, c = (copies[np.lexsort((np.arange(len(copies)), ids[copies], -p[copies]))[:k]]
                    for p in scores)
            totals = [errors[0, a].sum(), errors[1, a].sum(), errors[1, c].sum()]
        else:
            wa, wc = [prefix_counts(order, weight, k) for order in orders]
            a, c = orders
            totals = [wa @ errors[0, a], wa @ errors[1, a], wc @ errors[1, c]]
        ref, fixed, cand = map(int, totals)
        return [ref, fixed, cand, k]

    def deltas(row):
        ref, fixed, cand, k = row
        return np.array([cand-fixed, cand-ref, fixed-ref]) / k

    unit = np.ones(n, dtype=np.int64)
    if deltas(counts(unit, n))[0] != 0:
        raise ValueError('Routing differs at full coverage')
    k = n*percent//100
    point = counts(unit, k)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        weight = np.bincount(rng.integers(g, size=g), minlength=g)[group]
        samples.append(counts(weight, int(weight.sum())*percent//100))
    distribution = np.stack([deltas(row) for row in samples])
    if not np.allclose(distribution[:, 0]+distribution[:, 2], distribution[:, 1], atol=1e-15, rtol=0):
        raise ValueError('Paired decomposition failed')
    tail = (1-confidence)/2
    intervals = np.quantile(distribution, [tail, 1-tail], axis=0).T
    return dict(population=n, accepted=k, groups=g, errors=point[:3],
                exchanges_each_way=k-len(set(orders[0][:k]) & set(orders[1][:k])),
                cutoffs=[dict(score=float(p[o[k-1]]), tied=int((p == p[o[k-1]]).sum()),
                              tied_accepted=int((p[o[:k]] == p[o[k-1]]).sum()))
                         for p, o in zip(scores, orders)],
                differences={key: dict(delta=float(d), ci=ci.tolist()) for key, d, ci in
                             zip(('ranking', 'system', 'answer'), deltas(point), intervals)},
                net_fewer_per_10000=(point[0]-point[2])*10000/n,
                bootstrap_counts_sha256=hashlib.sha256(np.asarray(samples, dtype='<i8').tobytes()).hexdigest())
