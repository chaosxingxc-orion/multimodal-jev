"""Strict single-label execution rule shared by TRAIN calibration and evaluation."""
import numpy as np

RULE = "unique_above_strict_v1"


def fit_interval(positive, strongest_wrong, previous):
    """Maximise correctly executable recordings. Ties: previous, then nearest midpoint."""
    p, h = (np.asarray(x, dtype=float) for x in (positive, strongest_wrong))
    if (p.ndim != 1 or not len(p) or p.shape != h.shape or not 0 < previous < 1
            or not np.isfinite([p, h]).all() or min(p.min(), h.min()) < 0 or max(p.max(), h.max()) > 1):
        raise ValueError("finite probability pairs and interior threshold required")
    valid = h < p
    if not valid.any():
        return previous
    left, right = h[valid], p[valid]
    edges = np.unique(np.r_[left, right])
    mids = edges[:-1] + np.diff(edges) / 2
    candidates = np.r_[previous, mids[(mids > edges[:-1]) & (mids < edges[1:])]]
    count = (np.searchsorted(np.sort(left), candidates, side="left")
             - np.searchsorted(np.sort(right), candidates, side="right"))
    best = candidates[count == count.max()]
    return float(best[np.argmin(abs(best - previous))])


def decide(probabilities, threshold):
    """No gold input. -1 means uncertain, including equality on either boundary."""
    p = np.asarray(probabilities, dtype=float)
    if (p.ndim != 2 or p.shape[1] < 2 or not 0 < threshold < 1
            or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any()):
        raise ValueError("full menu of finite probabilities required")
    runner_up = np.partition(p, -2, axis=1)[:, -2]
    return np.where((p.max(1) > threshold) & (runner_up < threshold), p.argmax(1), -1)


def fit_utility(first, second, hit, previous, wrong_cost):
    """Maximise C - wrong_cost * W over attainable strict thresholds; deferring is neutral."""
    first, second = (np.asarray(x, dtype=float) for x in (first, second))
    hit = np.asarray(hit)
    if (first.ndim != 1 or not len(first) or first.shape != second.shape or hit.shape != first.shape
            or hit.dtype != bool or not np.isfinite([first, second]).all() or np.any(first > 1)
            or np.any(second < 0) or np.any(first < second) or not 0 < previous < 1
            or not np.isfinite(wrong_cost) or wrong_cost <= 0):
        raise ValueError('invalid ordered scores or execution utility')
    # Equal top scores never execute, even at an endpoint. Include interior endpoints:
    # unlike an unsigned objective, rejecting both touching intervals can be optimal.
    edges = np.unique(np.r_[0., second, first, 1.])
    mids = edges[:-1] + np.diff(edges)/2
    ts = np.unique(np.r_[previous, edges[1:-1], mids[(mids>edges[:-1]) & (mids<edges[1:])]])
    def counts(mask):
        valid = mask & (second < first)
        return (np.searchsorted(np.sort(second[valid]), ts, side='left')
                - np.searchsorted(np.sort(first[valid]), ts, side='right'))
    c, w = counts(hit), counts(~hit)
    utility = c - wrong_cost * w
    best = np.flatnonzero(utility == utility.max())
    # Prefer fewer errors on exact utility ties, then proximity to the declared anchor.
    best = best[w[best] == w[best].min()]
    return float(ts[best[np.argmin(abs(ts[best]-previous))]])
