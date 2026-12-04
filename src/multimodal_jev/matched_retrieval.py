"""Negative-label retrieval from sufficient statistics of true-card/audio pairs."""
import numpy as np


def ranks(values):
    return 1 + np.argsort(np.argsort(-values, kind='stable', axis=-1), kind='stable', axis=-1)


class MatchedRetrieval:
    def __init__(self, sums, counts, *, decay, centered, reference_counts=None):
        sums, counts = np.asarray(sums, dtype=np.float64), np.asarray(counts)
        if (sums.ndim != 2 or counts.shape != sums.shape[:1] or counts.dtype.kind not in 'iu'
                or (counts <= 0).any() or not np.isfinite(sums).all()
                or not 0 <= decay < 1 or not isinstance(centered, bool)):
            raise ValueError('need bound positive pairs for every class')
        self.values = sums / counts[:, None]
        self.decay, self.centered = decay, centered
        if reference_counts is not None:
            reference_counts = np.asarray(reference_counts, dtype=np.float64)
            if reference_counts.shape != counts.shape or not np.isfinite(reference_counts).all() or (reference_counts<=0).any():
                raise ValueError('invalid class reference mass')
        self.reference_counts = reference_counts
        self.refresh()

    def refresh(self):
        v = self.values
        if self.centered:
            v = v - v.mean(axis=0)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        if not np.isfinite(norm).all() or (norm == 0).any():
            raise ValueError('degenerate positive class prototype')
        unit = v / norm
        self.similarity = unit @ unit.T
        np.fill_diagonal(self.similarity, -np.inf)

    def update(self, sums, counts):
        sums, counts = np.asarray(sums), np.asarray(counts)
        if (sums.shape != self.values.shape or counts.shape != sums.shape[:1] or counts.dtype.kind not in 'iu'
                or (counts < 0).any() or not np.isfinite(sums).all() or (sums[counts == 0] != 0).any()):
            raise ValueError('invalid global matched-pair statistics')
        mask = counts > 0
        if mask.any():
            retention = self.decay if self.reference_counts is None else (
                self.decay ** (counts[mask,None]/self.reference_counts[mask,None]))
            self.values[mask] += (1-retention)*(sums[mask]/counts[mask,None] - self.values[mask])
            self.refresh()


def wrong_ranks(scores, gold):
    values = np.array(scores, dtype=np.float64, copy=True)
    np.put_along_axis(values, np.asarray(gold)[..., None], -np.inf, axis=-1)
    return ranks(values)


def class_log_prior(counts, n, strength):
    """Stage1 empirical Top-3 entry prior, distinct from the positive-pair EMA."""
    prior = (counts.sum(0)+1) / (n.sum()+counts.shape[1]/3)
    return np.log((counts + strength*prior) / (n[:,None] + strength))


def proposal_score(instance_ranks, similarity, prior, weights):
    w = np.asarray(weights)
    if w.shape != (3,) or not np.isfinite(w).all() or (w < 0).any() or not w.any():
        raise ValueError('need nonnegative instance/prototype/entry-prior coefficients')
    return -w[0]*np.log(instance_ranks) - w[1]*np.log(ranks(similarity)) + w[2]*prior
