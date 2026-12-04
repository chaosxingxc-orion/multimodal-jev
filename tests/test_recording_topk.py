import json
from pathlib import Path

import numpy as np
import pytest
import torch

from multimodal_jev.recording_topk import audit_counts, batch_objective, COUNTERS, nominate, validate


DESIGN = Path('configs/experiments/jev-216-stage2-recording-topk-v1.json')
CFG = json.loads(DESIGN.read_bytes())['recording_topk']


class SparseOnly:
    def __init__(self, logits):
        self.logits = logits
        self.calls = []
        self.scored_rows = 0

    def sparse(self, requests):
        self.scored_rows += len(requests)
        self.calls.append((torch.is_grad_enabled(), requests))
        return torch.stack([self.logits[i, j] for i, j in requests])


@pytest.mark.parametrize('k', [1, 3])
def test_shortlist_gradients_and_receipt(k):
    cfg = dict(CFG, candidate_width=4, top_k=k)
    gold = [0, 2]
    prior = np.array([[1., .6, .7, .8, .1, .6, .5], [.1, .9, 1., .9, .8, .7, .7]])
    candidates = nominate(prior, gold, cfg)
    assert candidates.tolist() == [[1, 2, 3, 5], [1, 3, 4, 5]]
    logits = torch.tensor([[0., 1., 6., 2., 9., 2., 0.], [0., 3., 0., 2., 2., 7., 9.]], requires_grad=True)
    scorer = SparseOnly(logits)
    parts, loss, counts = batch_objective(scorer, range(7), gold, candidates, cfg, 2)
    loss.backward()
    winners = [[2, 3, 5][:k], [5, 1, 3][:k]]
    assert [mode for mode, _ in scorer.calls] == [False, True]
    assert scorer.calls[1][1] == [(i, c) for i in range(2) for c in [gold[i], *winners[i]]]
    for i in range(2):
        assert logits.grad[i, gold[i]] < 0
        assert (logits.grad[i] > 0).nonzero().flatten().tolist() == sorted(winners[i])
        mask = [j for j in range(7) if j not in [*winners[i], gold[i]]]
        assert torch.count_nonzero(logits.grad[i, mask]) == 0
    p = logits.sigmoid().detach()
    expected = torch.stack([1-p[i,gold[i]]*(1-p[i,winners[i]]).mean() for i in range(2)]).mean()
    torch.testing.assert_close(parts[2], expected)
    row = dict(anchors=2, top_k=k, candidate_width=4, **dict(zip(COUNTERS, counts)))
    audit_counts(row,cfg)
    with pytest.raises(ValueError):
        audit_counts(dict(row, loss_pairs=2*k), cfg)
    shards = [batch_objective(SparseOnly(logits[i:i+1]), range(7), gold[i:i+1], candidates[i:i+1], cfg, 2)[1] for i in range(2)]
    torch.testing.assert_close(sum(shards),loss)


@pytest.mark.parametrize(('width','k'), [(9,0),(9,10),(67,3),(3,True)])
def test_invalid_budget(width,k):
    with pytest.raises(ValueError):
        validate(dict(CFG,candidate_width=width,top_k=k),68)


def test_historical_shortlist_operation_remains_reproducible():
    op = json.loads(Path('configs/portable/operations/jev-216-stage2-recording-topk-v1.json').read_bytes())
    assert Path(op['contract_select']['design']) == DESIGN
    assert CFG['top_k'] == 3 and CFG['candidate_width'] == 9
