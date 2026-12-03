import json
from pathlib import Path

import numpy as np
import pytest
import torch

from multimodal_jev import bucket_menu_training as training
from multimodal_jev.business_credit import edited_deficit, row_deficits, validate
from multimodal_jev.grouped_menu_training import backward_group

CONFIG = json.loads(Path('configs/reviews/214-full-cf-credit.json').read_bytes())
CFG = CONFIG['reward']
EDGE = torch.tensor([[False, True, False], [False]*3, [False]*3])


@pytest.mark.parametrize('picks', [[], [(1, 0, 'listed', 2)],
                                    [(1, 0, 'listed', 2), (2, 0, 'temp', 4)]])
def test_streamed_credit_matches_dense_value_and_gradient(monkeypatch, picks):
    validate(CFG['business_credit'], CFG)
    monkeypatch.setattr(training, 'sampled_rivals', lambda *args: picks)
    y = np.array([0, 0, 1, 1, 2])
    rows = range(4)
    z = torch.tensor([[.7, .76, .82], [.94, .22, .38], [.2, .96, .7],
                      [.66, .71, .35], [.18, .22, .8]], dtype=torch.double).logit().requires_grad_()
    edited = torch.full_like(z, .46).requires_grad_()
    trace = z.new_zeros(6)
    _, loss, count = training.episode_backward(
        rows, y, 3, lambda r, cols: z[r, cols], lambda r, o, *args: edited[r, o],
        None, None, None, CFG, {}, EDGE, {}, .75, trace)
    assert count == len(picks) and trace[-1].item() == bool(picks)

    zz = z.detach().requires_grad_()
    ee = edited.detach().requires_grad_()
    p = zz[:4].sigmoid()
    truth = p[rows, y[:4]]
    q = zz[:4].softmax(1)[rows, y[:4]]
    pos = (1-truth/.9).clamp_min(0)
    wrong = p.masked_fill(torch.eye(3, dtype=torch.bool)[y[:4]], -torch.inf).amax(1)
    neg = (wrong-.6).clamp_min(0)/.4
    named = ((p[:2, 1]-.6).clamp_min(0)/.4 + (.3-truth[:2]+p[:2, 1]).clamp_min(0)/1.3)/2
    neg = torch.cat([.65*neg[:2]+.35*named, neg[2:]])
    # Stronger positive is known on each row pair in this fixture.
    consistency = ((truth[[1, 2]].detach()-truth[[0, 3]])**2).mean()
    parts = [1-q.sqrt().mean(), pos.mean(), neg.mean(), consistency]
    edits = []
    for o, _, kind, r in picks:
        base, change = p[0, o], ee[0, o].sigmoid()
        on, off = (base, change) if kind == 'listed' else (change, base)
        b = off.item()
        target = min(.59, b-min(.01, b/2))
        edits.append(((on-target).relu()/(1-target) + (1-ee[r,o].sigmoid()/.9).relu())/2)
    if edits:
        parts.append(torch.stack(edits).mean())
    weighted = torch.stack(parts)/len(parts)
    expected = weighted.sum()
    (expected*.75).backward()
    torch.testing.assert_close(trace[:len(parts)], weighted.detach())
    torch.testing.assert_close(trace[:-1].sum(), loss)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(z.grad, zz.grad)
    torch.testing.assert_close(edited.grad, ee.grad)


def test_edit_still_learns_above_cap_and_protects_edited_true_member():
    on = torch.tensor([.69, .55, .03, 0.], requires_grad=True)
    off = torch.tensor([.8, .8, .02, 0.], requires_grad=True)
    true = torch.tensor([.92, .72, .93, 1.], requires_grad=True)
    deficit = edited_deficit(on, off, true, CFG, .01)
    assert ((0 <= deficit) & (deficit <= 1)).all()
    deficit.sum().backward()
    assert off.grad is None
    assert (on.grad > 0).tolist() == [True, False, True, False]
    assert (true.grad < 0).tolist() == [False, True, False, False]


def test_choice_for_low_probability_keeps_representable_gradient():
    logits = torch.tensor([-50., 0., -100.], requires_grad=True)
    deficits = row_deficits(logits, 0, CFG, EDGE, .5)
    assert all(torch.isfinite(v) and 0 <= v <= 1 for v in deficits)
    deficits[0].backward()
    assert logits.grad[0] < 0 and logits.grad[1] > 0


def test_grouped_microbatch_preserves_episode_weights_and_gradients(monkeypatch):
    episodes = np.array([[0, 1, 2, 3], [4, 5, 0, 1], [8, 9, 10, 11]])
    gold = np.array([0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2])
    edits = {0: [], 4: [(0, 2, 'listed', 6)],
             8: [(2, 1, 'listed', 10), (0, 1, 'temp', 0)]}

    def picks(_, row, *args):
        return edits[row]

    monkeypatch.setattr(training, 'sampled_rivals', picks)
    monkeypatch.setattr('multimodal_jev.grouped_menu_training.sampled_rivals', picks)
    generator = torch.Generator().manual_seed(216)
    start = torch.randn((12, 3), generator=generator, dtype=torch.double)
    edit_start = torch.randn((12, 3), generator=generator, dtype=torch.double)
    original, edited = start.clone().requires_grad_(), edit_start.clone().requires_grad_()
    trace = original.new_zeros(6)
    reference = [training.episode_backward(
        rows, gold, 3, lambda r, cols: original[r, cols], lambda r, o, *_: edited[r, o],
        None, None, None, CFG, {}, EDGE, {}, 1/len(episodes), trace)
        for rows in episodes]

    candidate, candidate_edit = start.clone().requires_grad_(), edit_start.clone().requires_grad_()

    class Scorer:
        evaluated = []

        def menus(self, requests):
            self.evaluated.append([row for row, _ in requests])
            return torch.stack([candidate[row, columns] for row, columns in requests])

        def edited(self, row, owner, *_):
            return candidate_edit[row, owner]

        def edited_many(self, requests):
            return torch.stack([self.edited(*r) for r in requests]) if requests else candidate_edit.new_empty(0)

    scorer = Scorer()
    # A two-episode microbatch and an unpadded tail share the real macro denominator.
    batches = [backward_group(block, gold, 3, scorer, None, None, [None] * len(block),
                              CFG, EDGE, len(episodes), reuse_recordings=True)
               for block in (episodes[:2], episodes[2:])]
    assert scorer.evaluated == [[0, 1, 2, 3, 4, 5], [8, 9, 10, 11]]
    torch.testing.assert_close(torch.cat([entry[0] for entry in batches]),
                               torch.stack([entry[0] for entry in reference]))
    torch.testing.assert_close(sum(entry[1] for entry in batches),
                               sum(entry[1] for entry in reference)/len(episodes))
    torch.testing.assert_close(sum(entry[3] for entry in batches), trace[:-1])
    assert sum(entry[2] for entry in batches) == 3
    assert sum(entry[4] for entry in batches) == trace[-1].item() == 2
    torch.testing.assert_close(candidate.grad, original.grad)
    torch.testing.assert_close(candidate_edit.grad, edited.grad)
