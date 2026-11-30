import json
from pathlib import Path

import pytest
import torch

from multimodal_jev.card_contrast import Directions, components, bind_sample_counts
from multimodal_jev.fixed_card_select import edge_counts, pair_cost
from multimodal_jev.select_pair_mining import pair_tails
from multimodal_jev.card_positive_equivalence import PositiveEdges


def test_member_and_pair_credit_only_reaches_evidenced_positives():
    cfg = json.loads(Path('configs/portable/operations/card-stage1-speech-alignment-211.json').read_bytes())
    cfg['contrast_samples']['positive_recordings'] = 3
    bind_sample_counts(cfg)
    obj = dict(cfg['window']['triplet_objective'], positive_select=dict(
        member_weight=.25, consistency_weight=.25, pool={'path':'p','sha256':'s'}))
    directions = Directions.from_objective(obj)
    z = torch.tensor([[0., -2., -2., -2., -2., -2., -2., 2., .5, -1.]], requires_grad=True)
    terms = components(z, directions, torch.ones(1, 10, 2), edge_weights=torch.tensor([[1.,0.,0.]]))
    total, _, _, _, _, brier, consistency = terms[0]
    p = z.sigmoid()[0]
    torch.testing.assert_close(brier, .5 * ((1-p[[0,7,8,9]]).square().mean() + p[1:7].square().mean()))
    torch.testing.assert_close(consistency, (p[0]-p[7]).square())
    grad, = torch.autograd.grad(consistency, z)
    assert grad[0,0] < 0 < grad[0,7] and grad[0,8:].abs().sum() == 0
    idx = PositiveEdges.__new__(PositiveEdges)
    idx.by_anchor = {'a': ('x','z')}
    peers = idx.fill('a', ('x','q','x'), 1)
    assert peers == ('z','x','x') and idx.mask('a', peers) == (True, True, False)


def test_every_positive_slot_matches_oracle_value_and_gradients_under_padding():
    cfg = json.loads(Path('configs/portable/operations/card-stage1-speech-alignment-211.json').read_bytes())
    cfg['contrast_samples']['positive_recordings'] = 3
    bind_sample_counts(cfg)
    select = dict(member_weight=.25, consistency_weight=.25, scope='all_sampled_positives',
                  pool={'path': 'unused', 'sha256': 'unused'})
    d = Directions.from_objective(dict(cfg['window']['triplet_objective'], positive_select=select))
    # Two ranks worth of rows; the final row is DP padding. Repeat one positive
    # slot on the first anchor as can happen with replacement.
    z = torch.tensor([[.2,-1,-2,-1,-1,-3,-1,1.5,1.5,-.7],
                      [1.,-1,-2,-1,-1,-3,-1,.3,2.,-.5],
                      [.1,-1,-2,-1,-1,-3,-1,.1,.1,.1],
                      [4.,-1,-2,-1,-1,-3,-1,-4.,-4.,-4.]], requires_grad=True)
    h = torch.ones(4,10,2)
    per_anchor = components(z, d, h)[:,-1]
    p = z.sigmoid()
    expected = sum((p[i,0]-p[i,j])**2 for i in range(3) for j in (7,8,9))/9
    actual = (per_anchor[:2].sum()+per_anchor[2])/3
    torch.testing.assert_close(actual, expected)
    grad, = torch.autograd.grad(actual,z)
    torch.testing.assert_close(grad, torch.autograd.grad(expected,z)[0])
    assert (grad[:2,7:] != 0).all() and not grad[:,1:7].any() and not grad[3].any()
    assert per_anchor[2] == 0
    with pytest.raises(ValueError, match='equal credit'):
        components(z,d,h,edge_weights=torch.zeros(4,3))


def test_partitioned_edge_gradient_matches_single_update_with_padding_and_empty_rank():
    spec = json.loads(Path('configs/portable/operations/fixed-card-select-view-214.json').read_bytes())['objective']
    def edge(cell, col, rel, y, peer):
        return dict(cell=cell, anchor_reference=[.5], reference=[.4],
                    supervision=[dict(column=col,relation=rel,member=y,partner_member=peer)])
    eq = edge('exact:different',0,'equivalent',1,1)
    boundary = edge('boundary:different',1,'boundary',0,1)
    counts = edge_counts([eq,boundary])
    def item(pairs, real):
        return dict(global_real=2, select_denominators=counts, select_pairs=pairs, real_request=real)
    z = torch.tensor([[.5, .5, -.5, -.5]], requires_grad=True)
    rows = [item([eq,boundary],True), item([eq,boundary],False)]
    costs, parts = pair_cost(z.expand(2,-1),rows,2,spec)
    a,b = z[0,0].sigmoid(),z[0,2].sigmoid()
    c,d = z[0,1].sigmoid(),z[0,3].sigmoid()
    delta=(a-b).square()
    expected=.25*((((1-a)**2+(1-b)**2) + c**2+(1-d)**2)/4 + .5*delta +
                  .5*(delta-.01).relu() + (.3+c-d).relu().square())
    torch.testing.assert_close(costs[0]/2,expected)
    assert costs[1] == 0
    empty,_ = pair_cost(z[:,:2],[item([],True)],2,spec)
    assert empty.item() == 0
    torch.testing.assert_close(torch.autograd.grad((costs.sum()+empty)/2,z)[0],torch.autograd.grad(expected,z)[0])


def test_miner_pairs_must_be_verified_and_both_correct():
    ids = list('abcdef')
    meta={u:dict(label='L',speaker=u,channel='mic',audio_sha256=u) for u in ids}
    def edge(u): return dict(id=u,cell='exact:different',proof='same_words')
    pool=dict(recordings=meta,candidates={a:[edge(b)] for a,b in ('ab','ba','cd','ef')})
    clean={u: dict(intent='L',synthetic=False,audio_sha256=u) for u in ids}
    scores=dict(zip(ids,[[.9,.1],[.55,.4],[.8,.2],[.81,.1],[.8,.2],[.4,.4]]))
    policy=dict(equivalent_cells=['exact:different'],hard_tail_fraction=.5,stable_tail_fraction=.5)
    hard,stable,support=pair_tails(pool,clean,scores,['L','N'],policy)
    assert hard=={'a'} and stable=={'c'} and support['exact:different/L']['unique_pairs']==2
    pool['candidates']['a'][0]['proof']='same_label'
    with pytest.raises(ValueError,match='equivalence'):
        pair_tails(pool,clean,scores,['L','N'],policy)
