import numpy as np

from multimodal_jev.equal_coverage import evaluate


def test_tied_partial_group_and_answer_routing_cancellation():
    # At 75%, A admits a,b,c and C admits a,c,d. Fixing answers removes
    # one error by routing, but the answers themselves added one on A.
    ids = ['d', 'b', 'a', 'c']
    groups = ['x', 'y', 'y', 'y']
    scores = np.array([[.3, .7, .7, .7], [.6, .4, .8, .6]])
    errors = np.array([[0, 0, 1, 0], [0, 1, 1, 0]], dtype=bool)
    opts = dict(percent=75, draws=30, seed=12, confidence=.95)
    result = evaluate(ids, groups, scores, errors, **opts)
    assert result == evaluate(ids, groups, scores, errors, explicit=True, **opts)
    assert result['errors'] == [1, 2, 1]
    assert result['differences']['ranking']['delta'] == -1/3
    # b and d now tie for the third slot; ascending ID keeps b.
    scores[1, 0] = scores[1, 1]
    tied = evaluate(ids, groups, scores, errors, **opts)
    assert tied['cutoffs'][1]['tied_accepted'] == 1
    assert tied['exchanges_each_way'] == 0
