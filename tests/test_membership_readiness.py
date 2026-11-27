import pytest
from tools.reports.membership_readout import decide

BASE = dict(loss=.01, top1=.9, positive_brier=.1, negative_brier=.002, hard_logit_gap=-1.)
BOUNDS = dict(top1_tolerance=.01, positive_brier_tolerance=.01, negative_brier_tolerance=.0002)


def test_global_rescale_alone_cannot_promote_and_more_separation_cannot_hide_bad_probabilities():
    stable = dict(BASE, loss=.009, hard_logit_gap=-.98, top1=.898)
    assert decide(BASE, stable, BOUNDS)['passed']
    same_margin = dict(stable,hard_logit_gap=-1.)
    assert not decide(BASE,same_margin,BOUNDS)['passed']
    assert not decide(BASE,dict(stable, negative_brier=.0023),BOUNDS)['passed']
    assert not decide(BASE,dict(stable, positive_brier=.12),BOUNDS)['passed']
    assert not decide(BASE,dict(stable, loss=.0101),BOUNDS)['passed']
    with pytest.raises(ValueError):
        decide(BASE,stable,dict(BOUNDS,top1_tolerance=-.0001))
