import numpy as np
import pytest

from tools.reports.audit_rule_ordering import describe
from tools.reports.transfer_probe_observation import endpoint_lanes


def test_monotone_recalibration_preserves_order_and_can_destroy_absolute_margin():
    base = np.array([[.91, .7], [.92, .3], [.4, .93], [.92, .91]])
    gold = np.array([0, 0, 1, 1])
    compressed = .95 + .04 * base
    original, changed = [describe(base, p, gold, .9, .3) for p in (base, compressed)]
    for k in ('correct', 'same_audio_gold_above_frozen_rival', 'same_rule_concordance_micro', 'same_rule_concordance_macro'):
        assert original[k] == changed[k]
    assert original['high_and_separated'] == 2 and changed['high_and_separated'] == 0
    # Rule 0: 2 strict wins plus one tie among 4 pairs. Rule 1: 4 wins.
    assert original['same_rule_concordance_micro'] == (2.5+4)/8


def test_new_endpoint_layout_cannot_silently_drop_an_arm_or_use_a_different_fold():
    spec = dict(rounds=[0], arms={'a': {}, 'b': {}}, fold_tasks=[{'arm':'b','fold':0},{'arm':'a','fold':0}])
    assert endpoint_lanes(spec) == [(0, 'b', 'b_0'), (1, 'a', 'a_0')]
    for change in (dict(fold_tasks=spec['fold_tasks'][:1]), dict(rounds=[1]), dict(probe_pairs=[['a', 'b']])):
        with pytest.raises(ValueError):
            endpoint_lanes(dict(spec, **change))


def test_switch_on_frozen_menu_separates_answer_loss_from_router_change():
    from tools.reports.audit_reward_toggle import toggle_contrasts
    # Left accepts IDs 0,1 (both correct); right loses 0 to a tie, accepts 1,2
    # (both correct). System net is zero even though the two components move.
    p = np.array([[.1,.99],[.95,.1],[.8,.1],[.3,.2]])
    q = np.array([[.4,.4],[.95,.1],[.8,.1],[.3,.2]])
    opts = {'control':{'crossed':{'swap':False}},'candidate':{'crossed':{'swap':True}}}
    row, = toggle_contrasts(opts,'crossed.swap',{'control':p,'candidate':q},np.array([1,0,0,0]),
            list('abcd'),list('abcd'),dict(percent=50,draws=16,seed=214,confidence=.95)).values()
    assert row['risk']['system']['delta'] == 0
    assert row['lost'] == row['answer_delta'] == 1 and row['membership_delta'] == -1
    assert row['regressions']['final_gold_tied_winner'] == 1
    assert opts['control']['crossed']['swap'] is False
