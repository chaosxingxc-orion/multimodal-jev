import numpy as np
import pytest

from tools.reports.audit_equivalent_rule_pairs import pair_metrics


def test_same_choice_can_mask_two_false_accepts_without_probability_drift():
    p = np.array([[.99, .95], [.98, .95], [.97, .2]])
    y = np.zeros(3, dtype=int)
    groups = np.array(['same'] * 3)
    pairs = np.array([[0, 1, 1], [0, 2, 1]])
    audit = pair_metrics(p, y, groups, pairs, False, .8, .9)
    assert audit['both_choice_correct'] == 2
    assert (audit['both_select_wrong'], audit['select_disagrees'], audit['both_select_correct']) == (1, 1, 0)
    assert audit['weak_truth_probability_p10'] == pytest.approx(.05)
    with pytest.raises(ValueError):
        pair_metrics(p, y, groups, pairs, True, .8, .9)


def test_probabilities_compared_to_exact_operating_point():
    p = np.array([[.875, .125], [.875, .125]], dtype=np.float32)
    audit = pair_metrics(p, np.array([0, 0]), np.array(['a', 'a']), np.array([[0, 1, 0]]),
                         True, np.nextafter(.875, 1.), .9)
    assert audit['both_select_wrong'] == 1
