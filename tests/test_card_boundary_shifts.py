import pytest

from tools.reports.compare_card_boundary_shifts import measure


def test_counts_inbound_rules_before_looking_at_winners():
    labels=['a','b','c','d']
    peers={'a':['b'],'b':[],'c':['a'],'d':[]}
    truth=[{'id':k,'gold':'a'} for k in ('x','y','z')] + [{'id':'w','gold':'d'}]
    old={row['id']:[.9,.1,.1,.1] for row in truth}
    new={row['id']:[.8,.2,.5,.2] for row in truth}
    # All three A recordings remain correct, but C (the wrong card which mentions A)
    # increases by .4; B (mentioned by A) belongs in the other-wrong group.
    obs=measure(labels,truth,old,new,peers)
    assert obs['population']==4 and obs['eligible_recordings']==3 and obs['eligible_classes']==1
    assert obs['recording_average']['mention']['change']==pytest.approx(.4)
    assert obs['recording_average']['other_wrong']['change']==pytest.approx(.1)
    assert obs['recording_average']['difference']==pytest.approx(.3)
    assert obs['class_average']['gold']['change']==pytest.approx(-.1)
