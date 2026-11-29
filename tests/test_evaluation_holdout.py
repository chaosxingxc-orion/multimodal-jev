from pathlib import Path

import pytest

from multimodal_jev.evaluation_holdout import selected
from tools.reports.build_transfer_holdouts import cards, groupsplit, write


def test_witness_compiler_rejects_extra_test_text_before_any_statistics():
    with pytest.raises(ValueError, match='exactly TRAIN'):
        cards({}, {'train': (), 'test': ()}, ['train'], [], {})


def test_transitive_groups_and_test_integrity(tmp_path):
    rows = [dict(id=k, stratum='s', keys=[('k',v) for v in keys])
            for k,keys in zip('abcdefgh', ('x','xy','y','z','u','v','w','q'))]
    splits,_ = groupsplit(rows,42,.4)
    assert any(set('abc') <= set(ids) for ids in splits.values())
    assert not set(splits['train']) & set(splits['test'])
    pin = dict(path=tmp_path/'test',sha256=write(tmp_path/'test',splits['test']))
    assert {r['id'] for r in selected(rows,pin,key=lambda r:r['id'])} == set(splits['test'])
    with pytest.raises(ValueError,match='outside'):
        selected([],pin,key=lambda r:r['id'])
    with pytest.raises(ValueError,match='duplicates'):
        selected(rows+rows,pin,key=lambda r:r['id'])
    Path(pin['path']).write_text('[]')
    with pytest.raises(ValueError,match='digest'):
        selected(rows,pin,key=lambda r:r['id'])
