import copy

import pytest

from multimodal_jev.evaluation_blocks import content_key
from multimodal_jev.probe_transfer_shards import assemble, enabled_arms, partition


def test_source_gate_requires_choice_routing_and_separation():
    base = dict(accepted=95, queries=100, errors=7, correct=92, confident_and_separated=31,
                confident_errors=2, hard_false=5)
    good = dict(base, errors=5, confident_and_separated=32)
    audit = dict(shared_baseline=dict(minimum_fewer_errors=2), probability_candidates=['good'],
                 results={'baseline':[base], 'good':[good], 'inflated':[dict(good, hard_false=6)]})
    assert enabled_arms(audit, 'probability_candidates') == ['good']
    audit['probability_candidates'].append('inflated')
    with pytest.raises(ValueError):
        enabled_arms(audit, 'probability_candidates')


def test_four_devices_preserve_input_blocks_and_reject_wrong_parts():
    ids = list('abcdefghijklmnopqrs')
    plan = dict(shards_per_endpoint=4, arms={'arm':dict(key='arm_0', sha256='weights', lane=7)},
                panels={'test':dict(ids=ids, labels=['A','B'],reference='base',block_width=3)})
    pid = content_key(['base','weights','arm_0'])
    parts=[]
    for shard in range(4):
        rows = [uid for _, chunk in partition(ids,3,shard,4) for uid in chunk]
        parts.append(dict(plan=content_key(plan),arm='arm',shard=shard,panels={
            'test':dict(policy_id=pid,labels=['A','B'],ids=rows,prob=[[i,i] for i in rows])}))
    expected=assemble(plan,'arm',parts)['panels']['test']
    assert expected['ids']==ids and expected['prob']==[[i,i] for i in ids]
    with pytest.raises(ValueError):
        assemble(plan,'arm',parts[:-1])
    for field in ('ids','policy_id'):
        invalid=copy.deepcopy(parts)
        invalid[0]['panels']['test'][field]=invalid[0]['panels']['test'][field][::-1]
        with pytest.raises(ValueError):
            assemble(plan,'arm',invalid)
