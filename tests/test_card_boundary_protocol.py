import json
from pathlib import Path

import numpy as np
import pytest
import torch

from multimodal_jev import single_card_forward as cards
from multimodal_jev.baseline import file_hash
from multimodal_jev.context_decision_contract import ApplicabilityQuestion, render_prefix_context_request
from tools.reports import evaluate_single_cards as evaluate
from tools.reports.card_stage1_window import verify_pack_inputs
from tools.reports.score_probability_panels import boundary_metrics
from tools.reports.tpo_evaluation_blocks import card_input_identity, verify_card_inputs

TEMPLATE = Path('configs/experiments/single-card-semantic-boundary-v1.json')
LABELS = ['query', 'set', 'other']
RULES = [dict(labels=['query', 'set'], rule='Check an existing alarm or request a new one.')]


def test_native_scorer_uses_same_local_boundary_as_training_and_can_omit_it(tmp_path, monkeypatch):
    cfg = json.loads(TEMPLATE.read_bytes())
    pin = tmp_path/'cards.json'
    pin.write_text(json.dumps(dict(config=cfg)))
    captured = []
    def encode(_processor, req, _witness, **enc):
        captured.append(render_prefix_context_request(req))
        return {'input_ids': torch.tensor([[1,2,3]])}, torch.tensor([[2]])
    monkeypatch.setattr(evaluate, 'encode_context_request', encode)
    monkeypatch.setattr(evaluate, 'load_audio', lambda *a: [0.0])
    bound = dict(path=str(pin), sha256=file_hash(pin))
    spec = dict(cards=bound, witness=bound, pair_batch=2, token_cache_entries=4,
                encoding=dict(audio_token_id=2, max_tokens=50))
    for rules in (RULES, []):
        scorer = evaluate.SingleCardScorer(dict(spec, ontology_rules=rules), None, LABELS, {}, requests={})
        local = cards.local_boundaries(LABELS, rules)
        for label in LABELS:
            card = dict(id=label, definition='Definition for '+label)
            scorer.compile_card(ApplicabilityQuestion(**card, question=cfg['question']), ())
            training = cards.request(card, (), cfg, boundaries=local[label])
            assert captured[-1] == render_prefix_context_request(training)
            prefix, history, marker = captured[-1]
            assert (RULES[0]['rule'] in prefix) == (bool(rules) and label != 'other')
            if rules and label == 'query':
                assert 'Distinguish from set.' in prefix
            assert not history and marker == '<|jev_decision|>'
    with pytest.raises(ValueError, match='invalid local'):
        cards.local_boundaries(['only'], RULES)
    with pytest.raises(ValueError, match='template'):
        cards.request(dict(id='query', definition='Check.'), (), {}, boundaries=[(('set',), 'rule')])


def test_source_metrics_only_count_applicable_boundaries_and_strict_wins():
    p = np.array([[.8,.1,.99],[.4,.4,.3],[.6,.2,.1],[.2,.9,.8]])
    d = boundary_metrics(LABELS, np.array([0,0,1,2]), p, dict(query=['set'], set=['query'], other=[]))
    assert (d['population'], d['eligible'], d['strict_wins'], d['ties'], d['losses']) == (4,3,1,1,1)
    assert d['mean_raw_probability_gap'] == pytest.approx(.1)


def test_tokens_can_change_without_reusing_wrong_acoustics_or_plan(tmp_path):
    old, new = (tmp_path/x for x in ('old','new'))
    cfg=json.loads(TEMPLATE.read_bytes())
    proofs=[]
    for path, plan in ((old,'p1'),(new,'p2')):
        path.mkdir()
        cache=path/'card-cache.json'; card=path/'single.json'
        cache.write_text(json.dumps(dict(layout_plan_sha256=plan, acoustic='tensor-identity')))
        card.write_text(json.dumps(dict(plan=plan, config=cfg if path==new else {}, tokens=[1 if path==old else 2])))
        proofs.append(dict(population=10,policy_id='same',cache_sha256=file_hash(cache),single_sha256=file_hash(card)))
    verify_pack_inputs(*proofs, old, new, rebind_plan=True, rebuilt_card_config=cfg)
    with pytest.raises(ValueError,match='template'):
        verify_pack_inputs(*proofs, old, new, rebind_plan=True, rebuilt_card_config=dict(cfg, question='Changed?'))
    cache.write_text(json.dumps(dict(layout_plan_sha256='p2',acoustic='different')))
    proofs[1]['cache_sha256']=file_hash(cache)
    with pytest.raises(ValueError,match='beyond its schedule'):
        verify_pack_inputs(*proofs, old, new, rebind_plan=True, rebuilt_card_config=cfg)


def test_cards_and_target_ontology_are_bound_to_prediction_blocks():
    spec=dict(single_card=dict(template_schema='schema',cards=dict(sha256='new-catalog')))
    plan=card_input_identity(spec,dict(ontology_rules=RULES))
    verify_card_inputs(plan,spec,dict(ontology_rules=RULES))
    for endpoint in ({}, dict(use_source_cards=True), dict(ontology_rules=[dict(RULES[0],rule='different')])):
        with pytest.raises(ValueError, match='binding'):
            verify_card_inputs(plan,spec,endpoint)


def test_minds_overlay_on_original_single_card_prompt(tmp_path, monkeypatch):
    from tools.reports.prepare_paired_card_evaluation import evaluation_card_text
    op = json.loads(Path('configs/portable/operations/card-stage1-minds-boundary-eval-212.json').read_bytes())
    dataset, = op['dataset_subset']
    pin = op['evaluation_card_overlays'][dataset]
    overlay = json.loads(Path(pin['path']).read_bytes())
    definitions = evaluation_card_text(pin, dataset, overlay['seal_sha256'])
    labels = [r['id'] for r in overlay['cards']]
    assert len(labels) == 14
    with pytest.raises(ValueError, match='sealed task'):
        evaluation_card_text(pin, dataset, 'different')
    cfg = json.loads(TEMPLATE.read_bytes())
    cfg.pop('boundary_template')
    frozen = tmp_path/'cards.json'
    frozen.write_text(json.dumps(dict(config=cfg)))
    bind = dict(path=str(frozen), sha256=file_hash(frozen))
    spec = dict(cards=bind, witness=bind, pair_batch=64, token_cache_entries=100,
                encoding=dict(max_tokens=512, audio_token_id=2), evaluation_cards=definitions)
    observed = []
    def encode(proc, req, audio, **kw):
        observed.append(req)
        return {'input_ids': torch.tensor([[1, 2, 3]])}, torch.tensor([[2]])
    monkeypatch.setattr(evaluate, 'encode_context_request', encode)
    monkeypatch.setattr(evaluate, 'load_audio', lambda *a: [0.0])
    scorer = evaluate.SingleCardScorer(spec,None,labels,{},requests={})
    for label in labels:
        q = ApplicabilityQuestion(label, label.replace('_',' '), 'Native question?')
        scorer.compile_card(q, ('Native requirement.',))
        expected = cards.request(dict(id=label, definition=definitions[label]), ('Native requirement.',),
                                 cfg, question=q.question)
        assert observed[-1] == expected
    for wrong, req in [(labels[::-1], {}), (labels[:-1], {}), (labels, None)]:
        with pytest.raises(ValueError, match='native target'):
            evaluate.SingleCardScorer(spec,None,wrong,{},requests=req)
    single = dict(single_card=dict(cards=bind))
    identity = card_input_identity(single, dict(evaluation_cards=definitions))
    for new in ({}, dict(evaluation_cards=dict(definitions,balance='other'))):
        with pytest.raises(ValueError, match='binding'):
            verify_card_inputs(identity, single, new)
