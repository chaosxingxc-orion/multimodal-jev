from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from multimodal_jev.bucket_menu_training import RecordingScorer, projected_recordings
from multimodal_jev.grouped_menu_training import (
    average_gradients, bounded_update, kl_search_start, score_recording_menus, stage_recording_menus,
)
from tools.reports.card_scoring_benchmark import render


def test_menu_chunks_keep_audio_marker_order_and_kl_uses_each_recording_once():
    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batches = []
            self.bias = torch.nn.Parameter(torch.zeros(()))

        def get_input_embeddings(self):
            return lambda tokens: tokens.float()[..., None]

        def get_placeholder_mask(self, tokens, embed, frames):
            return (tokens == 98)[..., None]

        def forward(self, inputs_embeds, attention_mask, position_ids, **kwargs):
            self.batches.append(list(attention_mask.sum(1).tolist()))
            assert torch.equal(position_ids, (attention_mask.cumsum(1) - 1).masked_fill(~attention_mask.bool(), 0))
            hidden = ((inputs_embeds + position_ids[..., None]) * attention_mask[..., None]).cumsum(1)
            return SimpleNamespace(last_hidden_state=hidden + self.bias)

    reads = Counter()

    def source(row):
        reads[row] += 1
        count = row + 1
        inputs = dict(input_ids=torch.full((1, count), 98),
                      input_features=torch.zeros(1, 4, 100),
                      input_features_mask=(torch.arange(100)[None] < row * 8 + 1).long())
        return inputs, torch.full((count, 1), 10. * (row + 1))

    def head(states, positions, mask, *, return_logits):
        assert return_logits and mask.gather(1, positions).all()
        return states.gather(1, positions[..., None]).squeeze(-1)

    backbone = Backbone()
    model = SimpleNamespace(backbone=backbone, decision_head=head)
    options = dict(decision_token_id=99, audio_token_id=98, pad_token_id=0,
                   audio_chunk_size=100, audio_infer_window=200)
    cards = [(torch.tensor(prefix), torch.tensor(suffix))
             for prefix, suffix in [([1], [99, 3]), ([2, 5], [7, 99]), ([8], [9, 99, 4])]]
    scorer = RecordingScorer(model, None, ['a', 'b', 'c'], cards, None, options,
                             'policy', 'cpu', 4, render, recording_source=source)
    columns = [2, 0, 1]
    serial = torch.stack([scorer.score(i, columns) for i in (2, 0, 2, 1)])
    backbone.batches.clear()
    grouped = score_recording_menus(scorer, np.array([[2, 0, 2, 1]]), columns,
                                   grouped=True, reuse_recordings=True)
    torch.testing.assert_close(grouped, serial, atol=0, rtol=0)
    assert [len(batch) for batch in backbone.batches] == [4, 4, 1]
    assert len(set(backbone.batches[0])) > 1
    padded_tokens_before = sum(max(batch) * len(batch) for batch in backbone.batches)
    assert reads == {0: 1, 1: 1, 2: 1}

    renders = []

    def count_render(*args):
        renders.append(args[3])
        return render(*args)

    packed = RecordingScorer(model, None, ['a', 'b', 'c'], cards, None, options,
                             'policy', 'cpu', 4, count_render, recording_source=source,
                             pack_by_length=True, kl_batch_rows=6)
    backbone.batches.clear()
    staged = stage_recording_menus(packed, [[2, 0, 2, 1]], columns, grouped=True, reuse_recordings=True)
    assert len(renders) == 9
    torch.testing.assert_close(staged(), serial, atol=0, rtol=0)
    assert [len(batch) for batch in backbone.batches] == [6, 3]
    assert sum(max(batch) * len(batch) for batch in backbone.batches) < padded_tokens_before
    with torch.no_grad():
        backbone.bias.fill_(1.)
    torch.testing.assert_close(staged(), serial + 1., atol=0, rtol=0)
    assert len(renders) == 9
    assert stage_recording_menus(packed, [], columns, grouped=True, reuse_recordings=True)().shape == (0, 3)
    checked = stage_recording_menus(packed, [[2, 0, 2, 1]], columns,
                                    grouped=True, reuse_recordings=True, check_prefix=True)
    expected = serial + 1.

    def verify_prefix(logits, indices):
        assert len(indices) == len(set(indices)) == 6
        torch.testing.assert_close(logits, expected.flatten()[indices], atol=0, rtol=0)
        return True

    backbone.batches.clear()
    assert checked(verify_prefix) is None
    assert [len(batch) for batch in backbone.batches] == [6]
    backbone.batches.clear()
    torch.testing.assert_close(checked(lambda *_: False), expected, atol=0, rtol=0)
    assert [len(batch) for batch in backbone.batches] == [6, 3]
    empty = stage_recording_menus(packed, [], columns, grouped=True, reuse_recordings=True, check_prefix=True)
    empty_prefixes = []

    def check_empty(logits, indices):
        empty_prefixes.append((logits.numel(), len(indices)))
        return False

    assert empty(check_empty).shape == (0, 3)
    assert empty_prefixes == [(0, 0)]

    edited = SimpleNamespace(edited=lambda *_: (torch.tensor([11, 12, 13, 14]), torch.tensor([17, 99])))
    compact = RecordingScorer(model, None, ['a', 'b', 'c'], cards, edited, options, 'policy', 'cpu', 4,
                              count_render, recording_source=source, pack_by_length=True, kl_batch_rows=6,
                              compact_inputs=True)
    requests = [(2, columns), (0, columns), (2, columns), (1, columns)]
    renders_before = len(renders)
    with torch.no_grad():
        actual = compact.menus(requests)
        torch.testing.assert_close(actual, serial + 1., atol=0, rtol=0)
        torch.testing.assert_close(compact.stage_menus(requests)(), actual, atol=0, rtol=0)
    legacy = RecordingScorer(model, None, ['a', 'b', 'c'], cards, edited, options, 'policy', 'cpu', 4, render,
                             recording_source=source, pack_by_length=True, kl_batch_rows=6)
    mixed = [(r,cards[k]) for r,cs in requests for k in cs]
    logits,markers = compact.sparse_with_markers(mixed)
    torch.testing.assert_close(logits,actual.flatten(),atol=0,rtol=0)
    torch.testing.assert_close(markers[:,0],logits,atol=0,rtol=0)
    assert logits.requires_grad and not markers.requires_grad
    base = legacy.edited_many([(0, 1, 2, 'listed'), (2, 0, 1, 'temp')])
    candidate = compact.edited_many([(0, 1, 2, 'listed'), (2, 0, 1, 'temp')])
    torch.testing.assert_close(base, candidate, atol=0, rtol=0)
    assert torch.equal(torch.autograd.grad(base.sum(), backbone.bias)[0],
                       torch.autograd.grad(candidate.sum(), backbone.bias)[0])
    assert len(renders) == renders_before


def test_compact_menu_rejects_unvalidated_marker_and_acoustic_span():
    from multimodal_jev.stage2_menu_inputs import MenuInputs

    options = dict(audio_token_id=98, decision_token_id=99, pad_token_id=0,
                   audio_chunk_size=100, audio_infer_window=200)
    inputs = dict(input_ids=torch.tensor([[98]]), input_features=torch.zeros(1, 4, 100),
                  input_features_mask=torch.tensor([[1]+[0]*99]))
    compact = MenuInputs(lambda _: (inputs, torch.zeros(1, 1)), options)
    with pytest.raises(ValueError, match='one decision marker after audio'):
        compact.prepare([(0, (torch.tensor([99]), torch.tensor([99])))])
    inputs['input_ids'][0, 0] = 10
    with pytest.raises(ValueError, match='original pack audio placeholder span'):
        compact.prepare([(1, (torch.tensor([1]), torch.tensor([99])))])


def test_acoustic_cache_drops_old_frames_and_keeps_only_frozen_outputs(monkeypatch):
    reads = Counter()
    projections = Counter()

    def read(uid):
        reads[uid] += 1
        return dict(input_ids=torch.zeros((1, 2), dtype=torch.long),
                    input_features=torch.tensor([float(uid)]), input_features_mask=torch.ones(1))

    def project(backbone, feature, mask):
        projections[int(feature.item())] += 1
        return feature.repeat(2, 3)

    monkeypatch.setattr('multimodal_jev.card_training_acoustics.frozen_frames', project)
    recording = projected_recordings(None, SimpleNamespace(read=read), [0, 1, 2], 'cpu', max_bytes=80)
    for row in (0, 1, 0, 2, 0, 1):
        _, frames = recording(row)
        torch.testing.assert_close(frames, torch.full((2, 3), float(row)))
    assert projections == reads == {0: 1, 1: 2, 2: 1}


def test_execution_design_binds_to_worker_without_changing_historical_config(tmp_path):
    from multimodal_jev.baseline import file_hash
    from tools.reports.dynamic_menu_driver import bind_execution, run

    recipe = Path('configs/experiments/jev-216-linear-readout.json')
    stage = json.loads(recipe.read_text())['stage2']
    old = json.loads(Path(stage['objective_config']).read_text())
    assert bind_execution(old) == old
    pin = dict(path=recipe, sha256=file_hash(recipe))
    config = dict(old, output=tmp_path, stage2_execution_design=pin)
    resolved = bind_execution(config)
    assert resolved['bucket_training'] == dict(old['bucket_training'],
        design=stage['candidate_bucket_geometry'], grouped_menus=stage['grouped_menus'])
    assert resolved['training_graph'] == stage['training_graph']
    assert resolved['stage2_design_sha256'] == pin['sha256']
    assert resolved['layer_count'] == json.loads(recipe.read_text())['model']['num_language_layers']
    assert resolved['train_from_stage1_scope'] == dict(hidden_size=1024, lora_rank=256, lora_alpha=512)
    assert old['layer_count'] < resolved['layer_count']
    large = bind_execution(dict(config, stage2_execution_design=dict(pin, model_size='1.7B')))
    geometry = large['bucket_training']['design']
    assert [bucket['microbatch_per_rank'] for bucket in geometry['buckets']] == [1, 1, 1, 1]
    assert large['bucket_training']['grouped_menus']['compact_inputs_by_bucket'] == [False, False, True, False]
    assert large['train_from_stage1_scope'] == dict(hidden_size=2048, lora_rank=512, lora_alpha=1024)

    frozen = tmp_path/'config.json'
    frozen.write_text('{}')
    (tmp_path/'prepare.json').write_text(json.dumps(dict(config=file_hash(frozen))))
    with pytest.raises(ValueError, match='differs from the prepared runtime'):
        run(config, 'finite')


def test_kl_warm_start_preserves_exact_bound_and_returns_accepted_logits():
    previous = [torch.tensor([0.], dtype=torch.double)]
    master = [torch.tensor([2.], dtype=torch.double)]
    params = [previous[0].clone()]
    old = previous[0].clone()
    calls = []

    def score():
        result = params[0].clone()
        calls.append(result)
        return result

    def update(start=0):
        return bounded_update(params, master, previous, old, score, float,
                              max_step_kl=.01, negative_tolerance=1e-12, max_backtracks=4, start=start)

    new, receipt = update()
    assert len(calls) == 4
    assert new is calls[-1]
    probability = new.sigmoid()
    expected = -.5 * (torch.log(2 * probability) + torch.log(2 * (1-probability)))
    assert receipt['kl'] == pytest.approx(expected.item(), abs=1e-12)
    assert receipt['kl'] <= .01 < receipt['kl_trace'][-2]
    torch.testing.assert_close(params[0], new)
    master[0].fill_(2.)
    calls.clear()
    start = kl_search_start(dict(max_step_kl=.01, growth_kl_fraction=.25), receipt)
    reused, second = update(start)
    assert second['kl_checks'] == len(calls) == 1
    torch.testing.assert_close(new, reused)

    master[0].fill_(64.)
    with pytest.raises(ValueError, match='global KL exceeded'):
        update(start)
    torch.testing.assert_close(params[0], previous[0])
    torch.testing.assert_close(master[0], previous[0])


def test_partial_kl_only_skips_candidates_with_a_global_rejection_certificate():
    previous = [torch.zeros(8, dtype=torch.float64)]
    master = [torch.full_like(previous[0], 2.)]
    params = [previous[0].clone()]
    old = previous[0].clone()
    visited = []

    def prefix_score(reject):
        indices = np.array([7, 0, 4, 2])
        prefix = params[0][indices]
        if reject(prefix, indices):
            visited.append(len(prefix))
            return None
        visited.append(old.numel())
        return params[0].clone()

    args = dict(max_step_kl=.02, negative_tolerance=1e-12, max_backtracks=4)
    baseline, exact = bounded_update(params, master, previous, old, params[0].clone,
                                     lambda total: total / old.numel(), **args)
    master[0].fill_(2.)
    candidate, certified = bounded_update(params, master, previous, old, prefix_score,
                                         lambda total: total / old.numel(), early_rejection=True, **args)
    rejects = certified['kl_prefix_rejections']
    assert visited == [4, 4, 8, 8]
    assert len(rejects) + certified['kl_checks'] == exact['kl_checks']
    for row in rejects:
        assert args['max_step_kl'] < row['kl_lower_bound'] <= exact['kl_trace'][row['step_halvings']]
    assert certified['step_halvings'] == exact['step_halvings']
    assert certified['kl'] == exact['kl']
    torch.testing.assert_close(candidate, baseline, rtol=0, atol=0)


def test_coalesced_gradient_mean_preserves_each_tensor_and_bounds_collectives():
    parameters = [torch.nn.Parameter(torch.zeros(shape)) for shape in [(2, 2), (2,), (), (8,)]]
    for i, p in enumerate(parameters):
        p.grad = torch.full_like(p, float(i + 1))
    collective_sizes = []

    def mean_with_other_rank(flat):
        collective_sizes.append(flat.numel())
        return (flat.detach().cpu() + 2.) / 2.

    average_gradients(parameters, mean_with_other_rank, max_bytes=7*4)
    assert collective_sizes == [7, 8]
    for i, p in enumerate(parameters):
        torch.testing.assert_close(p.grad, torch.full_like(p, (i + 3) / 2.))


@pytest.mark.parametrize('halvings,expected', [([0, 0], 1.), ([3, 2], .125), ([2, 3], .125)])
def test_finite_probe_injects_only_observed_scale(tmp_path, halvings, expected):
    from tools.reports.dynamic_menu_driver import formal_optimizer
    from multimodal_jev.stage2_step_control import probe_scale, worker_scale

    worker = dict(width=1, distributed_devices=[[0]], lr=1e-3, max_step_kl=.001,
                  max_backtracks=10, projection_parity=1e-6, bucket_training={'finite_updates':2})
    rows = [dict(step=i+1, step_halvings=h, backtracks=h, kl_search_start=0, kl_checks=h+1,
                 kl_trace=[.01]*h+[.0005], kl_prefix_rejections=[], kl=.0005, loss=.3, norm=1.)
            for i, h in enumerate(halvings)]
    prep = dict(config='c', source='s'); geometry = [dict(node='node', devices=[0])]
    path = tmp_path/'finite.json'
    path.write_text(json.dumps(dict(**prep, world=1, trace=rows)))
    control = formal_optimizer(worker, prep, path, geometry, 'runtime')
    assert worker_scale(control, worker, 'c', 's') == expected
    assert control['effective_lr'] == expected * worker['lr']
    with pytest.raises(ValueError):
        worker_scale(control, worker, 'other', 's')
    with pytest.raises(ValueError):
        formal_optimizer(worker, prep, path, [dict(node='node', devices=[1])], 'runtime')
    for bad in ([], rows[:1], [dict(rows[0], kl=float('nan')), rows[1]],
                [dict(rows[0], step_halvings=-1), rows[1]], [dict(rows[0], kl_checks=0), rows[1]]):
        with pytest.raises(ValueError):
            probe_scale(worker, bad)


@pytest.mark.parametrize('scale', [1., 1/16])
def test_formal_epoch_updates_without_rescoring(monkeypatch, tmp_path, scale):
    from multimodal_jev import bucket_menu_training as t
    from multimodal_jev.stage2_step_control import audit_updates

    c=json.loads(Path('configs/portable/operations/jev-216-stage2.json').read_text())
    c['lr']=.016
    c['bucket_training'].update(design=dict(lookahead_batches=1, buckets=[dict(max_tokens=None,
        batch_size_per_rank=2,microbatch_per_rank=2)]), grouped_menus=dict(menu_batch_rows_by_bucket=[16],
        kl_growth_fraction=.25,reuse_kl_recordings=True,activation_checkpointing=False))
    model=torch.nn.Linear(1,1,bias=False).eval()
    model.weight.data.zero_()
    master=torch.nn.Parameter(model.weight.detach().clone()); optim=torch.optim.Adam([master], lr=c['lr'])
    calls=[]
    class Scorer:
        def __init__(self, *args, **kwargs): self.scored_rows=self.padded_tokens=0
        def menus(self, requests):
            calls.append(len(requests)); self.scored_rows+=len(requests)*2
            return model.weight.expand(len(requests), 2) + 0.
        def clear(self): pass
    monkeypatch.setattr(t, 'RecordingScorer', Scorer)
    y=np.array([0,0,1,1]); ids=list(range(4)); ema=SimpleNamespace(updates=1); observed=[]; refreshed=[]
    def observe(_, logits):
        observed.append(logits.clone()); ema.updates+=1
    sampler=SimpleNamespace(ema=ema, observe=observe, draw=lambda seed,step,n,anchors: np.asarray([
        [i, i^1, i^2, i^3] for i in anchors]))
    effects=SimpleNamespace(labels=['a','b'], bank={k:dict(supported=True,active_peers=[]) for k in ('a','b')},
                            edges=np.zeros((2,2),dtype=bool), hard_cap=.6)
    trace=t.fit_epoch(c,'formal_cf',[dict(id=i) for i in ids],ids,y,np.full((4,2),.5),4,sampler,
        SimpleNamespace(refresh=lambda _,v:refreshed.append(v.clone())),model,
        SimpleNamespace(entries={i:(0,0,0,0,1) for i in ids}), [([1],[2])]*2,effects,{},
        torch.zeros((2,2),dtype=torch.bool),{},'p','cpu',{'weight':model.weight},[master],optim,
        0,1,lambda v:v,lambda v:v,tmp_path,'c',None,step_scale=scale)
    audit_updates(c,trace,scale)
    assert len(trace)==2 and calls==[8,8]
    assert torch.count_nonzero(observed[0])==0
    assert torch.allclose(observed[1], torch.full_like(observed[1], c['lr']*scale), atol=1e-7)
    assert model.weight.item()>observed[1].max() and torch.equal(model.weight,master)
    assert all(torch.equal(a,b) for a,b in zip(observed,refreshed,strict=True))
    with pytest.raises(ValueError):
        audit_updates(c,[dict(trace[0], rank_kl_scored_rows=1)],scale)
