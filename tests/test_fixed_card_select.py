import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from multimodal_jev import context_tpo_actor
from multimodal_jev.fixed_card_sampling import alternatives
from multimodal_jev.fixed_card_select import bind_candidates, card_supervision, pair_cost
from tools.reports.card_tpo_batches import CardTPOBatches
from tools.reports.fixed_card_batch_layout import expected_reference

CONFIGS = Path('configs/portable/operations')
RULES = json.loads((CONFIGS/'fixed-card-select-pool.json').read_bytes())['rules']
OBJECTIVE = json.loads((CONFIGS/'fixed-card-select-view.json').read_bytes())['objective']


def test_controlled_replacements_draw_distinct_people_before_recordings():
    def record(uid, word, speaker, *, channel='headset', sha=None):
        return uid, dict(label='audio_volume_down' if 'down' in word else 'audio_volume_up',
                         word=word, slot='', speaker=speaker, channel=channel, audio_sha256=sha or uid)
    records = dict([record('anchor','volume up','A'), record('repeat','volume up','A'),
                    record('other','volume up','B'), record('other2','volume up','C'),
                    record('other3','volume up','B'), record('polite','please volume up','A'),
                    record('polite2','please volume up','B'), record('switch','volume down','A'),
                    record('switch2','volume down','B'), record('copy','volume up','B',sha='anchor'),
                    record('mic','volume up','A',channel='array'), record('none','music louder','D')])
    limits = dict(RULES['per_anchor_cell'])
    limits['exact:different'] = 2
    rules = dict(RULES, per_anchor_cell=limits)
    pools, counts = alternatives(records, {}, rules)
    assert (pools, counts) == alternatives(dict(reversed(list(records.items()))), {}, rules)
    options = pools['anchor']
    assert {q['cell'] for q in options} == {k for k,v in limits.items() if v}
    assert {records[q['id']]['speaker'] for q in options if q['cell']=='exact:different'} == {'B','C'}
    assert not {'mic','copy','anchor'} & {q['id'] for q in options}
    assert 'none' not in pools and counts['exact:same']['missing'] > 0
    input_pool = dict(recordings=records, candidates=pools)
    ordinary = dict(anchor=dict(gold=0,audio_sha256='anchor'))
    bound = bind_candidates(input_pool, ordinary, ['audio_volume_up','audio_volume_down'], OBJECTIVE)
    for cell in ('equivalent:same', 'boundary:same'):
        assert counts[cell]['available'] > 0 and counts[cell]['sampled'] == 0
    assert bound['cells'] == {k:v for k,v in limits.items() if v} and set(bound['anchors']) == {'anchor'}
    flip = next(q for q in bound['anchors']['anchor'] if q['cell']=='boundary:different')
    assert [(e['column'],e['member'],e['partner_member'],e['relation']) for e in flip['supervision']] == [
        (0,1,0,'boundary'), (1,0,1,'boundary')]
    pool_with_peer = dict(recordings=records, candidates={'anchor': [
        dict(q, peer='audio_volume_down') if q['cell']=='equivalent:different' else q for q in options]})
    bound_with_peer = bind_candidates(pool_with_peer, ordinary, ['audio_volume_up','audio_volume_down'], OBJECTIVE)
    equivalent = next(q for q in bound_with_peer['anchors']['anchor'] if q['cell']=='equivalent:different')
    assert equivalent['supervision'] == [dict(column=0,member=1,partner_member=1,relation='equivalent',proof='neutral_edge'),
        dict(column=1,member=0,partner_member=0,relation='member_only',proof='exclusive_labels')]
    z = torch.tensor([[.95,.3,.55,.1]]).logit().requires_grad_()
    value,terms = pair_cost(z,[dict(select_pairs=[equivalent])],2,OBJECTIVE)
    terms['invariance'].sum().backward()
    assert z.grad[0,1] == z.grad[0,3] == 0
    assert z.grad[0,0] > 0 and value.item() > 0
    records['switch2']['speaker'] = 'A'
    with pytest.raises(ValueError,match='speaker'):
        bind_candidates(input_pool, ordinary,['audio_volume_up','audio_volume_down'],OBJECTIVE)


def test_select_aligns_absolute_scores_even_with_equal_top1_and_keeps_flips():
    p = torch.tensor([[.95,.12,.55,.10], [.8,.2,.3,.7], [.2,.7,.9,.01]])
    z = p.logit().requires_grad_()
    items = [dict(select_pairs=[dict(supervision=[card_supervision(0,1,1,'equivalent','same_words'),
                                             card_supervision(1,0,0,'equivalent','same_words')],cell='exact:different')]),
             dict(select_pairs=[dict(supervision=[card_supervision(0,1,0,'boundary','opposed_cue'),
                                             card_supervision(1,0,1,'boundary','opposed_cue')],cell='boundary:different')]),
             dict(select_pairs=[])]
    cost,terms = pair_cost(z,items,2,OBJECTIVE)
    assert terms['invariance'][0].item() == pytest.approx((.4**2+.02**2)/2)
    terms['invariance'][0].backward(retain_graph=True)
    assert z.grad[0,0] > 0 and z.grad[0,2] < 0
    z.grad.zero_()
    assert terms['boundary'][1].item() == 0 and cost[2].item() == 0
    cost.sum().backward()
    assert (z.grad[2] == 0).all()
    constant = torch.zeros_like(z,requires_grad=True)
    flat,parts = pair_cost(constant,items,2,OBJECTIVE)
    assert flat[1] > cost[1] and parts['boundary'][1] > 0
    flat[1].backward()
    assert constant.grad[1].sign().tolist() == [-1,1,1,-1]


def test_frozen_credit_matches_actor_at_actual_view_weights():
    from tools.reports.attach_fixed_card_select import stage1_credit

    p = torch.tensor([[.8, .2, .48, .49, .75, .20], [.7, .4, .4, .4, .4, .4]])
    z = p.logit().requires_grad_()
    alternatives = [
        dict(cell='boundary:different', supervision=[card_supervision(0,1,0,'boundary','opposed_cue'),
                                                    card_supervision(1,0,1,'boundary','opposed_cue')]),
        dict(cell='equivalent:different', supervision=[card_supervision(0,1,1,'equivalent','neutral_edge'),
                                                      card_supervision(1,0,0,'member_only','exclusive_labels')]),
    ]
    alternatives[0]['reference'] = p[0, 2:4].tolist()
    alternatives[1]['reference'] = p[0, 4:].tolist()
    rows = dict(a=dict(index=0,gold=0,stratum='hard'), b=dict(index=1,gold=0,stratum='replay'))
    q = torch.tensor([[.83,.1],[.7,.5]]).logit()
    got = stage1_credit(p[:,:2],q,rows,dict(anchors=dict(a=alternatives)),OBJECTIVE,
                        dict(margin=.1, weight=.5))
    _, terms = pair_cost(z,[dict(select_pairs=alternatives),dict(select_pairs=[])],2,OBJECTIVE)
    for k, cell in [('invariance','equivalent:different'),('boundary','boundary:different')]:
        grad, = torch.autograd.grad(terms[k].mean()*OBJECTIVE[k]*OBJECTIVE['weight_in_card_units']/2,
                                    z, retain_graph=True)
        assert got['by_cell'][cell]['logit_gradient_l1_per_ordinary_anchor'][k] == pytest.approx(grad.abs().sum().item(), abs=1e-8)
    assert got['by_cell']['boundary:different']['counts']['margin_active'] == 1
    assert got['by_cell']['equivalent:different']['counts']['member_only'] == 1
    assert got['ordinary']['projection'] == pytest.approx(.0575)


def test_paired_microbatch_actor_native_packed_and_padding(monkeypatch):
    options = dict(audio_token_id=8, decision_token_id=9, pad_token_id=0,
                   audio_chunk_size=100, audio_infer_window=100)
    cards = dict(labels=['a','b'], catalog=[dict(id='a',prefix=[2],suffix=[9]),
                      dict(id='b',prefix=[3,4],suffix=[9])], arms=dict(rules=[0,1]))
    reads = []
    def read(uid):
        reads.append(uid)
        n = {'a':1,'b':2,'extra':2}[uid]
        return dict(input_ids=torch.full((1,n),8),input_features=torch.ones(1,1,100)*n,
                    input_features_mask=(torch.arange(100)<n*8)[None].long())
    pairs = dict(anchors=dict(a=[dict(id='extra',supervision=[card_supervision(0,1,1,'equivalent','same_words')],cell='exact:different',
                                      reference=[.72])]))
    slots = [dict(id=uid,padding=pad,weight=int(not pad)) for uid,pad in [('a',False),('b',False),('a',True)]]
    weight = torch.nn.Parameter(torch.tensor(.02))
    def model(inputs,positions,*,return_logits):
        assert return_logits
        assert (inputs['input_ids'].gather(1, positions) == 9).all()
        assert (inputs['attention_mask'].sum(1) == positions[:,0]+1).all()
        if 'audio_owner_tokens' in inputs:
            assert inputs['input_features'].shape[0] == 3
        return (inputs['input_ids']*inputs['attention_mask']).sum(-1,keepdim=True)*weight
    with CardTPOBatches([dict(index=0,slots=slots,microbatch=3)], {},cards,dict(arm='rules'),
                        {},dict(ahead=1,workers=1),options,1,packed=SimpleNamespace(read=read),
                        optimizer=dict(lengths=dict(a=4,b=5)),select=pairs) as stream:
        items,_ = stream.consume(0,'stage1')
        args=dict(policy_id='stage1',device='cpu',dtype=torch.float32,**options)
        z=stream.forward(model,items,**args)
        torch.testing.assert_close(z,stream.forward_native(model,items,**args))
        assert sorted(reads)==['a','b','extra'] and z[1,2].item()==0
        for x,s in zip(items,slots,strict=True):
            x.update(select_pairs=pairs['anchors'].get(s['id'],[]),paired=False,confusion=False,
                     global_real=2,log_target=torch.zeros(2))
        class Config(dict):
            __getattr__=dict.__getitem__
        config=Config(jev_fixed_card_select=Config(OBJECTIVE),jev_reward_projection=True,
                      policy_loss=SimpleNamespace(loss_mode=context_tpo_actor.MODE), ppo_mini_batch_size=3)
        transport=z.new_zeros(3,1)
        tok=context_tpo_actor._active.set(dict(consumed=False,log_probs=transport,logits=z,payload=items))
        monkeypatch.setattr(context_tpo_actor.dist,'get_world_size',lambda:1)
        try:
            loss,metrics=context_tpo_actor.registered_loss(None,transport,None,None,config=config)
        finally:
            context_tpo_actor._active.reset(tok)
        assert metrics['jev/select_count/exact:different']==1
        assert metrics['jev/select_cost'] == pytest.approx(pair_cost(z,items,2,OBJECTIVE)[0][:2].sum().item()/2)
        assert expected_reference(torch.ones(3,2),items)[:,-1].tolist()==pytest.approx([.72,.5,.72])
        loss.backward()
        assert weight.grad.isfinite() and weight.grad != 0


def test_attach_reuses_pinned_scores_and_reports_same_card_gaps(tmp_path,monkeypatch):
    from multimodal_jev.baseline import file_hash
    from tools.reports.attach_fixed_card_select import build
    from tools.reports.card_scoring_benchmark import scoring_lineage
    monkeypatch.setattr('multimodal_jev.local_checkpoint.check_paths', lambda paths: None)
    def put(path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value))
        return file_hash(path)
    pool,base,score,out=[tmp_path/k for k in ('pool','ordinary','score','new')]
    labels=['positive','opponent']
    roster=put(score/'entry/full.json',dict(labels=labels,rows=[dict(id='a'),dict(id='b')]))
    cardsha=put(base/'cards.json',labels)
    entry=dict(formal=dict(policy_id='policy',checkpoint_sha256='ck',image='image',recordings_per_block=4),
               full=dict(sha256=roster),policy_sha256='p',cards=dict(sha256=cardsha),training=dict(sha256='t'),
               devices=[5],widths=[2],streaming=False,io_workers=1,prefetch_audio=1,
               torch_threads=1,max_model_len=128,source=dict(sha256='src'))
    put(score/'entry/score.json',dict(macros=dict(NATIVE_SEAL_CONTAINER_CONFIG=entry)))
    lineage=scoring_lineage(entry,0)
    worker=score/'collected/score/worker-0'
    payload=dict(records=[dict(id='a',prob=[.94,.1]),dict(id='b',prob=[.55,.15])],
                 seconds=1.,peak_bytes=1,batch_sizes={'2':2})
    blocksha=put(worker/'block-000000.json',dict(lineage=lineage,payload=payload))
    info=dict(device=5,lineage=lineage,blocks=[dict(name='block-000000.json',sha256=blocksha)])
    wsha=put(worker/'result.json',info)
    ids=dict(full_sha256=roster,policy_id='policy',policy_sha256='p',admission_sha256='adm')
    receipt=dict(ids,workers=[info])
    put(score/'ops/score-collected.json',receipt);put(score/'collected/score/receipt.json',receipt)
    audit=put(score/'audit.json',dict(ids,passed=True,container_exited=True,recordings=2,pairs=4,
              workers=[dict(result_sha256=wsha)],batch_rows=2,labels=labels,checkpoint_sha256='ck'))
    rowsha=put(base/'rows.json',dict(a=dict(gold=0,index=0,audio_sha256='sa',stratum='hard')))
    torch.save(torch.tensor([[.94,.1]]),base/'reference.pt')
    torch.save(torch.tensor([[[2.,-2.]]]),base/'targets.pt')
    fit=put(base/'mining-calibration.json',dict(a=1,b=0))
    put(base/'MANIFEST.json',dict(schema='jev-tpo-reward-view-v1',source_policy='policy',source_policy_sha256='p',
        recordings=1,view_sha256=rowsha,reference_sha256=audit,realized_replay_fraction=.2,
        sampling=dict(replay_fraction=.2,calibration_report_sha256=fit),full_score_roster_sha256=roster,
        candidate_ids=labels,card_input=dict(arm='train',checkpoint_sha256='ck'),
        probability_gap=dict(margin=.1,weight=.5),
        files={'rows.json':rowsha,'cards.json':cardsha,'reference.pt':file_hash(base/'reference.pt'),
               'targets.pt':file_hash(base/'targets.pt'),'mining-calibration.json':fit}))
    records={k:dict(label='positive',speaker=k,channel='array',audio_sha256='s'+k) for k in ('a','b')}
    psha=put(pool/'pool.json',dict(recordings=records,candidates=dict(a=[
                dict(id='b',cell='exact:different',peer='opponent',proof='same_words')])))
    put(pool/'MANIFEST.json',dict(policy_id='policy',cards_sha256=cardsha,arm='train',checkpoint_sha256='ck',
        roster_sha256=roster,labels=labels,files={'pool.json':psha}))
    c=dict(pool=pool,ordinary=base,score=score,output=out,execution=dict(io_workers=2),
           objective=dict(OBJECTIVE,required_cells=['exact:different']))
    result=build(c)
    assert result==build(c)
    assert (base/'reference.pt').samefile(out/'reference.pt')
    assert result['stage1_probability_gaps']['exact:different']['gold']['mean']==pytest.approx(.39)
    assert result['stage1_probability_gaps']['exact:different']['competitor']['mean']==pytest.approx(.05)
    put(worker/'result.json',dict(info,lineage='different model'))
    with pytest.raises(ValueError,match='changed input'):
        build(c)
