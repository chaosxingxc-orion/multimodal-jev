import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from multimodal_jev import paired_class_ema as em
from multimodal_jev.train_derived_cards import project, replace_definition

CFG = json.loads(Path('configs/portable/operations/card-stage1-matched-ema-213.json').read_bytes())
LABELS = ['a','b','c']


def sampler(binding=None):
    return em.make_ema(LABELS,CFG['class_logit_ema'],width=2,binding=binding or {'card':'A'})


def test_means_and_resumed_sampler_are_bound_to_real_inputs():
    a = sampler()
    with pytest.raises(ValueError):
        a.distribution()
    sums = torch.tensor([[4.,0.],[3.,1.],[0.,5.]])
    counts = torch.tensor([2,1,5])
    with pytest.raises(ValueError):
        a.initialize(sums,torch.tensor([2,1,0]))
    a.initialize(sums,counts)
    assert a.values.tolist() == [[2.,0.],[3.,1.],[0.,1.]]
    assert a.updates == 0 and a.counts.sum() == 0
    q = a.probabilities()
    assert np.allclose(q.sum(1),1) and not q.diagonal().any() and q[0,1] > q[0,2] > 0
    a.update(torch.tensor([[0.,30.],[0.,0.],[0.,0.]]),torch.tensor([3,0,0]))
    torch.testing.assert_close(a.values[0],torch.tensor([1.9,.5]))
    b=sampler(); b.load_state_dict(a.state_dict())
    for v in (a,b):
        v.update(sums,counts)
    assert b.receipt(b.config) == a.receipt(a.config)
    with pytest.raises(ValueError):
        sampler({'card':'B'}).load_state_dict(a.state_dict())


def test_bootstrap_matches_only_gold_pairs_and_reduces_sums_and_counts(monkeypatch):
    import multimodal_jev.context_audio_collate as cc
    class Model(torch.nn.Module):
        def forward(self,inputs,pos,*,return_logits,return_marker):
            assert not self.training and not torch.is_grad_enabled()
            return None,inputs['features'][:,None,:]
    a = sampler(); pairs = [(0,'u'),(0,'v'),(1,'w'),(2,'x'),(0,'y')]
    a.config=dict(a.config,initialization=dict(a.config['initialization'],per_rank_batch=1))
    features={'u':[1.,2.],'v':[3.,4.],'w':[0.,1.],'x':[4.,1.],'y':[2.,6.]}
    def render(uid,cls,key):
        assert (cls,uid) in pairs and key==uid
        return dict(v=features[uid])
    def collate(rows,**kw):
        return {'features':torch.tensor([r['v'] for r in rows])},torch.zeros(len(rows),1,dtype=torch.long)
    monkeypatch.setattr(cc,'collate_context_audio',collate)
    # Rank 1 contributes v and x, never the duplicate used to pad the final forward.
    peer=torch.tensor([[3.,4.,1.],[0.,0.,0.],[4.,1.,1.]])
    monkeypatch.setattr(torch.distributed,'get_backend',lambda:'gloo')
    monkeypatch.setattr(torch.distributed,'all_reduce',lambda x:x.add_(peer))
    stream=SimpleNamespace(rank=0,world=2,packed={'read':True},collation={},render=render,spec={'arms':{'rules':[0,1,2]}})
    stream.packed=SimpleNamespace(read=lambda uid:uid)
    model=Model()
    em.bootstrap(model,stream,a,pairs,'cpu','base')
    assert model.training and a.seed_info['counts']==[3,1,1]
    torch.testing.assert_close(a.values,torch.tensor([[2.,4.],[0.,1.],[4.,1.]]))


def test_train_and_eval_card_projection_and_example_identity():
    src=CFG['train_derived_cards']
    bank=json.loads(Path(src['bank']['path']).read_bytes());labels=bank['label_order']
    rules=project(src['bank'],src['criteria'],labels,labels)
    assert len(rules)==68
    label=labels[0];old=dict(activation='Old.',examples=[{'text':'support'}])
    for suffix in ('',' Example: support'):
        q=replace_definition(old,dict(id=label,definition='Old.'+suffix),rules[label])
        assert q['definition']==rules[label]+suffix
    with pytest.raises(ValueError):
        replace_definition(old,dict(definition='Old. Example: unknown'),rules[label])
    rows={str(i):{'intent':k} for i,k in enumerate(['a','a','a','b','c'])}
    assert em.selected_pairs(rows,LABELS,7,.5)==em.selected_pairs(dict(reversed(rows.items())),LABELS,7,.5)
    assert len(em.selected_pairs(rows,LABELS,7,.5)) == 4
    assert {u for _,u in em.selected_pairs(rows,LABELS,7,1.0)} == set(rows)
    for fraction in (0,-.5,2,True,float('nan')):
        with pytest.raises(ValueError):
            em.selected_pairs(rows,LABELS,7,fraction)
    with pytest.raises(ValueError):
        em.selected_pairs(rows,LABELS+['missing'],7,1)


def test_no_ema_uses_only_signed_instance_rows(tmp_path):
    from multimodal_jev.intent_triplet_training import TripletStream
    from multimodal_jev.baseline import file_hash
    from multimodal_jev.card_contrast import bind_sample_counts
    old=json.loads(Path('configs/portable/operations/card-stage1-speech-alignment-211.json').read_bytes())
    bind_sample_counts(old)
    obj=dict(old['window']['triplet_objective'],negative_cards_per_anchor=1,negative_recordings_per_anchor=1)
    pop={u:dict(intent=label,audio_sha256=u) for u,label in zip('uvw',['a','a','b'])}
    def pin(name,value):
        path=tmp_path/name
        path.write_text(json.dumps(value))
        return dict(path=str(path),sha256=file_hash(path))
    cfg=dict(instruction_objective=obj,instance_epoch=0,
             instance_negative_manifest=pin('manifest',dict(schema='jev-stage1-instance-negatives-v1',epoch=0,
                 labels=['a','b'],rows=dict(u=['v',['b'],['w'],None],v=None,w=None))),
             speech_partners=pin('partners',dict(schema='jev-train-speech-pairs-v1',rows=dict(u=0,v=0,w=1),
                 rivals={},settings=dict(positive_cycle=['repeat','same_intent'],control_arm='rules'))))
    args=([],pop,None,None,dict(catalog=[],labels=['a','b']))
    stream=TripletStream(*args,cfg,0,1,{})
    pairs,_=stream.group_plan('u',0,0,None)
    assert [(u,k) for u,k,_ in pairs]==[('u','a'),('u','b'),('w','a'),('v','a')]
    with pytest.raises(ValueError,match='exactly one'):
        TripletStream(*args,dict(cfg,class_logit_ema=CFG['class_logit_ema']),0,1,{})
