from types import SimpleNamespace
import copy
import pytest
import torch
from multimodal_jev.stage2_text_aux import bind_pool, partition_classes, plan_views, text_loss


class Tokenizer:
    pad_token_id = 0
    def __call__(self,texts,**kwargs):
        return dict(input_ids=[[ord(c)%23+1 for c in t] for t in texts])


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=torch.nn.Embedding(25,7).requires_grad_(False)
        self.proj=torch.nn.Linear(7,7,bias=False)
    def get_input_embeddings(self):
        return self.emb
    def forward(self,inputs_embeds,attention_mask,**kwargs):
        return SimpleNamespace(last_hidden_state=self.proj((inputs_embeds*attention_mask[...,None]).cumsum(1)))


def test_uneven_shards_sum_to_serial_gradient_and_dynamic_views():
    torch.manual_seed(87)
    model=SimpleNamespace(backbone=Backbone())
    pool={k:dict(body=k+' body',peers=[j for j in 'abc' if j!=k],examples=[
        dict(id=k+str(i),text=k+' query '+str(i),group=k+str(i)) for i in range(4)]) for k in 'abc'}
    cfg=dict(shots=2,hint_count=1,negative_cards=2,row_cap=3,max_tokens=256,temperature=.1,query_fraction=.5)
    def objective(rank,world):
        ls,num=partition_classes('abac',world,rank,pool)
        t,c=plan_views(ls,pool,cfg,216,0,3)
        return text_loss(model,Tokenizer(),t,c,cfg,num,'cpu')
    baseline=objective(0,1)
    pieces=sum(objective(i,5) for i in range(5))
    torch.testing.assert_close(pieces,baseline)
    a,b=[torch.autograd.grad(x,model.backbone.proj.weight)[0] for x in (baseline,pieces)]
    torch.testing.assert_close(a,b)
    assert a.norm()>0
    anchors=[]
    for step in range(20):
        texts,comparisons=plan_views(['a'],pool,cfg,216,0,step)
        view=texts[comparisons[0][0]]
        anchors.append(view)
        assert 'a body' not in view or view.endswith('a body')
    assert len(set(anchors))>3 and any('a body' not in t for t in anchors)


def test_text_support_rejects_reserved_group_or_unknown_supervision():
    bank={'cards':{'a':{'text':'alpha','active_peers':[]}},'label_order':['a']}
    rows=[dict(id='u',text='alpha',audio_sha256='h',group='g')]
    args=(bank,{'cards':[dict(id='a',examples=rows)]},{'u':dict(positive='a',audio_sha256='h')},{'u':'g'})
    assert bind_pool(*args,[],1)['a']['examples']==rows
    with pytest.raises(ValueError,match='outside eligible'):
        bind_pool(*args,[dict(id='other',source_group='g',audio_sha256='other')],1)
