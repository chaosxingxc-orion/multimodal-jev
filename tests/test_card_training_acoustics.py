import torch
from torch import nn
from types import SimpleNamespace
from multimodal_jev.card_training_acoustics import collate,hidden
from multimodal_jev.context_audio_collate import collate_context_audio

def test_card_training_dedup_retains_order_padding_and_gradients():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_tower=nn.Identity()
            self.multi_modal_projector=nn.Identity()
            self.embed=nn.Embedding(16,1)
            self.scale=nn.Parameter(torch.tensor(0.2))
        def get_input_embeddings(self):return self.embed
        def get_audio_features(self,x,m,return_dict):
            return SimpleNamespace(pooler_output=torch.cat([r[0,:int(w.sum()):8] for r,w in zip(x,m)])[:,None])
        def get_placeholder_mask(self,ids,emb,sound):return (ids==8).unsqueeze(-1)
        def forward(self,inputs_embeds,**kw):return SimpleNamespace(last_hidden_state=self.scale*inputs_embeds.cumsum(1))
    model=Model().eval()
    owners=[(torch.arange(100).float()[None,None,:]+i,(torch.arange(100)<n)[None].long()) for i,n in [(1,8),(2,16)]]
    rows=[]
    for i,j in enumerate((1,0,1,0)):
        f,m=owners[j];ids=torch.tensor([[2+i,*([8]*(j+1)),9]])
        rows.append(dict(request_id=str(i),policy_id='p',positions=torch.tensor([[ids.numel()-1]]),inputs=dict(
            input_ids=ids,attention_mask=torch.ones_like(ids),input_features=f,input_features_mask=m)))
    opts=dict(audio_token_id=8,decision_token_id=9,pad_token_id=0,audio_chunk_size=100,audio_infer_window=100)
    base,pos=collate_context_audio(rows,policy_id='p',**opts);new,pos2=collate(rows,policy_id='p',**opts)
    assert new['input_features'].shape[0]==2 and torch.equal(pos,pos2)
    x=model.embed(base['input_ids']);a=model.get_audio_features(base['input_features'],base['input_features_mask'],True).pooler_output
    ref=model(x.masked_scatter((base['input_ids']==8).unsqueeze(-1),a)).last_hidden_state
    out=hidden(model,new)
    assert torch.equal(ref,out)
    for a,b in zip(torch.autograd.grad(ref.sum(),model.parameters()),torch.autograd.grad(out.sum(),model.parameters())):
        assert torch.equal(a,b)


def test_audio_only_vectors_are_shared_between_cards_and_train_the_backbone():
    from multimodal_jev.card_training_acoustics import collate_audio_only, release_frozen_tower
    from multimodal_jev.context_decision_model import ContextDecisionModel
    from multimodal_jev.context_linear_readout import LinearMarkerReadout

    class Backbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.audio_tower = nn.Identity()
            self.multi_modal_projector = nn.Identity()
            self.embedding = nn.Embedding(16, 2)
            self.scale = nn.Parameter(torch.tensor([[1., 2.], [3., 4.]]))
            self.owner_counts = []

        def get_input_embeddings(self):
            return self.embedding

        def get_audio_features(self, features, mask, return_dict):
            self.owner_counts.append(len(features))
            audio = features[:, :2, 0]
            return SimpleNamespace(pooler_output=audio)

        def get_placeholder_mask(self, ids, embeds, audio):
            return (ids == 8).unsqueeze(-1)

        def forward(self, inputs_embeds, **kwargs):
            return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1) @ self.scale)

    features = torch.ones((1, 2, 100), dtype=torch.bfloat16)
    mask = (torch.arange(100)[None] < 8).long()
    options = dict(audio_token_id=8, decision_token_id=9, pad_token_id=0,
                   audio_chunk_size=100, audio_infer_window=100)
    rows = []
    for uid, card in enumerate((2, 3)):
        ids = torch.tensor([[card, 8, 9]])
        rows.append(dict(request_id=str(uid), policy_id='policy', positions=torch.tensor([[2]]),
                         inputs=dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                                     input_features=features, input_features_mask=mask)))
    backbone = Backbone().eval()
    model = ContextDecisionModel(backbone, LinearMarkerReadout(2), 9).bfloat16().eval()
    packed, positions = collate_audio_only(rows, 'policy', (torch.tensor([1]), torch.tensor([9])), **options)
    logits, vectors = model(packed, positions, return_logits=True, return_speech=True)
    torch.testing.assert_close(vectors[0], vectors[1])
    assert logits.shape == (2, 1)
    assert backbone.owner_counts == [1]
    vectors[:, 0].sum().backward()
    assert backbone.scale.grad.abs().sum() > 0

    # The cache contains frozen audio frames. Both losses must still reach the language backbone.
    frames = features[0, :2, 0].reshape(1, -1).bfloat16()
    projected = [dict(row, inputs=dict(input_ids=row['inputs']['input_ids'], projected_audio=frames))
                 for row in rows]
    baseline_grad = backbone.scale.grad.clone()
    backbone.scale.grad = None
    release_frozen_tower(backbone)
    packed, positions = collate_audio_only(projected, 'policy', (torch.tensor([1]), torch.tensor([9])), **options)
    actual, provided = model(packed, positions, return_logits=True, return_speech=True)
    torch.testing.assert_close(provided, vectors, atol=0, rtol=0)
    torch.testing.assert_close(actual, logits, atol=0, rtol=0)
    assert backbone.owner_counts == [1]
    provided[:, 0].sum().backward()
    torch.testing.assert_close(backbone.scale.grad, baseline_grad, atol=0, rtol=0)
