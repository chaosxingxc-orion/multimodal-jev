"""Source-only text views and per-class Stage2 contrast on tied vocabulary logits."""
import math
import random

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .card_attention_groups import by_length
from .card_label_overlay import contrast_query


def validate(cfg):
    for field in ('shots', 'negative_cards', 'row_cap', 'max_tokens'):
        if type(cfg[field]) is not int or cfg[field] < 1:
            raise ValueError('invalid text auxiliary setting: '+field)
    if type(cfg['hint_count']) is not int or cfg['hint_count'] < 0:
        raise ValueError('invalid text hint count')
    if not 0 < cfg['query_fraction'] < 1:
        raise ValueError('sample both query-only and augmented-card views')
    if not all(math.isfinite(cfg[k]) and cfg[k] > 0 for k in ('temperature','weight')):
        raise ValueError('expected positive text temperature and weight')


def bind_pool(bank, examples, support, groups, reserved, shots):
    blocked_groups = {r['source_group'] for r in reserved}
    blocked_ids = {r['id'] for r in reserved}
    blocked_hashes = {r['audio_sha256'] for r in reserved}
    cards = {r['id']:r for r in examples['cards']}
    if set(cards) != set(bank['label_order']) or len(cards)!=len(examples['cards']):
        raise ValueError('source card inventory mismatch')
    pool = {}
    for label, rule in bank['cards'].items():
        rows = cards[label]['examples']
        for e in rows:
            match = support.get(e['id'],{})
            if (match.get('positive') != label or match.get('audio_sha256') != e['audio_sha256']
                    or groups.get(e['id']) != e['group'] or e['group'] in blocked_groups
                    or e['id'] in blocked_ids or e['audio_sha256'] in blocked_hashes or not e['text'].strip()):
                raise ValueError('text example outside eligible source TRAIN')
        if (len({e['group'] for e in rows})!=len(rows) or len({e['text'] for e in rows})!=len(rows)
                or len(rows)<shots):
            raise ValueError('insufficient distinct examples for '+label)
        peers = rule['active_peers']
        if len(set(peers))!=len(peers) or label in peers or set(peers)-set(cards):
            raise ValueError('invalid semantic neighbors')
        pool[label] = dict(body=rule['text'], peers=peers, examples=rows)
    return pool


def partition_classes(labels, world, rank, pool):
    # Give each class to the owner of its first audio anchor. Empty ranks never own a loss.
    owners = {}
    for i,label in enumerate(labels):
        if pool[label]['peers']:
            owners.setdefault(label,i % world)
    return [k for k,r in owners.items() if r==rank], len(owners)


def plan_views(labels, pool, cfg, seed, epoch, step):
    texts, indices, comparisons = [], {}, []
    def add(text):
        if text not in indices:
            indices[text] = len(texts)
            texts.append(text)
        return indices[text]
    for label in labels:
        row = pool[label]
        rng = random.Random(f'{seed}:{epoch}:{step}:{label}')
        peers = row['peers']
        rivals = rng.sample(peers,min(len(peers),cfg['negative_cards']))
        if rng.random() < cfg['query_fraction']:
            view = rng.choice(row['examples'])['text']
        else:
            view = contrast_query(row['body'],row['examples'],peers,rng=rng,shots=cfg['shots'],
                                  peer_count=min(len(peers),cfg['hint_count']))
        # All candidates use the same original-card format.
        comparisons.append((add(view),[add(pool[k]['body']) for k in [label,*rivals]]))
    return texts, comparisons


def text_loss(model, tokenizer, texts, comparisons, cfg, denominator, device):
    if not comparisons:
        return torch.zeros((),device=device)
    vectors = encode_text_views(model, tokenizer, texts, cfg, device)
    terms = []
    for anchor,candidates in comparisons:
        scores = torch.stack([vectors[k] for k in candidates]) @ vectors[anchor] / cfg['temperature']
        terms.append(-scores.log_softmax(0)[0])
    return torch.stack(terms).sum()/denominator


def encode_text_views(model, tokenizer, texts, cfg, device):
    embed = model.backbone.get_input_embeddings()
    sequences = tokenizer(texts,add_special_tokens=False)['input_ids']
    lengths = [len(ids) for ids in sequences]
    if min(lengths)<1 or max(lengths)>cfg['max_tokens']:
        raise ValueError('invalid text-only input length')
    order = sorted(range(len(texts)), key=lengths.__getitem__)
    vectors = {}
    def encode(ids,mask,pos,last):
        with by_length(contiguous=True):
            h = model.backbone(inputs_embeds=embed(ids),attention_mask=mask,position_ids=pos,
                               use_cache=False,return_dict=True).last_hidden_state
        h = h[torch.arange(len(ids),device=ids.device),last]
        return F.normalize(F.linear(h,embed.weight).float(),dim=-1)
    for begin in range(0,len(order),cfg['row_cap']):
        block = order[begin:begin+cfg['row_cap']]
        lens = torch.tensor([lengths[i] for i in block],device=device)
        ids = torch.tensor([sequences[i]+[tokenizer.pad_token_id]*(lengths[block[-1]]-lengths[i]) for i in block],
                           device=device)
        pos = torch.arange(ids.shape[1],device=device).expand_as(ids)
        mask = (pos<lens[:,None]).long()
        values = checkpoint(encode,ids,mask,pos.masked_fill(mask==0,0),lens-1,use_reentrant=False)
        vectors.update(zip(block,values.unbind(),strict=True))
    return torch.stack([vectors[i] for i in range(len(texts))])
