"""Compile edited source rules with the endpoint processor and measure real TRAIN lengths."""
import argparse
import json
from pathlib import Path

import numpy as np

from multimodal_jev.card_label_overlay import label_suffix
from multimodal_jev.audio_policy import load_audio
from multimodal_jev.baseline import file_hash
from multimodal_jev.context_decision_contract import encode_context_request
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.single_card_forward import request
from multimodal_jev.stage1_layout_cache import split_text
from tools.reports.build_stage2_contract_select import load, pinned


def prepare(entry, source, endpoint, projection, evaluation, design, output):
    from transformers import Qwen3ASRProcessor
    cfg = load(entry/'config.json')
    base = entry/'frozen'
    cards = pinned(base/'targets/cards.json', cfg['cards_sha'])
    pin = pinned(base/'optimizer-buckets.json', cfg['buckets_sha'])['projected_audio']
    frames = pinned(projection, pin['sha256'])['entries']
    receipt = load(source/'receipt.json')
    pairs = pinned(source/'pairs.json', receipt['pairs_sha256'])
    rules = pinned(source/'rules.json', receipt['rules_sha256'])
    panel = pinned(entry/'panel.json', cfg['panel_sha'])
    rows = {r['id']: r for r in panel['rows'][:panel['hold_offset']]}
    if (not pairs.keys() <= rows.keys() or receipt['stage1'] != panel['source_policy']
            or receipt['stage1'] != load(endpoint/'MANIFEST.json')['policy_id']):
        raise ValueError('source TRAIN view or endpoint changed')
    single = load(evaluation)['macros']['NATIVE_SEAL_CONTAINER_CONFIG']['single_card']
    witness = single['witness']
    if file_hash(witness['path']) != witness['sha256']:
        raise ValueError('compilation witness changed')
    audio = load_audio(witness['path'], None)
    processor = Qwen3ASRProcessor.from_pretrained(str(endpoint/'processor'), local_files_only=True)
    tiles = {}
    for index,label in enumerate(cards['labels']):
        rule = rules[label]
        suffix = label_suffix(rule['confusable_labels'], rule['excludes'])
        if not rule['text'].endswith(suffix):
            raise ValueError('rule text differs from its declared labels')
        old = rule['text'].removesuffix(suffix)
        original = request(dict(id=label,definition=old), (), cards['config'])
        plain,_ = encode_context_request(processor,original,audio,**single['encoding'])
        before,after,_ = split_text(plain['input_ids'][0],single['encoding']['audio_token_id'])
        bound = cards['catalog'][cards['arms']['rules'][index]]
        if bound['id'] != label or before != bound['prefix'] or after != bound['suffix']:
            raise ValueError('canonical source request differs from the frozen business card')
        req = request(dict(id=label, definition=old+suffix), (), cards['config'])
        batch, pos = encode_context_request(processor, req, audio, **single['encoding'])
        pre, post, _ = split_text(batch['input_ids'][0], single['encoding']['audio_token_id'])
        if pos.numel() != 1:
            raise ValueError('single readout required')
        tiles[label] = (pre, post)
    lengths = {}
    for uid, pair in pairs.items():
        y, neg = pair['positive'], pair['negative']
        if (y != rows[uid]['intent'] or not neg or y in neg or len(set(neg)) != len(neg)
                or any(n not in rules[y]['confusable_labels'] or y not in rules[n]['excludes'] for n in neg)
                or frames[uid][3] != rows[uid]['audio_sha256']):
            raise ValueError('invalid recording or contract side')
        lengths[uid] = max(sum(map(len, tiles[k])) for k in [y, *neg]) + frames[uid][4]
    sizes = np.array(list(lengths.values()))
    bounds = np.quantile(sizes, design['bucket_quantiles'], method='higher').tolist()
    if max(lengths.values()) > single['encoding']['max_tokens'] or len(set(bounds)) != len(bounds):
        raise ValueError('invalid or overlength bucket layout')
    counts = np.bincount(np.searchsorted(bounds, sizes), minlength=len(bounds)+1).tolist()
    output.mkdir(parents=True, exist_ok=True)
    commit_json(output/'layout.json', dict(tiles=tiles, lengths=lengths, bounds=bounds, counts=counts,
                stage1=receipt['stage1'], rules_sha256=receipt['rules_sha256'], pairs_sha256=receipt['pairs_sha256'],
                config_sha256=file_hash(entry/'config.json'), projected_sha256=pin['sha256']))
    print(dict(bounds=bounds, counts=counts, min=int(sizes.min()), max=int(sizes.max())), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('entry','source','endpoint','projection','evaluation','design','output'):
        ap.add_argument(key, type=Path)
    a = ap.parse_args()
    prepare(a.entry,a.source,a.endpoint,a.projection,a.evaluation,load(a.design)['microbatch_probe'],a.output)
