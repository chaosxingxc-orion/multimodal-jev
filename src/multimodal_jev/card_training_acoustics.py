"""One frozen acoustic forward per distinct recording in a local Stage1 update."""
import torch
from torch.nn import functional as F

from .context_audio_collate import collate_card_text

ENGINE = 'unique_recording_v1'


def collate_projected(rows, policy_id, *, decision_token_id, audio_token_id, pad_token_id, **_):
    """Combine read-only prepared frames with current rule tokens."""
    ids = [row['inputs']['input_ids'] for row in rows]
    frames = [row['inputs']['projected_audio'] for row in rows]
    positions = [row['positions'] for row in rows]
    sizes = [x.shape[-1] for x in ids]
    width = max(sizes)
    for row, tokens, projected, marker in zip(rows, ids, frames, positions, strict=True):
        sound = (tokens[0] == audio_token_id).nonzero().flatten()
        if (row['policy_id'] != policy_id or projected.dtype != torch.bfloat16
                or projected.ndim != 2 or sound.numel() != len(projected) or not len(sound)
                or not torch.equal((tokens == decision_token_id).nonzero()[:, 1][None], marker)
                or int(sound[-1]) >= int(marker[0, 0])):
            raise ValueError('projected audio must match the original post-audio decision layout')
    tokens = torch.cat([F.pad(t, (0, width-size), value=pad_token_id) for t, size in zip(ids, sizes, strict=True)])
    positions_ids = torch.arange(width).expand(len(rows), -1)
    mask = positions_ids < torch.tensor(sizes)[:, None]
    owners, index, offsets, locations = [], {}, [], []
    start = 0
    for projected in frames:
        key = id(projected)
        if key not in index:
            index[key] = len(owners)
            owners.append(projected)
            offsets.append(torch.arange(start, start+len(projected)))
            start += len(projected)
        locations.append(offsets[index[key]])
    return dict(input_ids=tokens, attention_mask=mask.long(), position_ids=positions_ids.masked_fill(~mask, 0),
                projected_audio=torch.cat(owners), audio_owner_tokens=torch.cat(locations)), torch.cat(positions)


def collate(rows, policy_id, *, speech_features=False, **options):
    packed, positions = collate_card_text(rows, policy_id=policy_id, **options)
    by_owner, owners, offsets, gathers = {}, [], [], []
    lengths, row_owners = [], []
    total = 0
    for row in rows:
        x = row['inputs']
        f, m = x['input_features'], x['input_features_mask']
        key = (id(f), id(m))
        if key not in by_owner:
            by_owner[key] = len(owners)
            owners.append((f, m))
            count = int((x['input_ids'] == options['audio_token_id']).sum())
            offsets.append(torch.arange(total,total+count))
            total += count
            lengths.append(count)
        gathers.append(offsets[by_owner[key]])
        row_owners.append(by_owner[key])
    width = max(f.shape[-1] for f, _ in owners)
    for i, key in enumerate(('input_features','input_features_mask')):
        packed[key] = torch.cat([F.pad(v[i], (0,width-v[i].shape[-1])) for v in owners])
    packed['audio_owner_tokens'] = torch.cat(gathers)
    if speech_features:
        # Lengths are known on CPU. Form a padded gather once to pool without device sync.
        lengths = torch.tensor(lengths)
        pos = torch.arange(int(lengths.max()))[None, :]
        mask = pos < lengths[:, None]
        packed['speech_token_index'] = ((lengths.cumsum(0) - lengths)[:, None] + pos).masked_fill(~mask, 0)
        packed['speech_token_mask'] = mask
        packed['speech_row_owners'] = torch.tensor(row_owners)
    return packed, positions


def collate_audio_only(rows, policy_id, template, **options):
    """Append one no-rule audio row per distinct recording in this microbatch."""
    prefix, suffix = template
    audio_token, marker = options['audio_token_id'], options['decision_token_id']
    owners, lookup, speech = [], {}, []
    for row in rows:
        inp = row['inputs']
        key = (id(inp['projected_audio']) if 'projected_audio' in inp else
               (id(inp['input_features']), id(inp['input_features_mask'])))
        if key not in lookup:
            lookup[key] = len(speech)
            sound = inp['input_ids'][inp['input_ids'] == audio_token]
            ids = torch.cat((prefix, sound, suffix))[None, :]
            pos = (ids[0] == marker).nonzero().T.contiguous()
            if pos.shape != (1, 1) or int(pos[0, 0]) < len(prefix) + len(sound):
                raise ValueError('audio-only template requires one marker after the audio')
            speech.append(dict(request_id='audio-only:' + row['request_id'], policy_id=policy_id,
                               positions=pos, inputs=dict(inp, input_ids=ids, attention_mask=torch.ones_like(ids))))
        owners.append(lookup[key])
    collator = collate_projected if 'projected_audio' in rows[0]['inputs'] else collate
    packed, positions = collator(rows + speech, policy_id, **options)
    packed['speech_only_rows'] = torch.tensor(owners, dtype=torch.long)
    packed['speech_only_audio_mask'] = ((packed['input_ids'][len(rows):] == audio_token)
                                        & packed['attention_mask'][len(rows):].bool())
    return packed, positions


def frozen_frames(backbone, features, mask):
    tower, projector = backbone.audio_tower, backbone.multi_modal_projector
    if (tower.training or projector.training or
            any(p.requires_grad for m in (tower,projector) for p in m.parameters())):
        raise ValueError('acoustic reuse requires a deterministic frozen tower and projector')
    with torch.no_grad():
        return backbone.get_audio_features(features, mask, return_dict=True).pooler_output


def pool_speech(frames, index, mask):
    padded = frames.index_select(0, index.flatten()).reshape(*index.shape, frames.shape[-1])
    return (padded.float().masked_fill(~mask[..., None], 0).sum(1)
            / mask.sum(1, keepdim=True)).to(frames.dtype)


def hidden(backbone, inputs, *, return_speech=False):
    with torch.no_grad():
        unique = inputs.get('projected_audio')
        if unique is None:
            unique = frozen_frames(backbone, inputs['input_features'], inputs['input_features_mask'])
        audio = unique.index_select(0,inputs['audio_owner_tokens'])
        if return_speech:
            pooled = pool_speech(unique, inputs['speech_token_index'], inputs['speech_token_mask'])
    ids=inputs['input_ids']
    embeds=backbone.get_input_embeddings()(ids)
    placeholders=backbone.get_placeholder_mask(ids,embeds,audio)
    states = backbone(inputs_embeds=embeds.masked_scatter(placeholders,audio),
                    position_ids=inputs['position_ids'],attention_mask=inputs['attention_mask'],
                    use_cache=False,return_dict=True).last_hidden_state
    return (states, pooled) if return_speech else states


def release_frozen_tower(backbone):
    modules = (backbone.audio_tower, backbone.multi_modal_projector)
    if any(p.requires_grad for m in modules for p in m.parameters()):
        raise ValueError('prepared projections require frozen acoustic parameters')
    backbone.audio_tower = None
    backbone.multi_modal_projector = None
