"""Prepare assigned immutable acoustic shards before training. One worker per device."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch
from torch.nn.functional import pad

from multimodal_jev.asr import load_runtime
from multimodal_jev.baseline import file_hash
from multimodal_jev.card_acoustic_pack import PackedAcoustics
from multimodal_jev.card_training_acoustics import frozen_frames
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_runtime_storage import require_training_storage
from multimodal_jev.projected_audio_pack import SCHEMA, write_part


def worker(c, root, ordinal, parts):
    torch.set_num_threads(c['cpu_threads'])
    torch.npu.set_device(ordinal)
    torch.use_deterministic_algorithms(True)
    device = torch.device('npu', ordinal)
    from multimodal_jev.span_runtime_profile import configure_actor_profile, SHORT_AUDIO_PROFILE
    from multimodal_jev.span_batch_candidate_runtime import install_fixed_linears
    configure_actor_profile(SHORT_AUDIO_PROFILE)
    _, base = load_runtime(c['model'], device, 'bfloat16')
    backbone = base.model
    backbone.requires_grad_(False)
    for module in (backbone.audio_tower, backbone.multi_modal_projector):
        if not install_fixed_linears(module, shared_splits=True):
            raise ValueError('missing frozen actor projections')
    source = json.loads(Path(c['source']['path']).read_bytes())
    roster = {uid: {'audio_sha256': row[3]} for uid, row in source['entries'].items()}
    pack = PackedAcoustics(c['source'], roster, source['token'])
    def project(items):
        width = max(row['input_features'].shape[-1] for row in items)
        args = [torch.cat([pad(row[k], (0, width-row[k].shape[-1])) for row in items]).to(device)
                for k in ('input_features', 'input_features_mask')]
        result = frozen_frames(backbone, *args).cpu()
        return result.split([row['input_ids'].numel() for row in items])
    checked = 0
    for part, ids in parts:
        proof = root/f'part-{part}.json'
        if proof.exists():
            row = json.loads(proof.read_bytes())
            if set(row['entries']) != set(ids) or file_hash(root/f'part-{part}.bin') != row['sha256']:
                raise ValueError(f'previously committed projection part changed: {part}')
            continue
        ordered = sorted(ids, key=lambda uid: (pack.entries[uid][6], uid))
        def rows():
            nonlocal checked
            for start in range(0, len(ordered), c['batch_recordings']):
                group = ordered[start:start+c['batch_recordings']]
                raw = [pack.read(uid) for uid in group]
                values = project(raw)
                # Witness at both length extremes in each shard, against the single-audio path.
                for i, (uid, value) in enumerate(zip(group, values, strict=True)):
                    if start+i in (0, len(ordered)-1):
                        if not torch.equal(project([raw[i]])[0], value):
                            raise ValueError(f'batched acoustic projection differs from native: {uid}')
                        checked += 1
                    yield uid, pack.entries[uid], value
        write_part(root, part, rows())
        print(f'device {ordinal} committed part {part}', flush=True)
    return checked


def run(c, root):
    import os
    import subprocess
    import sys

    require_training_storage(root)
    root.mkdir(exist_ok=True)
    from multimodal_jev.policy_identity import checkpoint_identity
    if checkpoint_identity(c['model'])[0] != c['binding']['base_id']:
        raise ValueError('projection base changed')
    index = Path(c['source']['path'])
    if file_hash(index) != c['binding']['source_sha256']:
        raise ValueError('projection source index changed')
    source = json.loads(index.read_bytes())
    shards = {}
    for uid, row in source['entries'].items():
        shards.setdefault(row[0], []).append(uid)
    first, width = c['node_index'], c['node_count']
    parts = sorted(shards.items())[first::width]
    world = c['devices']
    if type(world) is not int or world < 1 or type(c['batch_recordings']) is not int or c['batch_recordings'] < 1:
        raise ValueError('positive projection batch and device counts required')
    def start(ordinal):
        subprocess.run([sys.executable, '-B', __file__, str(root/'config.json'), str(root), str(ordinal)],
                       check=True, env=os.environ.copy())
    if not (root/'config.json').exists():
        commit_json(root/'config.json', c)
    elif json.loads((root/'config.json').read_bytes()) != c:
        raise ValueError('cannot resume a different projection job')
    with ThreadPoolExecutor(max_workers=world) as pool:
        list(pool.map(start, range(world)))
    entries, manifest = {}, {}
    for part, _ in parts:
        row = json.loads((root/f'part-{part}.json').read_bytes())
        entries.update(row['entries'])
        manifest[f'part-{part}.bin'] = dict(size=row['size'],sha256=row['sha256'])
    if entries.keys() != {uid for _, ids in parts for uid in ids}:
        raise ValueError('incomplete projected TRAIN shard')
    commit_json(root/'index.json', dict(schema=SCHEMA, binding=c['binding'], token=source['token'],
                                       entries=entries, parts=manifest))
    return dict(path=str(root/'index.json'), sha256=file_hash(root/'index.json'),
                binding=c['binding'], population=len(entries), parts=len(manifest))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('ordinal', type=int)
    args = parser.parse_args()
    c = json.loads(args.config.read_bytes())
    index = json.loads(Path(c['source']['path']).read_bytes())
    shards = {}
    for uid, row in index['entries'].items():
        shards.setdefault(row[0], []).append(uid)
    node = sorted(shards.items())[c['node_index']::c['node_count']]
    worker(c, args.output, args.ordinal, node[args.ordinal::c['devices']])
