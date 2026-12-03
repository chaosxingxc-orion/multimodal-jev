"""Read and write immutable BF16 outputs of the frozen acoustic tower and projector."""
import hashlib
import json
from pathlib import Path

import torch

from .baseline import file_hash
from .local_checkpoint import commit_file, commit_json

SCHEMA = 'jev-projected-audio-v1'


def binding(training, source, image):
    return dict(base_id=training['base_id'], source_sha256=source['sha256'],
                image=image, dtype='bfloat16', acoustic_runtime='actor_bf16_fixed128x8_internal_off_v1')


def write_part(root, part, rows):
    dest = root/f'part-{part}.bin'
    entries = {}

    def write(stream):
        for uid, source, value in rows:
            if (value.dtype != torch.bfloat16 or value.ndim != 2 or value.shape[0] != source[4]
                    or not torch.isfinite(value).all()):
                raise ValueError(f'invalid projection: {uid}')
            raw = memoryview(value.contiguous().view(torch.uint8).numpy()).cast('B')
            entries[uid] = [part, stream.tell(), len(raw), source[3], len(value),
                            value.shape[1], hashlib.sha256(raw).hexdigest()]
            stream.write(raw)

    commit_file(dest, write)
    commit_json(root/f'part-{part}.json', dict(entries=entries, size=dest.stat().st_size, sha256=file_hash(dest)))


class ProjectedAudioPack:
    def __init__(self, pin, population, token, *, allow_subset=False):
        self.path = Path(pin['path'])
        if file_hash(self.path) != pin['sha256']:
            raise ValueError('projected audio index changed')
        index = json.loads(self.path.read_bytes())
        self.entries, self.token = index['entries'], token
        if (index['schema'] != SCHEMA or index['binding'] != pin['binding'] or index['token'] != token
                or not (population.keys() <= self.entries.keys() if allow_subset else
                        population.keys() == self.entries.keys())
                or any(self.entries[uid][3] != row['audio_sha256'] for uid, row in population.items())):
            raise ValueError('projected audio is for a different model, runtime or recording population')
        self.parts = {}
        from threading import Lock
        self.lock = Lock()

    def read(self, uid):
        part, offset, size, _, count, width, sha = self.entries[uid]
        with self.lock:
            if part not in self.parts:
                path = self.path.parent/f'part-{part}.bin'
                self.parts[part] = torch.from_file(str(path), size=path.stat().st_size, dtype=torch.uint8)
            raw = self.parts[part].narrow(0, offset, size)
        if hashlib.sha256(memoryview(raw.numpy())).hexdigest() != sha:
            raise ValueError(f'projected tensor changed: {uid}')
        return dict(input_ids=torch.full((1, count), self.token, dtype=torch.long),
                    projected_audio=raw.view(torch.bfloat16).reshape(count, width))
