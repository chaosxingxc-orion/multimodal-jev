"""Apply frozen TRAIN card-specific equivalence to existing positive recording slots."""
from pathlib import Path
import json

from .baseline import file_hash


class PositiveEdges:
    def __init__(self, pin, population):
        path = Path(pin['path'])
        if file_hash(path) != pin['sha256']:
            raise ValueError('positive equivalence pool changed')
        pool = json.loads(path.read_bytes())
        self.by_anchor = {}
        for uid, row in pool['recordings'].items():
            source = population[uid]
            if (source['intent'] != row['label'] or source['audio_sha256'] != row['audio_sha256']
                    or source['role'] != 'learning' or source['official_split'] != 'train'
                    or source['known_pending_source']):
                raise ValueError('replacement belongs to a different TRAIN roster')
        for uid, candidates in pool['candidates'].items():
            peers = []
            a = pool['recordings'][uid]
            for opt in candidates:
                cell = opt['cell']
                if cell == 'boundary:different':
                    continue
                b = pool['recordings'][opt['id']]
                proofs = {'exact:different': ('same_words',), 'exact:same': ('same_words',),
                          'equivalent:different': ('neutral_edge', 'neutral_slot')}
                if (opt['proof'] not in proofs.get(cell, ()) or a['label'] != b['label']
                        or a['audio_sha256'] == b['audio_sha256'] or not a['speaker'] or not b['speaker']
                        or a['channel'] != b['channel']
                        or (a['speaker'] == b['speaker']) != cell.endswith(':same')):
                    raise ValueError('invalid positive replacement evidence')
                if opt['id'] not in peers:
                    peers.append(opt['id'])
            if peers:
                self.by_anchor[uid] = tuple(peers)

    def fill(self, anchor, fallback, epoch):
        peers = self.by_anchor.get(anchor, ())
        if not peers:
            return fallback
        start = epoch % len(peers)
        selected = (peers[start:] + peers[:start])[:len(fallback)]
        return (*selected, *tuple(fallback)[len(selected):])

    def mask(self, anchor, positives):
        valid = self.by_anchor.get(anchor, ())
        seen = set()
        mask = []
        for uid in positives:
            mask.append(uid in valid and uid not in seen)
            seen.add(uid)
        return tuple(mask)
