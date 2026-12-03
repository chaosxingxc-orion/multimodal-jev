"""Sample source-TRAIN support, independently of macro boundaries and rank assignment."""
from collections import defaultdict
import hashlib
import random


class PartnerPool:
    def __init__(self, rows):
        self.rows = rows
        self.members, self.incoming = defaultdict(list), defaultdict(list)
        for uid, row in sorted(rows.items()):
            label = row['positive']
            if not row['negative'] or label in row['negative'] or len(set(row['negative'])) != len(row['negative']):
                raise ValueError('invalid directed competitor set')
            self.members[label].append(uid)
            for rival in row['negative']:
                self.incoming[rival].append(uid)

    def epoch(self, anchors, seed, epoch):
        episodes = {}
        for uid, anchor in sorted(anchors.items()):
            row = self.rows[uid]
            y = row['positive']
            if y != anchor['positive'] or anchor['negative'] != row['negative']:
                raise ValueError('anchor does not match Stage1 evidence')
            rng = random.Random(hashlib.sha256(f'{seed}:{epoch}:{uid}'.encode()).digest())
            def draw(pool):
                if not pool:
                    return None
                # Uniform conditional draw excluding the anchor audio and aliases.
                for _ in range(8):
                    key = rng.choice(pool)
                    if self.rows[key]['audio_sha256'] != row['audio_sha256']:
                        return key
                candidates = [k for k in pool if self.rows[k]['audio_sha256'] != row['audio_sha256']]
                return rng.choice(candidates) if candidates else None
            pos, neg = draw(self.members[y]), draw(self.incoming[y])
            episodes[uid] = (pos, neg)
        return episodes


def episode_rows(uid, anchor, partners):
    y = anchor['positive']
    pos, neg = partners
    positives = [(uid,y)] + ([(pos,y)] if pos is not None else [])
    negatives = [(uid,k) for k in anchor['negative']] + ([(neg,y)] if neg is not None else [])
    return positives, negatives


def epoch_view(anchors, support, pack, tiles, seed, epoch, limit):
    partners = support.epoch(anchors,seed,epoch)
    rows = {u:episode_rows(u,anchor,partners[u]) for u,anchor in anchors.items()}
    sizes = {k:sum(map(len,tile)) for k,tile in tiles.items()}
    lengths = {u:max(pack.entries[r][4]+sizes[k] for side in sides for r,k in side) for u,sides in rows.items()}
    if max(lengths.values()) > limit:
        raise ValueError('source partner exceeds context limit')
    return rows,lengths


def pack_rows(sides):
    widths = [(len(p),len(n)) for p,n in sides]
    flat = [pair for episode in sides for side in episode for pair in side]
    unique = list(dict.fromkeys(flat)); indices = {k:j for j,k in enumerate(unique)}
    return widths, unique, [indices[k] for k in flat]
