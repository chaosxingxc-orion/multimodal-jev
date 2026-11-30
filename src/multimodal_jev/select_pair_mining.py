"""Prioritize already verified TRAIN replacements by frozen single-card scores."""
from collections import defaultdict
import math


def pair_tails(pool, clean, probabilities, labels, policy):
    tails = (policy['hard_tail_fraction'], policy['stable_tail_fraction'])
    if any(not 0 < t < 1 for t in tails) or sum(tails) > 1:
        raise ValueError('invalid disjoint Select tail fractions')
    cells = set(policy['equivalent_cells'])
    if not cells or not cells <= {'exact:same', 'exact:different', 'equivalent:different'}:
        raise ValueError('unsupported equivalence cell')
    ranked = defaultdict(dict)
    for uid, options in pool['candidates'].items():
        for edge in options:
            peer, cell = edge['id'], edge['cell']
            if cell not in cells:
                continue
            anchor, partner = pool['recordings'][uid], pool['recordings'][peer]
            proof = {'same_words'} if cell.startswith('exact:') else {'neutral_edge','neutral_slot'}
            if (edge['proof'] not in proof or anchor['label'] != partner['label']
                    or anchor['channel'] != partner['channel'] or not anchor['speaker'] or not partner['speaker']
                    or (anchor['speaker']==partner['speaker']) != cell.endswith(':same')
                    or anchor['audio_sha256']==partner['audio_sha256']
                    or any(k not in clean or clean[k]['intent']!=r['label'] or clean[k]['synthetic']
                           or clean[k]['audio_sha256']!=r['audio_sha256'] for k,r in ((uid,anchor),(peer,partner)))):
                raise ValueError('invalid per-card TRAIN equivalence evidence')
            col = labels.index(anchor['label'])
            a,b = probabilities[uid],probabilities[peer]
            if any(p[col] <= max(v for j,v in enumerate(p) if j!=col) for p in (a,b)):
                continue
            key = tuple(sorted((uid, peer)))
            # Use an orientation actually present in the pool. Count reciprocal edges once.
            record = (abs(a[col]-b[col]), uid, peer)
            by_pair = ranked[cell, col]
            by_pair[key] = min(by_pair.get(key, record), record)
    high, stable, support = set(), set(), {}
    for (cell,col), edges in sorted(ranked.items()):
        ordered = sorted(edges.values())
        n = len(ordered)
        # A singleton cell supplies evidence, but cannot define distinct tails.
        h, s = math.floor(n*tails[0]), math.floor(n*tails[1])
        high.update(uid for gap,uid,_ in ordered[n-h:] if gap > 0)
        stable.update(uid for _,uid,_ in ordered[:s])
        support[f'{cell}/{labels[col]}'] = dict(unique_pairs=n, high=h, stable=s)
    return high, stable-high, support
