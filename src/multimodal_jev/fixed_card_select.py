"""Fixed-card paired reward: independent member correctness and controlled probability change."""
from collections import Counter
import math
import torch


def bind_candidates(pool, ordinary, labels, spec):
    """Pin sampled alternatives to actual ordinary anchors without changing their population."""
    validate_objective(spec)
    if len(set(labels)) != len(labels):
        raise ValueError('card labels must be unique')
    options, speakers = pool['candidates'], pool['recordings']
    cells, bindings, sources, coverage = set(), {}, {}, Counter()
    for uid in sorted(ordinary.keys() & options.keys()):
        base=speakers[uid]; g=ordinary[uid]['gold']
        if base['label']!=labels[g] or base['audio_sha256']!=ordinary[uid]['audio_sha256']:
            raise ValueError('replacement anchor differs from the ordinary target')
        pairs=[]
        seen = set()
        for q in options[uid]:
            other=speakers[q['id']]; rel,sp=q['cell'].split(':')
            flip=rel=='boundary'; peer=q['peer']
            if (q['cell'] not in spec['required_cells'] or q['id'] in seen or not base['speaker'] or not other['speaker'] or
                q['proof'] not in {'exact': {'same_words'}, 'equivalent': {'neutral_slot', 'neutral_edge'},
                                   'boundary': {'opposed_cue'}}.get(rel, ()) or rel not in ('exact','equivalent','boundary') or sp not in ('same','different') or
                (sp=='same')!=(base['speaker']==other['speaker']) or base['channel']!=other['channel'] or
                base['audio_sha256']==other['audio_sha256'] or (base['label']!=other['label'])!=flip or
                (flip and peer!=other['label']) or peer==base['label']):
                raise ValueError('fixed-card pair has invalid relation or speaker')
            # One known-positive card, optionally an independently admitted competitive card.
            seen.add(q['id'])
            cols=[g] if peer is None else [g,labels.index(peer)]
            pairs.append(dict(id=q['id'],columns=cols,flip=flip,cell=q['cell']))
            cells.add(q['cell']); coverage[q['cell']]+=1
            sources[q['id']]={'audio_sha256':other['audio_sha256']}
        bindings[uid]=pairs
    if not bindings or not set(spec['required_cells'])<=cells:
        raise ValueError('insufficient speaker/semantic coverage in ordinary training anchors')
    return dict(anchors=bindings,partners=sources,cells=dict(coverage))


def validate_objective(c):
    if set(c)!={'member','invariance','boundary','margin','weight_in_card_units','space','required_cells'} or c['space']!='raw_sigmoid':
        raise ValueError('unsupported fixed-card Select objective')
    cells = {f'{rel}:{person}' for rel in ('exact','equivalent','boundary') for person in ('same','different')}
    if not c['required_cells'] or not set(c['required_cells']) <= cells:
        raise ValueError('invalid required speaker and semantic cells')
    if any(not math.isfinite(c[k]) or c[k]<=0 for k in ('member','invariance','boundary','weight_in_card_units')) or not 0<c['margin']<1:
        raise ValueError('invalid fixed-card reward coefficients')


def pair_cost(logits, items, n, spec):
    """Each cell is one sampled intervention (average within cell, then across populated cells).
    Columns after the ordinary slate are real actor logits on replacement recordings.
    """
    validate_objective(spec)
    extra = logits.shape[1] - n
    names = ('member', 'invariance', 'boundary')
    # Build one small CPU layout per microbatch. The device computes the three
    # terms for all pairs in parallel. Padding receives zero mass.
    layout = []
    for item in items:
        pairs = item['select_pairs']
        counts = Counter(q['cell'] for q in pairs)
        row = []
        for pair in pairs:
            cols = pair['columns']
            if not cols or any(c < 0 or c >= n for c in cols):
                raise ValueError('replacement card is outside the ordinary slate')
            weight = 1. / (len(counts) * counts[pair['cell']] * len(cols))
            row.extend((col, int(j == 0), int(pair['flip']), weight) for j, col in enumerate(cols))
        layout.append(row)
    if logits.ndim != 2 or len(items) != len(logits) or max(map(len, layout)) != extra:
        raise ValueError('replacement logits and paired targets differ')
    if extra:
        encoded = logits.new_tensor([row + [(0, 0, 0, 0)] * (extra-len(row)) for row in layout],
                                    dtype=torch.float32)
        cols, y, flip, weight = encoded.unbind(-1)
        p = logits.float().sigmoid()
        a, b = p[:, :n].gather(1, cols.long()), p[:, n:]
        target = torch.where(flip.bool(), 1-y, y)
        member = ((a-y).square() + (b-target).square()) * .5
        delta = a-b
        invariance = (1-flip) * delta.square()
        boundary = flip * (spec['margin'] - (2*y-1)*delta).relu().square()
        components = {k: (v*weight).sum(-1) for k,v in zip(names, (member, invariance, boundary))}
    else:
        components = dict.fromkeys(names, logits[:, 0].float()*0)
    cost = sum(spec[k]*v for k,v in components.items()) * (spec['weight_in_card_units']/n)
    return cost, components
