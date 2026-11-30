"""Fixed-card paired reward: independent member correctness and controlled probability change."""
from collections import Counter
import math
import torch


def card_supervision(column, y, other, relation, proof):
    if (type(column) is not int or min(column, y, other) < 0
            or type(y) is not int or type(other) is not int or max(y, other) > 1
            or relation not in {'member_only', 'equivalent', 'boundary'}
            or (relation == 'boundary') != (y != other)
            or not isinstance(proof, str) or not proof):
        raise ValueError('invalid per-card supervision')
    return dict(column=column, member=y, partner_member=other, relation=relation, proof=proof)


def bind_candidates(pool, ordinary, labels, spec, *, require_coverage=True):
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
            # Labels here are exclusive. A proof tied to the gold card's
            # wording edit does not transfer to its exclusive competitor.
            seen.add(q['id'])
            evidence = [card_supervision(g, 1, int(not flip),
                        'boundary' if flip else 'equivalent', q['proof'])]
            if peer is not None:
                if flip:
                    rival = card_supervision(labels.index(peer), 0, 1, 'boundary', q['proof'])
                elif rel == 'exact':
                    rival = card_supervision(labels.index(peer), 0, 0, 'equivalent', 'same_words')
                else:
                    rival = card_supervision(labels.index(peer), 0, 0, 'member_only', 'exclusive_labels')
                evidence.append(rival)
            pairs.append(dict(id=q['id'],supervision=evidence,cell=q['cell']))
            cells.add(q['cell']); coverage[q['cell']]+=1
            sources[q['id']]={'audio_sha256':other['audio_sha256']}
        bindings[uid]=pairs
    if require_coverage and (not bindings or not set(spec['required_cells'])<=cells):
        raise ValueError('insufficient speaker/semantic coverage in ordinary training anchors')
    return dict(anchors=bindings,partners=sources,cells=dict(coverage))


def validate_objective(c):
    edge_mode = c.get('normalization') == 'global_valid_edges'
    shared = {'member','invariance','boundary','margin','space','required_cells'}
    extra = {'normalization','regression','cell_weights'} if edge_mode else {'weight_in_card_units'}
    if set(c)!=shared|extra or c['space']!='raw_sigmoid':
        raise ValueError('unsupported fixed-card Select objective')
    cells = {f'{rel}:{person}' for rel in ('exact','equivalent','boundary') for person in ('same','different')}
    if (not c['required_cells'] or len(set(c['required_cells'])) != len(c['required_cells'])
            or not set(c['required_cells']) <= cells):
        raise ValueError('invalid required speaker and semantic cells')
    if edge_mode and (set(c['cell_weights']) != {k for k in c['required_cells'] if not k.startswith('boundary:')}
            or not math.isclose(sum(c['cell_weights'].values()), 1.0) or any(
            not math.isfinite(w) or w<=0 for w in c['cell_weights'].values())):
        raise ValueError('invalid fixed cell weights')
    if any(not math.isfinite(c[k]) or c[k]<=0 for k in ('member','invariance','boundary',
            'regression' if edge_mode else 'weight_in_card_units')) or not 0<c['margin']<1:
        raise ValueError('invalid fixed-card reward coefficients')


def edge_counts(pairs):
    """Global optimizer update denominators, computed once before DP/microbatch splits."""
    totals = Counter()
    for pair in pairs:
        for s in pair['supervision']:
            totals['member'] += 1
            if s['relation'] == 'boundary':
                totals['boundary'] += 1
            elif s['relation'] == 'equivalent':
                totals[pair['cell']] += 1
    return dict(totals)


def edge_cost(logits, items, n, spec):
    # The caller reduces row losses by global_real. Multiply here by global_real
    # so the resulting derivative is a mean over the actual supervised edges.
    if logits.ndim != 2 or logits.shape[0]!=len(items):
        raise ValueError('invalid Select logit batch')
    rows = []
    for item in items:
        counts, total = item['select_denominators'], item['global_real']
        row = []
        for q in item['select_pairs']:
            cell = q['cell']
            for s,a0,b0 in zip(q['supervision'], q['anchor_reference'], q['reference'], strict=True):
                col, rel = s['column'], s['relation']
                if not (0<=col<n and 0<=a0<=1 and 0<=b0<=1):
                    raise ValueError('invalid Stage1 edge reference or card')
                wm = we = wd = 0.
                if item['real_request']:
                    wm = total/counts['member']
                    if rel=='boundary':
                        wd = total/counts['boundary']
                    if rel=='equivalent':
                        we = total*spec['cell_weights'][cell]/counts[cell]
                row.append((col,s['member'],s['partner_member'],wm,we,wd,(a0-b0)**2))
        rows.append(row)
    width = max(map(len,rows))
    if logits.shape[1]!=n+width:
        raise ValueError('Select edge geometry differs')
    if width:
        data=logits.new_tensor([r+[(0,)*7]*(width-len(r)) for r in rows],dtype=torch.float32)
        col, y, other, wm, we, wd, reference_gap2 = data.unbind(-1)
        p=logits.float().sigmoid()
        a,b=p[:,:n].gather(1,col.long()),p[:,n:]
        delta=a-b
        terms=dict(member=(wm*((a-y).square()+(b-other).square())*.5).sum(1),
                   invariance=(we*delta.square()).sum(1),
                   regression=(we*(delta.square()-reference_gap2).relu()).sum(1),
                   boundary=(wd*(spec['margin']-(2*y-1)*delta).relu().square()).sum(1))
    else:
        terms=dict.fromkeys(('member','invariance','regression','boundary'), logits[:,0].float()*0)
    return sum(spec[k]*v for k,v in terms.items()),terms


def pair_cost(logits, items, n, spec):
    """Each cell is one sampled intervention (average within cell, then across populated cells).
    Columns after the ordinary slate are real actor logits on replacement recordings.
    """
    validate_objective(spec)
    if spec.get('normalization') == 'global_valid_edges':
        return edge_cost(logits, items, n, spec)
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
            evidence = pair['supervision']
            if not evidence or any(not 0 <= s['column'] < n for s in evidence):
                raise ValueError('replacement card is outside the ordinary slate')
            weight = 1. / (len(counts) * counts[pair['cell']] * len(evidence))
            row.extend((s['column'], s['member'], s['partner_member'],
                        int(s['relation']=='equivalent'), int(s['relation']=='boundary'), weight)
                       for s in evidence)
        layout.append(row)
    if logits.ndim != 2 or len(items) != len(logits) or max(map(len, layout)) != extra:
        raise ValueError('replacement logits and paired targets differ')
    if extra:
        encoded = logits.new_tensor([row + [(0, 0, 0, 0, 0, 0)] * (extra-len(row)) for row in layout],
                                    dtype=torch.float32)
        cols, y, target, equivalent, flip, weight = encoded.unbind(-1)
        p = logits.float().sigmoid()
        a, b = p[:, :n].gather(1, cols.long()), p[:, n:]
        member = ((a-y).square() + (b-target).square()) * .5
        delta = a-b
        invariance = equivalent * delta.square()
        boundary = flip * (spec['margin'] - (2*y-1)*delta).relu().square()
        components = {k: (v*weight).sum(-1) for k,v in zip(names, (member, invariance, boundary))}
    else:
        components = dict.fromkeys(names, logits[:, 0].float()*0)
    cost = sum(spec[k]*v for k,v in components.items()) * (spec['weight_in_card_units']/n)
    return cost, components
