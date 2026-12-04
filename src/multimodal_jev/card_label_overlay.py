"""Keep business definitions immutable; mined edges can change only the label lists."""


def label_suffix(confusable, excludes):
    parts = []
    for name, edges in (('Confusable intents: ', confusable),
                        ('Exclude requests whose actual intent is ', excludes)):
        if len(edges) != len(set(edges)) or any(not isinstance(k,str) or not k for k in edges):
            raise ValueError('invalid confusion labels')
        if edges:
            parts.append(' '+name+', '.join(k.replace('_',' ') for k in edges)+'.')
    return ''.join(parts)


def apply_labels(original, rule, canonical, active=None):
    outgoing, incoming = rule['confusable_labels'], rule['excludes']
    if rule['text'] != canonical + label_suffix(outgoing,incoming):
        raise ValueError('contract changed content outside confusion labels')
    if active is not None:
        outgoing = [k for k in outgoing if k in active]
        incoming = [k for k in incoming if k in active]
    return original + label_suffix(outgoing,incoming)


def contrast_query(original, examples, peers, *, rng, shots, peer_count, excluded_groups=()):
    """Make a separate text-only positive view from a label's admitted TRAIN support."""
    if min(shots,peer_count)<0 or not shots or len(set(peers))!=len(peers):
        raise ValueError('need few-shot support and a distinct approved peer list')
    blocked = set(excluded_groups)
    rows = sorted(examples,key=lambda r:r['id'])
    rng.shuffle(rows)
    additions, seen = [],set()
    for row in rows:
        if row['group'] in blocked or row['text'] in seen:
            continue
        additions.append('Example: '+row['text'])
        blocked.add(row['group'])
        seen.add(row['text'])
        if len(additions)==shots:
            break
    if len(additions)!=shots or peer_count>len(peers):
        raise ValueError('insufficient distinct TRAIN support or approved peers')
    if peer_count:
        additions.append('Confusable intents: '+', '.join(k.replace('_',' ') for k in rng.sample(sorted(peers),peer_count))+'.')
    rng.shuffle(additions)
    return '\n'.join([*additions, original])
