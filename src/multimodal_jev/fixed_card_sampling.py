"""Sample real TRAIN replacements on two independent axes: card meaning and speaker."""
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random
import re
import unicodedata


def norm(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def slot_key(a, allowed):
    # Replace only explicitly annotated, intent-irrelevant fields. All remaining
    # words and slot types must match; never infer equivalence from a class alone.
    text = norm(a['sentence_annotation'])
    clean = re.sub(r'\[([^:\]]+)\s*:\s*([^\]]+)\]', lambda m: m[2].strip(), text)
    if norm(clean) != norm(a['sentence']):
        return ''
    def repl(m):
        k, val = m[1].strip(), m[2].strip()
        return f'[{k}]' if k in allowed else val
    key = re.sub(r'\[([^:\]]+)\s*:\s*([^\]]+)\]', repl, text)
    return key if '[' in key and allowed else ''


def identify(clean, annotations, speakers, rules):
    persons, by_file, meanings = defaultdict(set), defaultdict(set), defaultdict(set)
    for m in speakers.values():
        for name, r in m['recordings'].items():
            persons[name].add(r.get('usrid'))
    for a in annotations:
        w, g = norm(a['sentence']), a['scenario']+'_'+a['action']
        meanings[w].add(g)
        key = slot_key(a, rules['neutral_slots_by_card'].get(g, []))
        for r in a['recordings']:
            by_file[r['file']].add((w, g, key, r.get('wer'), r.get('status')))
    found, excluded = {}, Counter()
    for uid, row in sorted(clean.items()):
        if row['synthetic']:
            excluded['synthetic_no_verified_speaker'] += 1
            continue
        f = uid.removeprefix('slurp:')
        if len(by_file[f]) != 1 or len(persons[f]) != 1:
            excluded['ambiguous_or_missing_metadata'] += 1
            continue
        (w,g,key,wer,status), = by_file[f]
        s, = persons[f]
        if not isinstance(s,str) or not s or s.startswith('UNK'):
            excluded['unknown_speaker'] += 1
        elif status != 'correct' or wer != 0 or g != row['intent'] or row['text'] != w or len(meanings[w]) != 1:
            excluded['annotation_or_wording'] += 1
        else:
            found[uid] = dict(word=w, label=g, slot=key, speaker=s,
                              channel='headset' if f.endswith('-headset.flac') else 'non_headset',
                              audio_sha256=row['audio_sha256'])
    return found, dict(excluded)


def alternatives(records, peers, rules):
    exact, slots = defaultdict(list), defaultdict(list)
    words_by_edge = defaultdict(list)
    for uid,r in records.items():
        g,w,ch = r['label'],r['word'],r['channel']
        exact[g,w,ch].append(uid)
        if r['slot']:
            slots[g,r['slot'],ch].append(uid)
        tokens=w.split()
        if len(tokens)>1:
            for stripped in {tuple(tokens[1:]) if tokens[0] in rules['neutral_edge_words'] else (),
                             tuple(tokens[:-1]) if tokens[-1] in rules['neutral_edge_words'] else ()} - {()}:
                words_by_edge[g,' '.join(stripped),ch].append(uid)
    pools, counts = {}, defaultdict(Counter)
    limits = rules['per_anchor_cell']
    cells = {f'{rel}:{sp}' for rel in ('exact','equivalent','boundary') for sp in ('same','different')}
    if (set(limits) != cells or any(type(v)!=int or v<0 for v in limits.values())
            or not any(limits.values())):
        raise ValueError('each cell needs an explicit budget; zero disables that cell')
    for uid,r in sorted(records.items()):
        g,w,ch,s = r['label'],r['word'],r['channel'],r['speaker']
        keys=w.split()
        groups=defaultdict(dict)
        def collect(rel, candidates, proof):
            for j in candidates:
                q=records[j]
                if q['audio_sha256']==r['audio_sha256'] or (rel=='equivalent' and q['word']==w):
                    continue
                groups[rel+(':'+'same' if q['speaker']==s else ':different')][j]=proof
        collect('exact',exact[g,w,ch],'same_words')
        collect('equivalent',words_by_edge[g,w,ch],'neutral_edge')
        if keys[0] in rules['neutral_edge_words']:
            collect('equivalent',exact[g,' '.join(keys[1:]),ch],'neutral_edge')
        if keys[-1] in rules['neutral_edge_words']:
            collect('equivalent',exact[g,' '.join(keys[:-1]),ch],'neutral_edge')
        if r['slot']:
            collect('equivalent',slots[g,r['slot'],ch],'neutral_slot')
        for a,b,u,v in rules['boundary_edits']:
            if g not in (a,b): continue
            h,old,new=(b,u,v) if g==a else (a,v,u)
            for i,token in enumerate(keys):
                if token==old:
                    collect('boundary',exact[h,' '.join(keys[:i]+[new]+keys[i+1:]),ch],'opposed_cue')
        result=[]
        for cell,limit in limits.items():
            choices=groups[cell]
            by_person=defaultdict(list)
            for j in sorted(choices):
                by_person[records[j]['speaker']].append(j)
            rng=Random(int.from_bytes(sha256(f"{rules['seed']}:{uid}:{cell}".encode()).digest(),'big'))
            count=counts[cell]; count['available']+=len(choices); count['anchors_with_candidates']+=bool(choices)
            count['missing']+=not choices
            if not limit:
                count['sampled'] += 0
                continue
            # Draw people uniformly before recordings, without repeating a voice until exhausted.
            people=sorted(by_person)
            while people and limit:
                rng.shuffle(people)
                for person in people:
                    l=by_person[person]
                    j=l.pop(rng.randrange(len(l)))
                    neighbor=records[j]['label'] if cell.startswith('boundary:') else None
                    active=sorted(set(peers.get(g,()))-{g})
                    rival=neighbor or (rng.choice(active) if active else None)
                    result.append(dict(id=j,cell=cell,proof=choices[j],peer=rival))
                    count['sampled']+=1; limit-=1
                    if not limit: break
                people=[p for p in people if by_person[p]]
        if result: pools[uid]=result
    return pools, {k:dict(v) for k,v in counts.items()}
