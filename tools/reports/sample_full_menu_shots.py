"""Sample two full text views per source TRAIN card, independently of the audio batch."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import random


def read(path):
    return json.loads(path.read_bytes())


def norm(text):
    return ' '.join(text.casefold().split())


def complete(pool, support, reserved, supplementary, shots):
    if type(shots) is not int or shots < 1:
        raise ValueError('positive number of demonstrations required')
    keys = ('id','group','audio_sha256','text')
    blocked = {k:set() for k in keys}
    for row in reserved:
        for k, field in [('id','id'),('group','source_group'),('audio_sha256','audio_sha256')]:
            blocked[k].add(row[field])
    rows = {k:[] for k in pool}
    def admit(k,e):
        e = dict(e)
        identity = dict(e, text=norm(e['text']))
        target=support.get(e['id'],{})
        if not identity['text'] or target.get('positive')!=k or target.get('audio_sha256')!=e['audio_sha256']:
            return False
        if any(identity[f] in blocked[f] for f in keys):
            return False
        rows[k].append(e)
        for f in keys:
            blocked[f].add(identity[f])
        return True
    for k,v in pool.items():
        for e in v['examples']:
            if not admit(k,e):
                raise ValueError('invalid or overlapping original pool')
    labels=defaultdict(set)
    for r in supplementary:
        if r['id'] in support:
            labels[norm(r['annotation_text'])].add(support[r['id']]['positive'])
    for r in sorted(supplementary,key=lambda r:r['id']):
        k=r['intent']
        if k in rows and len(rows[k])<2*shots and labels[norm(r['annotation_text'])]=={k}:
            admit(k,dict(id=r['id'],group=r['source_group'],audio_sha256=r['audio_sha256'],text=r['annotation_text']))
    if any(len(v)<shots+1 for v in rows.values()):
        raise ValueError('not enough distinct TRAIN examples to resample a card')
    return rows


def draw(pool, rows, cfg, seed, epoch, step, micro):
    shots = cfg['shots']
    hint_cap = cfg['max_reviewed_hints']
    if len(pool) != cfg['classes_per_logical_microbatch'] or cfg['views_per_class'] != 2:
        raise ValueError('paired panel requires the full configured card inventory')
    if type(hint_cap) is not int or hint_cap < 0:
        raise ValueError('invalid reviewed hint cap')
    panel = {}
    for label, rule in pool.items():
        key = f'{seed}:{epoch}:{step}:{micro}:{label}'
        shot_rng = random.Random(key + ':shots')
        hint_rng = random.Random(key + ':hints')
        eligible = sorted(rows[label], key=lambda row: row['id'])
        anchor = shot_rng.sample(eligible, shots)
        available = [row for row in eligible if row not in anchor]
        overlap = max(0, shots - len(available))
        positive = shot_rng.sample(available, shots - overlap) + shot_rng.sample(anchor, overlap)
        shot_rng.shuffle(positive)

        peers = sorted(rule['peers'])
        if len(peers) != len(set(peers)) or set(peers) - (pool.keys() - {label}):
            raise ValueError(f'invalid reviewed hints for {label}')
        # Toggle one optional hint and retain every other membership decision.
        # Random orientation gives the two banks the same hint-count distribution.
        left = right = []
        if peers and hint_cap:
            toggle = hint_rng.choice(peers)
            others = [peer for peer in peers if peer != toggle]
            retained = hint_rng.sample(others, min(len(others), hint_cap - 1))
            left, right = sorted(retained), sorted([*retained, toggle])
            if hint_rng.getrandbits(1):
                left, right = right, left

        def view(examples, hints):
            fields = ['Example: ' + row['text'] for row in examples]
            if hints:
                fields.append('Confusable intents: ' + ', '.join(k.replace('_', ' ') for k in hints) + '.')
            return dict(card='\n'.join([*fields, rule['body']]), shots=examples, hints=hints)

        panel[label] = dict(anchor=view(anchor, left), positive=view(positive, right),
                            shared_shots=overlap)
    return panel


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('pool','support','reserved','supplementary','config','output'):
        cli.add_argument('--'+arg,type=Path,required=True)
    cli.add_argument('--supplementary-sha',required=True)
    for arg in ('seed','epoch','step','micro'):
        cli.add_argument('--'+arg,type=int,required=True)
    a=cli.parse_args()
    if hashlib.sha256(a.supplementary.read_bytes()).hexdigest()!=a.supplementary_sha:
        raise ValueError('changed TRAIN supplement')
    pool=read(a.pool)
    cfg = read(a.config)['text']
    rows=complete(pool,read(a.support),read(a.reserved),read(a.supplementary),cfg['shots'])
    a.output.write_text(json.dumps(draw(pool,rows,cfg,a.seed,a.epoch,a.step,a.micro),ensure_ascii=False)+'\n')
