"""Render text-only anchor/positive views using the frozen per-label TRAIN example pool."""
import argparse
import json
import random
from pathlib import Path

from multimodal_jev.card_label_overlay import contrast_query


def sample(bank, support, rules, seed, shots, peers):
    examples = {r['id']:r['examples'] for r in support['cards']}
    for label in bank['label_order']:
        rng = random.Random(f'{seed}:{label}')
        original = bank['cards'][label]['text']
        approved = rules[label]['confusable_labels']
        yield dict(label=label, anchor=original, positive=contrast_query(
            original, examples[label], approved, rng=rng, shots=shots,
            peer_count=min(len(approved),peers)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('bank','support','rules','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('seed','shots','peers'):
        parser.add_argument('--'+name,type=int,required=True)
    args = parser.parse_args()
    read = lambda p:json.loads(p.read_bytes())
    rows = list(sample(read(args.bank),read(args.support),read(args.rules),args.seed,args.shots,args.peers))
    args.output.write_text(json.dumps(rows,ensure_ascii=False)+'\n')
