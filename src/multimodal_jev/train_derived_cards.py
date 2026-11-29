"""Render a frozen TRAIN-derived inventory on the active business menu."""
import json
from pathlib import Path
from .baseline import file_hash


def read_pin(pin):
    path = Path(pin['path'])
    if file_hash(path) != pin['sha256']:
        raise ValueError('changed TRAIN-derived card source')
    return json.loads(path.read_bytes())


def project(bank_pin, criteria_pin, inventory, active):
    bank, criteria = read_pin(bank_pin), read_pin(criteria_pin)
    if (bank['schema'] != 'jev-slurp-membership-boundaries-v1' or bank['label_order'] != inventory
            or set(bank['cards']) != set(inventory) or not active or len(active) != len(set(active))
            or not set(active) <= set(inventory) or bank['criteria_sha256'] != criteria_pin['sha256']):
        raise ValueError('TRAIN-derived card inventory, active menu or criteria differ')
    result = {}
    for label in active:
        row = bank['cards'][label]
        parts = ['Membership: '+row['membership']]
        for peer in row['active_peers']:
            if peer in active:
                parts.append('Distinguish from '+peer.replace('_',' ')+': '+bank['cards'][peer]['membership'])
        if 'limit' in criteria[label]:
            parts.append(criteria[label]['limit'])
        result[label] = ' '.join(parts)
    return result


def replace_definition(card, question, rule):
    """Only carry over the sampled TRAIN support, never the prior business rule."""
    text, before = question['definition'], card['activation']
    if text == before:
        return dict(question, definition=rule)
    prefix = before+' Example: '
    if not text.startswith(prefix) or text[len(prefix):] not in {r['text'] for r in card['examples']}:
        raise ValueError('card prompt does not correspond to an admitted TRAIN example')
    return dict(question, definition=rule+text[len(before):])
