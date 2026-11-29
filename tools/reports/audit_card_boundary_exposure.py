"""Count planned local boundary opportunities from authenticated source TRAIN inputs. No model calls."""
import argparse
import json
from pathlib import Path

from multimodal_jev.baseline import file_hash
from multimodal_jev.single_card_forward import local_boundaries
from tools.reports.card_scoring_benchmark import pinned


def exposure(layout, layout_sha, pool, audit_sha):
    package = pinned(dict(path=layout/'operations-local.json', sha256=layout_sha))
    pins = package['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']['entry_pins']
    def entry(name):
        return pinned(dict(path=layout/'entry'/name, sha256=pins[name]))

    bank, train = entry('sampled-bank.json'), entry('training.json')
    labels = [card['id'] for card in bank['cards']]
    groups = local_boundaries(labels, bank['semantic_rules'])
    peers = {label: {peer for group, _ in rules for peer in group} for label, rules in groups.items()}
    release = Path(train['release'])
    manifest = pinned(dict(path=release/'MANIFEST.json', sha256=train['mixed']['real_release_sha256']))
    roster = release/'learning.jsonl'
    if file_hash(roster) != manifest['files']['learning.jsonl']:
        raise ValueError('source TRAIN roster changed')
    with roster.open() as stream:
        source = [json.loads(line) for line in stream]
    source.extend(entry('synthetic.json'))
    intents = {row['id']: row['intent'] for row in source}
    audit = pinned(dict(path=pool/'audit.json', sha256=audit_sha))
    data = pinned(dict(path=pool/'manifest.json', sha256=audit['manifest_sha256']))
    if (data['labels'] != labels or data['rows'].keys() != intents.keys() or len(intents) != len(source)
            or len(source) != audit['recordings'] or data['reference'] != audit['reference']
            or any(r['role'] != 'learning' or r['official_split'] != 'train' or r['known_pending_source']
                   for r in source)):
        raise ValueError('boundary report requires exactly the audited TRAIN population')
    counts = dict(eligible=0, wrong_card=0, wrong_audio=0, either=0, both=0)
    for uid, (_, wrong, sounds, _) in data['rows'].items():
        rivals = peers[intents[uid]]
        card = not rivals.isdisjoint(wrong)
        audio = not rivals.isdisjoint(intents[u] for u in sounds)
        counts['eligible'] += bool(rivals)
        counts['wrong_card'] += card
        counts['wrong_audio'] += audio
        counts['either'] += card or audio
        counts['both'] += card and audio
    return dict(epoch=data['epoch'], anchors=len(source), cards=len(labels), rules=len(bank['semantic_rules']),
                cards_with_rules=sum(map(bool, peers.values())), coverage=counts,
                layout_sha256=layout_sha, bank_sha256=pins['sampled-bank.json'],
                manifest_sha256=audit['manifest_sha256'], model_calls=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('layout', type=Path)
    parser.add_argument('layout_sha')
    parser.add_argument('pool', type=Path)
    parser.add_argument('audit_sha')
    args = parser.parse_args()
    print(json.dumps(exposure(**vars(args)), indent=2))
