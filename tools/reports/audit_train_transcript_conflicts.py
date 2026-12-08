"""Audit the pinned source TRAIN roster and derive a conflict-filtered training view."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import unicodedata

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from tools.reports.build_stage2_contract_select import load, pinned


def normalized_key(text):
    """Collapse Unicode formatting differences while preserving word order."""
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def build(root, metadata, out, mode='exact'):
    if mode not in ('exact', 'normalized'):
        raise ValueError('unknown transcript conflict mode')
    pins = load(root / 'prepare.json')['pins']
    support = pinned(root / 'support.json', pins['support.json'])
    design = pinned(root / 'contract-select.json', pins['contract-select.json'])
    rows = {}
    groups = [defaultdict(Counter), defaultdict(Counter)]
    for name, digest in design['transcript_inputs']['sources'].items():
        path = metadata / name
        if name not in ('train.jsonl', 'train_synthetic.jsonl') or file_hash(path) != digest:
            raise ValueError('unexpected source TRAIN metadata')
        with path.open() as f:
            for line in f:
                item = json.loads(line)
                exact = item['sentence'].strip()
                normalized = normalized_key(exact)
                label = item['scenario'] + '_' + item['action']
                for rec in item['recordings']:
                    uid = 'slurp:' + rec['file']
                    if uid not in support:
                        continue
                    if not exact or uid in rows or support[uid]['positive'] != label:
                        raise ValueError('invalid source join')
                    rows[uid] = exact, normalized, name
                    for g, key in zip(groups, (exact, normalized), strict=True):
                        g[key][label] += 1
    if rows.keys() != support.keys():
        raise ValueError('incomplete TRAIN join')
    conflicts = [{key: counts for key, counts in g.items() if len(counts) > 1} for g in groups]
    col = int(mode == 'normalized')
    excluded = sorted(uid for uid, keys in rows.items() if keys[col] in conflicts[col])
    view = {uid: rec for uid, rec in support.items() if rows[uid][col] not in conflicts[col]}
    details = (dict(normalized_diagnostic_only=conflicts[1]) if not col else
               dict(mode=mode, normalization='NFKC + casefold + Unicode word runs joined by spaces',
                    normalized=conflicts[1], sources=design['transcript_inputs']['sources']))
    out.mkdir(parents=True, exist_ok=True)
    commit_json(out / 'support.json', view)
    commit_json(out / 'audit.json', dict(source_support=pins['support.json'], view=file_hash(out / 'support.json'),
                population=len(rows), retained=len(view), excluded=excluded,
                excluded_sources=dict(Counter(rows[x][2] for x in excluded)), exact=conflicts[0], **details))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'metadata', 'out'):
        p.add_argument(key, type=Path)
    p.add_argument('--mode', choices=('exact','normalized'), default='exact')
    args = p.parse_args()
    build(args.root, args.metadata, args.out, args.mode)
