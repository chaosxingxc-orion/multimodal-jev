"""Compile source TRAIN confusion edges into shared specifications before emitting training pairs."""
import argparse
from collections import Counter
import json
from pathlib import Path

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from tools.reports.audit_card_scoring_benchmark import validate_block
from tools.reports.card_scoring_multihost import block_tasks


def load(path):
    return json.loads(path.read_bytes())


def pinned(path, digest):
    if file_hash(path) != digest:
        raise ValueError(f'content changed: {path}')
    return load(path)


def build(root, cfg, output):
    score = root / 'train-score'
    audit = load(score / 'audit.json')
    spec = pinned(score/'entry/score.json', audit['score_sha256'])['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    full = pinned(score/'entry/full.json', audit['full_sha256'])
    labels = full['labels']
    view = root/'stage2-view'
    manifest = load(view/'MANIFEST.json')
    anchors = pinned(view/'rows.json', manifest['files']['rows.json'])
    reserved = pinned(view/'calibration.json', manifest['files']['calibration.json'])
    bank = pinned(Path(cfg['bank']), cfg['bank_sha256'])
    if (not audit['passed'] or not audit['container_exited'] or labels != bank['label_order']
            or manifest['source_policy'] != audit['policy_id'] or audit['labels'] != labels):
        raise ValueError('TRAIN score, view and rule bank must agree')
    targets = {r['id']: labels.index(r['intent']) for r in full['rows']}
    hold = {r['id'] for r in reserved}
    if not hold <= targets.keys() or not anchors.keys() <= targets.keys() or hold & anchors.keys():
        raise ValueError('invalid fitting and held-out populations')
    freq = [Counter() for _ in labels]
    pairs, support = {}, {}
    all_widths, view_widths = Counter(), Counter()
    for digest, path, lineage, ids, menu, width, settings in block_tasks(score,spec,full,audit):
        if file_hash(path) != digest:
            raise ValueError('scoring block changed')
        probs = validate_block((path,lineage,ids,menu,width,settings))
        for uid, p in zip(ids, probs, strict=True):
            if uid in hold:
                continue
            y = targets[uid]
            other = [j for j in range(len(labels)) if j != y]
            hard = {max(other,key=p.__getitem__)} | {j for j in other if p[j] > cfg['threshold']}
            if uid in support:
                raise ValueError('duplicate scored recording in eligible TRAIN')
            support[uid] = dict(positive=labels[y], negative=[labels[j] for j in sorted(hard)])
            freq[y].update(hard)
            all_widths[1+len(hard)] += 1
            if uid in anchors:
                if anchors[uid]['gold'] != y:
                    raise ValueError('anchor label mismatch')
                pairs[uid] = dict(positive=labels[y], negative=[labels[j] for j in sorted(hard)])
                view_widths[1+len(hard)] += 1
    if pairs.keys() != anchors.keys() or sum(all_widths.values()) != len(targets)-len(hold):
        raise ValueError('incomplete source TRAIN coverage')
    cards = {}
    for j,k in enumerate(labels):
        outgoing = sorted(freq[j],key=lambda h:(-freq[j][h],h))
        incoming = sorted((h for h in range(len(labels)) if j in freq[h]),key=lambda h:(-freq[h][j],h))
        # One immutable text per label; never insert this recording's gold into a private prompt.
        text = bank['cards'][k]['text']
        if outgoing:
            text += ' Confusable intents: '+', '.join(labels[h].replace('_',' ') for h in outgoing)+'.'
        if incoming:
            text += ' Exclude requests whose actual intent is '+', '.join(labels[h].replace('_',' ') for h in incoming)+'.'
        cards[k] = dict(text=text,confusable_labels=[labels[h] for h in outgoing],
                        excludes=[labels[h] for h in incoming],support={labels[h]:freq[j][h] for h in outgoing})
    output.mkdir(parents=True,exist_ok=True)
    commit_json(output/'rules.json',cards)
    # Sampling consumes the published version; every selected wrong rule must explicitly exclude y.
    bank2 = load(output/'rules.json')
    for row in pairs.values():
        y = row['positive']
        if any(k not in bank2[y]['confusable_labels'] or y not in bank2[k]['excludes'] for k in row['negative']):
            raise ValueError('pair not bound to an explicit directed rule')
    commit_json(output/'pairs.json',pairs)
    if support.keys() != targets.keys() - hold or not all(support[u] == v for u,v in pairs.items()):
        raise ValueError('full eligible TRAIN partner pool differs from mined scores')
    sha_by_id = {r['id']: r['audio_sha256'] for r in full['rows']}
    commit_json(output/'support.json', {u:dict(v,audio_sha256=sha_by_id[u]) for u,v in sorted(support.items())})
    commit_json(output/'receipt.json',dict(support_sha256=file_hash(output/'support.json'),stage1=audit['policy_id'],rules_sha256=file_hash(output/'rules.json'),
                pairs_sha256=file_hash(output/'pairs.json'),threshold=cfg['threshold'],held_out=len(hold),
                fit_widths=dict(sorted(all_widths.items())),anchor_widths=dict(sorted(view_widths.items()))))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('operation_root','config','output'):
        ap.add_argument(key,type=Path)
    a=ap.parse_args()
    build(a.operation_root,load(a.config)['mining'],a.output)
