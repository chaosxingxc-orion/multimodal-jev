"""Describe changes on registered peers after a same-policy card evaluation (CPU)."""
import argparse
from collections import Counter
from functools import partial
import hashlib
import json
from pathlib import Path

from multimodal_jev.context_execution import content_key, map_io
from multimodal_jev.evaluation_blocks import checked_plan, read_block


def load(path, digest=None):
    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('file differs from receipt: '+str(path))
    return json.loads(raw)


def breakdown(labels, truth, preds, peers):
    if set(preds) != {r['id'] for r in truth} or len(preds) != len(truth):
        raise ValueError('both arms must cover the full sealed roster')
    outcomes = Counter()
    matrix = Counter()
    for row in truth:
        prob = preds[row['id']]
        if len(prob) != len(labels):
            raise ValueError('incomplete native label menu')
        gold = row['gold']
        top = labels[max(range(len(labels)), key=prob.__getitem__)]
        outcomes['correct' if top == gold else 'declared_peer' if top in peers[gold] else 'other'] += 1
        matrix[gold,top] += 1
    per_class = {}
    for label in labels:
        tp = matrix[label,label]
        support = sum(matrix[label,j] for j in labels)
        predicted = sum(matrix[j,label] for j in labels)
        per_class[label] = dict(support=support, predicted=predicted, correct=tp,
                                f1=2*tp/(support+predicted) if support+predicted else 0)
    return dict(outcomes=dict(outcomes), per_class=per_class, peer_errors={
        a:{b:matrix[a,b] for b in peers[a]} for a in labels})


def report(root, spec):
    entry = root/'entry'
    score = load(entry/'score.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    result = load(root/'metrics.json', spec['result'])
    ds, = result['datasets']
    old = score['historical_comparison']
    port = score['endpoints'][ds]
    pair = result['datasets'][ds][old['result_key']]['stage1']
    if pair['baseline_policy'] != pair['target_policy']:
        raise ValueError('not a same-checkpoint comparison')
    seal = port['cache']['seal']
    loc = Path(seal['root'])
    files = load(loc/'MANIFEST.json', seal['sha256'])['files']
    def sealed(part, name):
        rel = f'{part}/{ds}/{name}.json'
        return load(loc/rel, files[rel])
    ids = sealed('inference','panel')['candidate_ids']
    truth = sealed('scoring','targets')
    definition = spec['overlay']
    peers = {r['id']:r['peers'] for r in definition['cards']}
    rendered = {r['id']:r['meaning']+' Distinguish from '+', '.join(r['peers'])+'. '+r['evidence'] for r in definition['cards']}
    if (ds != definition['dataset'] or seal['sha256'] != definition['seal_sha256'] or list(peers) != ids
            or rendered != port['evaluation_cards']):
        raise ValueError('registered overlay differs from evaluated card text')
    summary = {}
    for name,path,pin,expected in [('original',Path(old['archive_root']),pair['archive_digest'],pair['left']),
                                   ('updated',root/'sample-blocks',spec['plan'],pair['right'])]:
        manifest = checked_plan(path, load(path/'plan.json')['plan']['namespace'])
        plan = manifest['plan']
        if (manifest['sha256'] != pin or plan['policies']['stage1'] != pair['target_policy']
                or plan['inputs'][ds]['seal_sha256'] != seal['sha256']
                or plan['inputs'][ds].get('evaluation_cards_digest') != (content_key(rendered) if name == 'updated' else None)):
            raise ValueError('policy, card definitions, seal or plan mismatch')
        chosen = [b for b in plan['blocks'] if (b['dataset'],b['arm']) == (ds,'stage1')]
        products,_ = map_io(partial(read_block,path,manifest),chosen,workers=score['io_workers'])
        rows = [r for x in products for r in x['prob']['records']]
        if len(rows) != len(truth):
            raise ValueError('population mismatch')
        summary[name] = s = breakdown(ids,truth,{r['id']:r['prob'] for r in rows},peers)
        totals = s['outcomes']; avg = sum(c['f1'] for c in s['per_class'].values())/len(ids)
        if abs(avg-expected['top1_macro_f1']) > 1e-12 or abs(totals['correct']/len(truth)-expected['top1_accuracy']) > 1e-12:
            raise ValueError('per-class counts do not reproduce independent metrics')
    return dict(arms=summary, plan_sha256=spec['plan'], result_sha256=spec['result'], seal_sha256=seal['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('spec', help='JSON string with the local plan/metric pins and frozen overlay')
    args = parser.parse_args()
    print(json.dumps(report(args.root,json.loads(args.spec)),indent=2))
