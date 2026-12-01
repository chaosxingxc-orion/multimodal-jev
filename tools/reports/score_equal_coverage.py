"""Score or independently recount a fixed-coverage comparison using sealed 214 outputs."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from multimodal_jev import evaluation_blocks as blocks
from multimodal_jev.context_execution import map_io
from multimodal_jev.equal_coverage import evaluate
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config


def pinned(path, digest):
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f'Content differs: {path}')
    return json.loads(raw)


def run(cfg, audit):
    root, seal_root = Path(cfg['blocks']), Path(cfg['seal'])
    manifest = blocks.checked_plan(root, cfg['namespace'])
    plan = manifest['plan']
    original = pinned(cfg['score_receipt'], cfg['score_sha256'])
    if manifest['sha256'] != original['replica_audit']['plan_sha256'] or manifest['sha256'] != cfg['plan_sha256']:
        raise ValueError('Different prediction archive')
    result = dict(plan_sha256=manifest['sha256'], score_sha256=cfg['score_sha256'],
                  protocol=cfg['statistics'], model_calls=0, panels={})
    for name, spec in cfg['panels'].items():
        identity = plan['inputs'][name]
        if identity['seal_sha256'] != original['seals'][name]:
            raise ValueError('Different scoring seal')
        seal = pinned(seal_root/'MANIFEST.json', identity['seal_sha256'])

        def sealed(rel):
            return pinned(seal_root/rel, seal['files'][rel])

        targets = sealed(f'scoring/{name}/targets.json')
        roster = sealed(f'inference/{name}/rows.json')
        panel = sealed(f'inference/{name}/panel.json')
        labels = [q['id'] for q in panel['questions']]
        if (labels != panel['candidate_ids'] or len(labels) != len(set(labels))
                or len(labels) != seal['datasets'][name]['candidates']
                or len(targets) != seal['datasets'][name]['recordings'] or seal['target_tuning_allowed']
                or any((t['id'], t['audio_sha256']) != (r['id'], r['audio_sha256'])
                       for t, r in zip(targets, roster, strict=True))):
            raise ValueError('Menu, gold or inference population mismatch')
        if 'test_roster_sha256' in identity:
            roster = pinned(spec['roster'], identity['test_roster_sha256'])
            allowed = set(roster)
            if len(allowed) != len(roster):
                raise ValueError('Duplicate held-out ID')
            targets = [t for t in targets if t['id'] in allowed]
            if {t['id'] for t in targets} != allowed:
                raise ValueError('Incomplete held-out roster')
        ids = [t['id'] for t in targets]
        groups = [t['group'] for t in targets]
        if len(ids) != spec['population'] or len(set(ids)) != len(ids) or not all(groups):
            raise ValueError('Incorrect population or source groups')
        gold = np.array([labels.index(t['gold']) for t in targets])
        scores, errors, arms = [], [], {}
        for arm in cfg['arms']:
            chosen = [b for b in plan['blocks'] if (b['dataset'], b['arm']) == (name, arm)]
            payloads, _ = map_io(partial(blocks.read_block, root, manifest), chosen, workers=cfg['io_workers'])
            rows = [r for payload in payloads for r in payload['prob']['records']]
            by_id = {r['id']: r['prob'] for r in rows}
            if len(rows) != len(ids) or by_id.keys() != set(ids):
                raise ValueError('Incomplete or duplicate endpoint predictions')
            p = np.array([by_id[i] for i in ids])
            if p.shape != (len(ids), len(labels)):
                raise ValueError('Candidate dimension differs')
            win, top = p.argmax(axis=1), p.max(axis=1)
            err = win != gold
            check = original['datasets'][name]['arms'][arm]
            metrics = dict(top1_accuracy=float((~err).mean()), mean_top1_probability=float(top.mean()),
                           candidate_brier=float(np.mean((p-(np.arange(len(labels)) == gold[:, None]))**2)))
            if (check['policy_id'] != plan['policies'][arm] or check['queries'] != len(ids)
                    or any(abs(val-check[key]) > 1e-12 for key, val in metrics.items())):
                raise ValueError(f'214 metrics not reproduced: {name}/{arm}')
            scores.append(top)
            errors.append(err)
            arms[arm] = dict(queries=len(ids), policy_id=check['policy_id'], **metrics)
        res = evaluate(ids, groups, np.stack(scores), np.stack(errors), explicit=audit, **cfg['statistics'])
        for arm, error in zip(cfg['arms'], res['errors'][::2], strict=True):
            arms[arm]['accepted_accuracy'] = 1-error/res['accepted']
        result['panels'][name] = dict(**res, arms=arms, seal_sha256=identity['seal_sha256'])
    diff = result['panels'][cfg['source']]['differences']
    result['baseline'] = cfg['arms'][int(all(diff[key]['ci'][1] < 0 for key in ('ranking', 'system')))]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('local')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    cfg, _ = load_config(args.config, args.local)
    result = run(cfg, args.audit)
    output = Path(cfg['output'])
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.audit:
        raw = output.read_bytes()
        if result != json.loads(raw):
            raise ValueError('Independent expanded-sample recount differs')
        commit_json(cfg['audit'], dict(exact=True, score_sha256=sha256(raw).hexdigest(), model_calls=0))
    else:
        commit_json(output, result)


if __name__ == '__main__':
    main()
