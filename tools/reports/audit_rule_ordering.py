"""Diagnose probability scale and ordering separately on previously scored menus."""
import argparse
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from tools.reports.audit_reward_toggle import toggle_contrasts
from multimodal_jev.local_config import load_config
from tools.reports.audit_transfer_reversals import read_endpoints


def concordance(pos, neg):
    """All positive-negative comparisons, ties get half a point."""
    n = np.sort(neg)
    return int((np.searchsorted(n, pos, side='left') + np.searchsorted(n, pos, side='right')).sum())


def describe(base, p, gold, cutoff, margin, common_rule=True):
    base, p, gold = np.asarray(base, dtype=float), np.asarray(p, dtype=float), np.asarray(gold)
    if (base.shape != p.shape or p.ndim != 2 or p.shape[1] < 2 or gold.shape != (len(p),)
            or not np.issubdtype(gold.dtype, np.integer) or not len(gold)
            or np.any((gold < 0) | (gold >= p.shape[1])) or not 0 < cutoff < 1 or not 0 < margin < 1
            or any(not np.isfinite(z).all() or ((z < 0) | (z > 1)).any() for z in (base, p))):
        raise ValueError('incompatible probability menus')
    idx = np.arange(len(p))
    mask = np.arange(p.shape[1]) == gold[:, None]
    rival = np.where(mask, -1., base).argmax(1)
    a, b = p[idx, gold], p[idx, rival]
    # (audio i, gold[i]) vs (audio j, rival[j]), with the same rule in both cells.
    # Controls are chosen once from Stage1, never from the new endpoint.
    pairs = credit = 0
    rates = []
    for k in range(p.shape[1]) if common_rule else ():
        pos, neg = a[gold == k], b[rival == k]
        count = len(pos) * len(neg)
        if count:
            wins = concordance(pos, neg)
            rates.append(wins / (2 * count))
            pairs += count
            credit += wins
    gaps = a - np.where(mask, -1., p).max(1)
    confident = p.max(1) >= cutoff
    hits = p.argmax(1) == gold
    return dict(queries=len(p), correct=int(hits.sum()), current_high_errors=int((confident & ~hits).sum()),
                current_high_count=int(confident.sum()),
                high_and_separated=int(((a >= cutoff) & (gaps >= margin)).sum()),
                same_audio_gold_above_frozen_rival=int((a>b).sum()), same_audio_ties=int((a==b).sum()),
                same_rule_comparisons=pairs, eligible_rules=len(rates),
                same_rule_concordance_micro=credit/(2*pairs) if pairs else None,
                same_rule_concordance_macro=float(np.mean(rates)) if rates else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('local', type=Path)
    parser.add_argument('--contrast', help='audit all matched pairs differing only by this reward switch')
    args = parser.parse_args()
    cfg, _ = load_config(args.config, args.local)
    objective = json.loads(Path(cfg['objective']).read_bytes())
    if file_hash(cfg['objective']) != cfg['objective_sha256']:
        raise ValueError('probability contract differs')
    settings = [objective['confidence_observation'], objective['probability_margin']]
    root = Path(cfg['source'])
    receipt = json.loads(Path(cfg['source_receipt']).read_bytes())['result']
    audited = json.loads((root/'audit.json').read_bytes())
    frozen = json.loads(Path(cfg['source_run']).read_bytes())
    if (receipt['status'] != 'audited' or not audited['audited']
            or {'file':'audit.json','sha256':file_hash(root/'audit.json')} not in receipt['evidence']
            or file_hash(root/'predictions.npz') != audited['predictions']
            or file_hash(root/'panel.npz') != frozen['arrays_sha'] or file_hash(root/'panel.json') != frozen['panel_sha']):
        raise ValueError('source endpoint or population differs')
    h = json.loads((root/'panel.json').read_bytes())['hold_offset']
    with np.load(root/'panel.npz', allow_pickle=False) as panel, np.load(root/'predictions.npz', allow_pickle=False) as pred:
        base, gold = panel['baseline'][h:], panel['gold'][h:]
        if not np.array_equal(base, pred['baseline']):
            raise ValueError('different Stage1 anchor predictions')
        if args.contrast:
            fold, = frozen['rounds']
            result = {'SLURP_source_screen':toggle_contrasts(frozen['arms'], args.contrast,
                      {a:pred[f'{a}_{fold}'] for a in frozen['arms']}, gold, panel['ids'][h:],panel['groups'][h:],
                      frozen['statistics'])}
        else:
            result = {'SLURP_source_screen': {k:describe(base, pred[k], gold, *settings) for k in pred.files}}
    remote = Path(cfg['transfer_output'])
    transfer = json.loads((remote/'audit.json').read_bytes())
    transfer_proof = json.loads(Path(cfg['transfer_receipt']).read_bytes())['result']
    if (transfer_proof['status'] != 'audited' or not transfer['audited']
            or {'file':'audit.json', 'sha256':file_hash(remote/'audit.json')} not in transfer_proof['evidence']
            or transfer['source_audit'] != file_hash(root/'audit.json')):
        raise ValueError('transfer receipt or source population differs')
    measured = json.loads((remote/'npu.json').read_bytes())['receipts']
    outputs = {}
    for item in measured:
        arm = item['arm']
        path = remote/(arm+'.json')
        if arm in outputs or file_hash(path) != item['sha256']:
            raise ValueError('duplicate or changed transfer endpoint')
        outputs[arm] = json.loads(path.read_bytes())['panels']
    arch, _ = load_config(Path(cfg['archive_config']), Path(cfg['archive_local']))
    for spec in arch['panels']:
        _, targets, labels, gold, mats, _ = read_endpoints(arch, spec)
        # MMSU labels denote option positions; pooling A/B across menus has no business semantics.
        dataset = spec['dataset']
        table = transfer['panels'][dataset]
        if set(table) != {'baseline', *outputs}:
            raise ValueError('incomplete audited transfer endpoints')
        scores = dict(zip(arch['arms'], mats, strict=True))
        for arm, panels in outputs.items():
            payload = panels[dataset]
            if (payload['policy_id'] != table[arm]['policy_id'] or payload['ids'] != [v['id'] for v in targets]
                    or payload['labels'] != labels):
                raise ValueError('different transfer population or endpoint')
            scores[arm] = np.asarray(payload['prob'])
        result[dataset] = {}
        for arm, p in scores.items():
            m = describe(mats[0], p, gold, *settings, common_rule=cfg['common_rule_across_audio'][dataset])
            if arm in outputs and m['correct'] != table[arm]['correct']:
                raise ValueError('recomputed accuracy differs')
            result[dataset][arm] = m
        if args.contrast:
            result[dataset] = toggle_contrasts(frozen['arms'],args.contrast,
                    {arm:scores[arm] for arm in outputs},gold,[t['id'] for t in targets],
                    [t['group'] for t in targets],frozen['statistics'])
    metadata = {'contrast':args.contrast,'statistics':frozen['statistics']} if args.contrast else {}
    print(json.dumps(dict(**metadata,confidence=settings[0], margin=settings[1], source_audit_sha256=file_hash(root/'audit.json'),
                          transfer_audit_sha256=file_hash(remote/'audit.json'), data=result), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
