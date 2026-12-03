"""Publish a single-card TPO view from a completed, audited TRAIN score."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata

import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.card_device_config import tpo_schedule
from multimodal_jev.context_execution import map_cpu, map_io
from multimodal_jev.local_checkpoint import commit_file, commit_json, sync_directory
from multimodal_jev.local_config import load_config
from multimodal_jev.local_runtime_storage import check_paths
from tools.reports.audit_card_scoring_benchmark import audit_roster, read, validate_block
from tools.reports.build_tpo_bidirectional_targets import compile_schedule, pinned
from tools.reports.build_tpo_gap_targets import shuffled_batches
from tools.reports.card_scoring_benchmark import pinned as read_pin, scoring_lineage, scoring_offsets
from tools.reports.card_scoring_shards import check_partition


def jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def score_spec(path):
    return read(path)['macros']['NATIVE_SEAL_CONTAINER_CONFIG']


def load_scores(config):
    if 'multihost_score' in config:
        from tools.reports.card_scoring_multihost import block_tasks

        root = Path(config['multihost_score'])
        audit = root/'audit.json'
        saved = read(audit)
        spec = score_spec(root/'entry/score.json')
        full = audit_roster(root/'entry', spec, read_pin(dict(
            path=root/'entry/panel.json', sha256=spec['panel']['sha256'])))
        if (saved['passed'] is not True or saved['container_exited'] is not True
                or saved['recordings'] != len(full['rows'])
                or saved['pairs'] != len(full['rows'])*len(full['labels'])
                or saved['labels'] != full['labels']
                or saved['policy_id'] != spec['formal']['policy_id']
                or saved['checkpoint_sha256'] != spec['formal']['checkpoint_sha256']
                or saved['full_sha256'] != spec['full']['sha256']
                or saved['policy_sha256'] != spec['policy_sha256']):
            raise ValueError('combined TRAIN score does not match the audited endpoint')
        tasks = block_tasks(root, spec, full, saved)
        map_io(lambda t: checked_file(t[1], t[0]), tasks, workers=config['execution']['io_workers'])
        cpu = dict(config['execution'])
        del cpu['io_workers']
        values, _ = map_cpu(validate_block, [t[1:] for t in tasks],
                            workers=cpu.pop('cpu_workers'), **cpu)
        probabilities = {uid: p for task, rows in zip(tasks, values, strict=True)
                         for uid, p in zip(task[3], rows, strict=True)}
        config.update(merged=dict(path=str(audit), sha256=file_hash(audit)))
        return spec, full, probabilities, root/'entry'
    if 'single_host_score' in config:
        path = Path(config['single_host_score'])
        ops = Path(config['single_host_operations'])
        audit = path/'audit.json'
        from tools.reports.audit_card_scoring_benchmark import audit as audit_score
        verified = audit_score(path/'collected/score', path/'entry', ops)
        saved = read(audit)
        if any(saved[key] != value for key, value in verified.items() if key != 'confusion'):
            raise ValueError('saved score does not match the independently reaudited output')
        config.update(merged=dict(path=str(audit), sha256=file_hash(audit)))
        spec = score_spec(path/'entry/score.json')
        full = read(path/'entry/full.json')
        tasks = []
        for ordinal, worker in enumerate(read(path/'collected/score/receipt.json')['workers']):
            ids = [row['id'] for row in full['rows'][ordinal::len(spec['devices'])]]
            size = spec['formal']['recordings_per_block']
            lineage = scoring_lineage(spec, ordinal)
            for number, block in enumerate(worker['blocks']):
                start = number*size
                tasks.append((path/'collected/score'/f'worker-{ordinal}'/block['name'],
                              lineage, ids[start:start+size], full['labels'], spec['widths'][0],
                              (spec['io_workers'], spec['prefetch_audio'])))
        cpu = dict(config['execution'])
        del cpu['io_workers']
        values, _ = map_cpu(validate_block, tasks, workers=cpu.pop('cpu_workers'), **cpu)
        pairs = {uid: probability for task, rows in zip(tasks, values, strict=True)
                 for uid, probability in zip(task[2], rows, strict=True)}
        if len(pairs) != saved['recordings'] or sum(len(t[2]) for t in tasks) != len(pairs):
            raise ValueError('validated scores did not cover the full population exactly once')
        return spec, full, pairs, path/'entry'
    merged = read_pin(config['merged'])
    specs, receipts = [], []
    for lane in config['lanes']:
        path, ops = Path(lane['package']), Path(lane['operations'])
        score = path/'entry/score.json'
        admission = read_pin(lane['admission'])
        collected = read_pin(lane['collected'])
        audit = read_pin(lane['audit'])
        state = read(ops/'score-inspect.json')
        spec = score_spec(score)
        if (admission['entry_pins']['score.json'] != file_hash(score)
                or state['Id'] != audit['container_id']
                or state['Id'] != read(ops/'score-launch.json')['container_id']
                or state['State']['Status'] != 'exited' or state['State']['ExitCode'] != 0
                or state['State']['OOMKilled'] or audit['passed'] is not True
                or audit['container_exited'] is not True
                or audit['block_range'] != spec['formal']['block_range']
                or collected['full_sha256'] != spec['full']['sha256']
                or collected['policy_id'] != spec['formal']['policy_id']
                or collected['policy_sha256'] != spec['policy_sha256']
                or collected['admission_sha256'] != audit['admission_sha256']):
            raise ValueError('collected score lane is detached from the audited runtime')
        specs.append(spec)
        receipts.append((path, collected, audit))
    if [r[2]['recordings'] for r in receipts] != [x['recordings'] for x in merged['lanes']]:
        raise ValueError('score lanes differ from merged receipt')
    source = specs[0]
    first = receipts[0][0]/'entry'
    full = audit_roster(first, source, read_pin(dict(path=first/'panel.json', sha256=source['panel']['sha256'])))
    if (merged['passed'] is not True or merged['container_exited'] is not True
            or merged['recordings'] != len(full['rows'])
            or merged['pairs'] != len(full['rows'])*len(full['labels'])
            or merged['checkpoint_sha256'] != source['formal']['checkpoint_sha256']
            or merged['updates'] != source['formal']['updates']):
        raise ValueError('full score identity differs from merged audit')
    check_partition(source, specs, len(full['rows']), 0)
    replicas, block_size = len(source['devices']), source['formal']['recordings_per_block']
    tasks = []
    for spec, (path, receipt, _) in zip(specs, receipts, strict=True):
        if (any(spec[k] != source[k] for k in ('full', 'full_shards', 'cards', 'training', 'policy_sha256',
                                            'devices', 'widths', 'streaming', 'io_workers', 'prefetch_audio'))
                or any(spec['formal'][k] != source['formal'][k] for k in
                       ('policy_id', 'checkpoint_sha256', 'image', 'updates', 'recordings_per_block'))):
            raise ValueError('incompatible score lane')
        if len(receipt['workers']) != replicas:
            raise ValueError('incomplete score worker receipt')
        for ordinal, worker in enumerate(receipt['workers']):
            if worker['device'] != spec['devices'][ordinal]:
                raise ValueError('invalid score worker order')
            ids = [r['id'] for r in full['rows'][ordinal::replicas]]
            width, = spec['widths']
            blocks = {b['name']: b['sha256'] for b in worker['blocks']}
            offsets = scoring_offsets(spec, len(ids))
            expected = [f'block-{offset//block_size:06d}.json' for offset in offsets]
            if set(blocks) != set(expected) or len(blocks) != len(worker['blocks']):
                raise ValueError('score receipt coverage differs')
            for offset, name in zip(offsets, expected, strict=True):
                block = path/'collected/score'/f'worker-{ordinal}'/name
                tasks.append((blocks[name], block, scoring_lineage(spec, ordinal),
                              ids[offset:offset+block_size], full['labels'], width,
                              (spec['io_workers'], spec['prefetch_audio'])))
    map_io(lambda t: checked_file(t[1], t[0]), tasks, workers=config['execution']['io_workers'])
    cpu = dict(config['execution'])
    del cpu['io_workers']
    values, _ = map_cpu(validate_block, [t[1:] for t in tasks], workers=cpu.pop('cpu_workers'), **cpu)
    probs = {uid: probability for task, rows in zip(tasks, values, strict=True)
             for uid, probability in zip(task[3], rows, strict=True)}
    if len(probs) != len(full['rows']) or sum(len(t[3]) for t in tasks) != len(probs):
        raise ValueError('score recording coverage differs')
    return source, full, probs, first


def checked_file(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f'frozen input changed: {path}')


def norm_text(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def eligible(config, full):
    real_root = Path(config['release']['path'])
    real_manifest = read_pin(dict(path=real_root/'MANIFEST.json', sha256=config['release']['sha256']))
    real = jsonl(pinned(real_root, real_manifest, 'learning.jsonl'))
    selection = jsonl(pinned(real_root, real_manifest, 'selection.jsonl'))
    synth = read_pin(config['synthetic'])
    calibration = read_pin(config['calibration'])
    native = Path(config['native']['path'])
    native_manifest = read_pin(dict(path=native/'MANIFEST.json', sha256=config['native']['sha256']))
    native_ids = {r['id']: r['source_ids'] for split in ('learning', 'selection')
                  for r in jsonl(pinned(native, native_manifest, split+'.targets.jsonl'))}
    data = Path(config['annotation']['path'])
    checked_file(data, config['annotation']['sha256'])
    wording = {str(row['slurp_id']): norm_text(row['sentence']) for row in jsonl(data)}
    blocked = calibration + selection
    blocked_groups = {r['source_group'] for r in blocked}
    blocked_hashes = {r['audio_sha256'] for r in blocked}
    blocked_ids = {sid for r in blocked for sid in native_ids[r['id']]}
    blocked_text = {wording[sid] for sid in blocked_ids}
    originals = {r['id']: (False, r) for r in real}
    originals.update({r['id']: (True, r) for r in synth})
    if len(originals) != len(real)+len(synth) or len(originals) != len(full['rows']):
        raise ValueError('TRAIN membership changed')
    selected, hash_labels = {}, defaultdict(set)
    excluded = Counter()
    for row in full['rows']:
        uid = row['id']
        synthetic, meta = originals[uid]
        if ({k: row[k] for k in ('id','intent','audio','audio_sha256')}
                != {k: meta[k] for k in ('id','intent','audio','audio_sha256')}
                or row['synthetic'] is not synthetic or meta['role'] != 'learning'
                or meta['official_split'] != 'train' or meta['known_pending_source'] is not False):
            raise ValueError('TRAIN metadata differs from scored audio')
        sha = row['audio_sha256']
        hash_labels[sha].add(row['intent'])
        group = meta['source_group']
        if not group:
            raise ValueError('missing source group')
        if group in blocked_groups or sha in blocked_hashes:
            excluded['heldout_group_or_audio'] += 1
            continue
        if synthetic and (meta['slurp_id'] in blocked_ids or norm_text(meta['annotation_text']) in blocked_text):
            excluded['heldout_synthetic_source_or_text'] += 1
            continue
        selected[uid] = dict(row, group=group, text=(norm_text(meta['annotation_text']) if synthetic else
                                                    wording[native_ids[uid][0]]))
    seen, clean = set(), {}
    # Prefer the native recording over a byte-identical synthesized duplicate.
    for uid, row in sorted(selected.items(), key=lambda pair: (pair[1]['synthetic'], pair[0])):
        sha = row['audio_sha256']
        if len(hash_labels[sha]) != 1:
            excluded['conflicting_gold'] += 1
        elif sha in seen:
            excluded['duplicate_audio'] += 1
        else:
            seen.add(sha)
            clean[uid] = row
    return clean, calibration, dict(excluded)


def select_rows(clean, probs, labels, selection, margin, seed, epsilon):
    if not 0 < epsilon < .5 or 1-epsilon == 1:
        raise ValueError('invalid probability clipping epsilon')
    label_index = {label: i for i, label in enumerate(labels)}

    def seeded(uid):
        return hashlib.sha256(f'{seed}:{uid}'.encode()).hexdigest(), uid

    annotated, easy = {}, []
    for uid, row in clean.items():
        gold = label_index[row['intent']]
        prob = probs[uid]
        rival = max((i for i in range(len(labels)) if i != gold), key=prob.__getitem__)
        gap = prob[gold]-prob[rival]
        kind = 'error' if gap < 0 else 'tie' if gap == 0 else 'boundary' if gap < margin else 'easy'
        annotated[uid] = dict(row, gold=gold, competitor=rival, ref_gap=gap, stratum=kind)
        if kind == 'easy':
            easy.append(uid)
    existing = set(easy)
    for kind, metric in (
        ('positive_underconfidence', lambda r, p: 1-p[r['gold']]),
        ('negative_overconfidence', lambda r, p: math.fsum(-math.log1p(-min(p[i], 1-epsilon))
                                                           for i in range(len(p)) if i != r['gold'])),
    ):
        ranked = sorted(existing, key=lambda uid: (-metric(annotated[uid], probs[uid]), seeded(uid)))
        for uid in ranked[:selection['probability_examples_per_type']]:
            existing.remove(uid)
            annotated[uid]['stratum'] = kind
    hard = annotated.keys()-existing
    if not hard or not existing:
        raise ValueError('both hard examples and correctly ranked replay are required')
    boundaries = {(annotated[uid]['gold'], annotated[uid]['competitor']) for uid in hard}
    words = {(annotated[uid]['gold'], annotated[uid]['text']) for uid in hard}

    def priority(uid):
        r = annotated[uid]
        return ((r['gold'], r['text']) not in words,
                (r['gold'], r['competitor']) not in boundaries and (r['competitor'], r['gold']) not in boundaries,
                seeded(uid))

    buckets = defaultdict(list)
    for uid in existing:
        buckets[annotated[uid]['gold']].append(uid)
    for group in buckets.values():
        group.sort(key=priority)
    fraction = Fraction(str(selection['easy_fraction']))
    requested = math.ceil(len(hard)*fraction/(1-fraction))
    target = min(requested, len(existing))
    balanced = [buckets[i][depth] for depth in range(selection['replay_class_priority'])
                for i in sorted(buckets, key=lambda j: seeded(labels[j])) if len(buckets[i]) > depth]
    replay = set(balanced[:target])
    replay.update(sorted(existing-replay, key=priority)[:target-len(replay)])
    result = {}
    for uid in sorted(hard | replay):
        row = annotated[uid].copy()
        del row['text']
        if uid in replay:
            row['stratum'] = 'replay'
        row['index'] = len(result)
        result[uid] = row
    return result, dict(replay_requested=requested, replay_actual=len(replay), replay_shortfall=requested-len(replay))


def target_rank_counts(target, gold):
    counts = dict(strict=0, tied=0, wrong=0)
    for epoch in target:
        probability = epoch.sigmoid()
        q_true = probability.gather(1, gold[:, None]).squeeze(1)
        q_rival = probability.scatter(1, gold[:, None], float('-inf')).amax(1)
        for k, mask in zip(counts, (q_true > q_rival, q_true == q_rival, q_true < q_rival), strict=True):
            counts[k] += int(mask.sum())
    return counts


def fit_mining_scale(source, full, probs, clean, calibration, audit, folds):
    import numpy as np
    from tools.reports.audit_card_probability_scale import fit_grouped_affine

    labels = {label: i for i, label in enumerate(full['labels'])}
    roster = {row['id']: row for row in full['rows']}
    ids = {r['id'] for r in calibration}
    groups = {r['source_group'] for r in calibration}
    sounds = {r['audio_sha256'] for r in calibration}
    if (len(ids) != len(calibration) or ids & clean.keys() or
            any(r['group'] in groups or r['audio_sha256'] in sounds for r in clean.values())):
        raise ValueError('calibration and mining must use disjoint TRAIN groups and recordings')
    for row in calibration:
        meta = roster.get(row['id'])
        if (meta is None or meta['synthetic'] is not False or
                any(meta[k] != row[k] for k in ('intent', 'audio_sha256'))):
            raise ValueError('calibration is not the frozen native TRAIN subset')
    p = np.array([probs[r['id']] for r in calibration], dtype=np.float64)
    if p.shape != (len(calibration), len(labels)) or not np.all((p > 0) & (p < 1)):
        raise ValueError('calibration requires complete interior probabilities')
    fitted = fit_grouped_affine(np.log(p) - np.log1p(-p),
                                np.array([labels[r['intent']] for r in calibration]),
                                [r['source_group'] for r in calibration], folds)
    return dict(fitted, schema='jev-card-source-train-mining-fit-v1', audit_sha256=audit['sha256'],
                checkpoint=source['formal']['checkpoint_sha256'], policy_id=source['formal']['policy_id'])


def build(config):
    dst = Path(config['output'])
    schedule = config['schedule']
    if 'training_layout' in config:
        schedule = tpo_schedule(config['training_layout'], schedule)
    check_paths({'card TPO targets': dst})
    source, full, probs, first = load_scores(config)
    labels = full['labels']
    clean, calibration, excluded = eligible(config, full)
    loss = config['loss']
    if (not 0 < loss['margin'] < 1 or not math.isfinite(loss['weight']) or loss['weight'] <= 0
            or loss.get('gate') != 'strict_target_top1' or type(schedule['epochs']) is not int or schedule['epochs'] < 1):
        raise ValueError('invalid single-card probability gap or schedule')
    mining = config.get('calibrated_mining')
    fresh_fit = config.get('fit_mining_scale')
    if fresh_fit is not None and (mining is None or 'calibration_fit' in config):
        raise ValueError('register either a fresh calibration or a pinned fit for mining')
    fit = None
    if 'select_mining' in config and mining is None:
        raise ValueError('Select pair mining requires the calibrated ordinary TRAIN miner')
    if mining is None:
        rows, replay = select_rows(clean, probs, labels, config['selection'], loss['margin'], schedule['seed'],
                                   config['reward']['probability_epsilon'])
    else:
        from multimodal_jev.card_calibrated_mining import mine
        fit = (fit_mining_scale(source, full, probs, clean, calibration, config['merged'], fresh_fit['folds'])
               if fresh_fit is not None else read_pin(config['calibration_fit']))
        if (fit['audit_sha256'] != config['merged']['sha256']
                or fit['checkpoint'] != source['formal']['checkpoint_sha256']
                or fit['calibration_recordings'] != len(calibration)):
            raise ValueError('calibrated mining parameters are bound to a different score audit')
        mining = dict(mining, a=fit['affine_slope'], b=fit['affine_bias'])
        if fresh_fit is None:
            mining['calibration_report_sha256'] = config['calibration_fit']['sha256']
        tails = None
        if 'select_mining' in config:
            from multimodal_jev.select_pair_mining import pair_tails
            select = config['select_mining']
            manifest_path = Path(select['pool_manifest'])
            pool_sha = file_hash(manifest_path)
            replacement = read_pin(dict(path=manifest_path, sha256=pool_sha))
            if (replacement['policy_id'] != source['formal']['policy_id']
                    or replacement['checkpoint_sha256'] != source['formal']['checkpoint_sha256']
                    or replacement['cards_sha256'] != source['cards']['sha256']
                    or replacement['labels'] != labels or replacement['roster_sha256'] != source['full']['sha256']
                    or replacement['files']['pool.json'] != select['source_edges_sha256']
                    or any(replacement['sources'][k] != config[k]['sha256'] for k in
                           ('calibration', 'annotation', 'release', 'synthetic', 'native'))):
                raise ValueError('Select pool does not belong to this TRAIN scoring endpoint')
            pool = read_pin(dict(path=manifest_path.parent/'pool.json', sha256=replacement['files']['pool.json']))
            high, stable, coverage = pair_tails(pool, clean, probs, labels, select)
            tails = high, stable
            mining['stable_share_of_replay'] = select['stable_share_of_replay']
        rows, replay = mine(clean, probs, labels, mining, select_tails=tails)
        if tails is not None:
            replay['select_tail_population'] = coverage
            mining['select_pool_manifest_sha256'] = pool_sha
            mining['select_quantiles'] = {k:select[k] for k in ('hard_tail_fraction', 'stable_tail_fraction',
                                                               'equivalent_cells')}
    batches = shuffled_batches(rows, schedule)
    target, batches, counts, audit, ordering = compile_schedule(
        dict(schedule=schedule, reward=config['reward'], updates=len(batches)), rows, batches, list(rows), probs)
    gold = torch.tensor([r['gold'] for r in rows.values()])
    gate_counts = target_rank_counts(target, gold)
    evidence = dict(eligible=len(clean), excluded=excluded, **replay,
                    strata=dict(Counter(r['stratum'] for r in rows.values())),
                    source_types=dict(Counter('synthetic' if r['synthetic'] else 'real' for r in rows.values())),
                    class_strata={label: dict(Counter(r['stratum'] for r in rows.values() if r['intent']==label))
                                  for label in labels}, source_groups=len({r['group'] for r in rows.values()}),
                    confusion_directions=dict(Counter(f"{r['intent']}/{labels[r['competitor']]}" for r in rows.values())),
                    target_rank=gate_counts)
    manifest = dict(schema='jev-tpo-reward-view-v1', source_policy=source['formal']['policy_id'],
                    source_policy_sha256=source['policy_sha256'],
                    release_sha256=config['release']['sha256'], reference_sha256=config['merged']['sha256'],
                    view_sha256=source['full']['sha256'], candidate_ids=labels,
                    card_input=dict(cards_sha256=source['cards']['sha256'], arm=read(first/'panel.json')['card_arm'],
                                    acoustic_common=full['acoustic_common'],
                                    checkpoint_sha256=source['formal']['checkpoint_sha256']),
                    schedule=schedule, recordings=len(rows), updates=len(batches), batch_real=counts,
                    real_exposures=sum(counts), probability_gap=loss, strata=evidence['strata'],
                    bidirectional_contrast=dict(reward=config['reward'], batch_order_sha256=ordering, audit=audit))
    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.card-tpo-', dir=dst.parent) as temp:
        stage = Path(temp)/'targets'
        stage.mkdir()
        for name, content in (
            ('rows.json', rows), ('batches.json', batches), ('calibration.json', calibration),
            ('population-audit.json', evidence),
        ):
            commit_json(stage/name, content)
        if config.get('publish_reserved_reference'):
            by_id = {row['id']: row for row in full['rows']}
            commit_json(stage/'reserved-reference.json', [
                dict(row=by_id[row['id']], probabilities=probs[row['id']])
                for row in calibration
            ])
        cards = first/'cards.json'
        checked_file(cards, manifest['card_input']['cards_sha256'])
        commit_file(stage/'cards.json', lambda stream: stream.write(cards.read_bytes()))
        reference = torch.tensor([probs[uid] for uid in rows], dtype=torch.float32)
        commit_file(stage/'targets.pt', lambda stream: torch.save(target, stream))
        commit_file(stage/'reference.pt', lambda stream: torch.save(reference, stream))
        if fresh_fit is not None:
            commit_json(stage/'mining-calibration.json', fit)
            mining['calibration_report_sha256'] = file_hash(stage/'mining-calibration.json')
        manifest['files'] = {p.name:file_hash(p) for p in sorted(stage.iterdir())}
        if mining is not None:
            realized_replay_fraction = evidence['strata']['replay'] / len(rows)
            if realized_replay_fraction != mining['replay_fraction']:
                raise ValueError('realized calibrated replay fraction differs')
            manifest.update(sampling=mining, full_score_roster_sha256=manifest['view_sha256'],
                            view_sha256=manifest['files']['rows.json'],
                            realized_replay_fraction=realized_replay_fraction)
        commit_json(stage/'MANIFEST.json', manifest)
        if dst.exists():
            checked_file(dst/'MANIFEST.json', file_hash(stage/'MANIFEST.json'))
            for name, sha in manifest['files'].items():
                checked_file(dst/name, sha)
        else:
            stage.rename(dst)
            sync_directory(dst.parent)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('local')
    args = parser.parse_args()
    config, _ = load_config(args.config, args.local)
    torch.set_num_threads(config['cpu_threads'])
    result = build(config)
    print(json.dumps({k:result[k] for k in ('recordings', 'updates', 'strata')}))
