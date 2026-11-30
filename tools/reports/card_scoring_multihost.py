"""Dispatch the audited endpoint's TRAIN blocks across the available scoring hosts."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from tools.reports.audit_card_scoring_benchmark import audit, compare, predictions, read
from tools.reports.card_scoring_benchmark import pinned, scoring_offsets
from tools.reports.card_scoring_shards import collect
from tools.reports.native_seal_operations import idle_npus, run


def remote(deployment, *args, timeout=55):
    return subprocess.check_output(
        ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
         deployment['host'], shlex.join(args)], text=True, timeout=timeout)


def available(deployment, devices, cache):
    try:
        with Path(deployment['lease']).open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not set(devices) <= idle_npus(remote(deployment, 'npu-smi', 'info')):
                return 'devices busy'
            active = remote(deployment, 'docker', 'ps', '-q').split()
            if active:
                for container in json.loads(remote(deployment, 'docker', 'inspect', *active)):
                    mappings = {d['PathOnHost'] for d in container['HostConfig']['Devices'] or []}
                    if mappings & {f'/dev/davinci{i}' for i in devices}:
                        return 'devices mapped by ' + container['Name']
            image = remote(deployment, 'docker', 'image', 'inspect', '--format',
                           '{{.Id}}', deployment['image']).strip()
            if image != deployment['image']:
                return 'frozen image differs'
            remote(deployment, 'test', '-d', cache)
            return None
    except (OSError, subprocess.SubprocessError) as exc:
        return f'{type(exc).__name__}: host or device lease unavailable'


def validate_stripes(source, specs, population):
    count = len(specs)
    if not count or [s['formal']['block_stripe'] for s in specs] != [
            [i, count] for i in range(count)]:
        raise ValueError('missing, extra or reordered TRAIN scoring stripes')
    for spec in specs:
        formal = {k: v for k, v in spec['formal'].items() if k != 'block_stripe'}
        if dict(spec, formal=formal) != source:
            raise ValueError('scoring stripe differs from the frozen source')
    devices = len(source['devices'])
    block_size = source['formal']['recordings_per_block']
    for device in range(devices):
        rows = len(range(device, population, devices))
        expected = list(range(0, rows, block_size))
        actual = sorted(offset for spec in specs for offset in scoring_offsets(spec, rows))
        if actual != expected:
            raise ValueError('TRAIN scoring stripe coverage differs')


def prepare_stripe(root, parent, deployment, cache, policy, spec):
    entry = root/'entry'
    entry.mkdir(parents=True)
    # The entry tree is local and immutable. Only the per-host score manifest differs.
    import os
    import shutil

    for path in (parent/'entry').iterdir():
        if path.name == 'score.json':
            continue
        dest = entry/path.name
        if path.is_dir():
            shutil.copytree(path, dest, copy_function=os.link)
        else:
            os.link(path, dest)
    commit_json(entry/'score.json', dict(schema='jev-local-macros-v1',
                macros=dict(NATIVE_SEAL_CONTAINER_CONFIG=spec)))
    archive = root/'entry.tar'
    with tarfile.open(archive, 'x') as tar:
        tar.add(entry, arcname='entry')
    pins = dict(parent_deployment_pins(parent))
    pins['score.json'] = file_hash(entry/'score.json')
    return dict(deployment, archive=str(archive), entry_archive_sha256=file_hash(archive),
                entry_pins=pins, device_group_lease=True, wait_for_lease=False,
                idle_devices=spec['devices'],
                read_only_mounts=[*deployment.get('read_only_mounts', []),
                                  f"{policy}:{spec['policy']}", f"{cache}:{spec['synthetic_cache']}"])


def parent_deployment_pins(root):
    return read(root/'operations.json')['entry_pins']


def run_stripe(root, deployment):
    if run(deployment):
        raise ValueError(f"scoring stripe failed on {deployment['host']}")
    collect(deployment['host'], deployment['remote_root'], root/'collected', ['score'])
    report = audit(root/'collected/score', root/'entry', Path(deployment['operations']))
    report.pop('confusion')
    commit_json(root/'audit.json', report)
    return report


def block_tasks(root, source, full, score):
    """Resolve every block through the audited lane, worker and block hashes."""
    from tools.reports.card_scoring_benchmark import scoring_lineage

    refs = score['lanes']
    if score['score_sha256'] != file_hash(root/'entry/score.json'):
        raise ValueError('combined TRAIN scoring source differs')
    paths = [root/f"lane-{i}" for i in range(len(refs))]
    specs = [pinned(dict(path=p/'entry/score.json', sha256=pin['score_sha256']))[
        'macros']['NATIVE_SEAL_CONTAINER_CONFIG'] for p, pin in zip(paths, refs, strict=True)]
    validate_stripes(source, specs, len(full['rows']))
    tasks = []
    replicas = len(source['devices'])
    width, = source['widths']
    size = source['formal']['recordings_per_block']
    for path, spec, pin in zip(paths, specs, refs, strict=True):
        proof = pinned(dict(path=path/'audit.json', sha256=pin['audit_sha256']))
        if (proof['passed'] is not True or proof['container_exited'] is not True
                or any(proof[k] != v for k, v in (
                    ('recordings', pin['recordings']), ('checkpoint_sha256', score['checkpoint_sha256']),
                    ('policy_id', score['policy_id']), ('full_sha256', score['full_sha256']),
                    ('policy_sha256', score['policy_sha256']), ('labels', score['labels']),
                    ('replicas_per_device', score['replicas_per_device'])))):
            raise ValueError('combined TRAIN score lane identity differs')
        for i, wp in enumerate(proof['workers']):
            worker_root = path/'collected/score'/f'worker-{i}'
            worker = pinned(dict(path=worker_root/'result.json', sha256=wp['result_sha256']))
            ids = [r['id'] for r in full['rows'][i::replicas]]
            lineage = scoring_lineage(spec, i)
            if worker['device'] != source['devices'][i] or worker['lineage'] != lineage:
                raise ValueError('TRAIN score worker identity differs')
            for offset, block in zip(scoring_offsets(spec, len(ids)), worker['blocks'], strict=True):
                if block['name'] != f'block-{offset//size:06d}.json':
                    raise ValueError('TRAIN score block order differs')
                tasks.append((block['sha256'], worker_root/block['name'], lineage,
                              ids[offset:offset+size], full['labels'], width,
                              (spec['io_workers'], spec['prefetch_audio'])))
    expected = {row['id'] for row in full['rows']}
    actual = [uid for task in tasks for uid in task[3]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('combined TRAIN score recording coverage differs')
    return tasks


def execute(config):
    from tools.reports.prepare_card_scoring_benchmark import package

    start = time.monotonic()
    root = Path(config['output'])
    primary = config['deployment']
    offers = config['multihost']
    devices = primary['devices']
    caches = [config['formal']['synthetic_cache'], *(o['synthetic_cache'] for o in offers)]
    deployments = [primary, *(o['deployment'] for o in offers)]
    if (len({d['host'] for d in deployments}) != len(deployments)
            or any(d['image'] != primary['image'] or d['shared_root'] != primary['shared_root']
                   for d in deployments)
            or any(d['devices'] != devices for d in deployments)):
        raise ValueError('scoring hosts must be distinct and use the same image and device layout')
    # Build the source once with the existing endpoint and population checks.
    parent = package(config)
    spec = read(root/'entry/score.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    endpoint = read(Path(config['formal']['epoch_handoff'])/'receipt.json')
    with ThreadPoolExecutor(max_workers=len(deployments)) as pool:
        reasons = list(pool.map(available, deployments, [devices]*len(deployments), caches))
    if reasons[0] is not None:
        raise ValueError('primary scoring host unavailable: ' + reasons[0])
    # Copy just the audited LoRA/head bundle. Base weights and acoustic caches
    # remain at their shared or preexisting read-only locations.
    active = [(d, cache) for d, cache, reason in zip(deployments, caches, reasons, strict=True)
              if reason is None]
    commit_json(root/'host-selection.json', dict(hosts=[
        dict(host=d['host'], selected=reason is None, reason=reason)
        for d, reason in zip(deployments, reasons, strict=True)]))
    local_policy = None
    policy = Path(endpoint['policy'])
    if len(active) > 1:
        collect(primary['host'], str(policy.parent), root/'assets', [policy.name])
        local_policy = root/'assets'/policy.name
        manifest = pinned(dict(path=local_policy/'MANIFEST.json', sha256=endpoint['manifest_sha256']))
        for name, digest in manifest['files'].items():
            path = local_policy/name
            if not path.is_relative_to(local_policy) or '..' in Path(name).parts or file_hash(path) != digest:
                raise ValueError('transferred endpoint assets differ')

    panel = read(root/'entry/panel.json')
    full = read(root/'entry/full.json')
    specs = [dict(spec, formal=dict(spec['formal'], block_stripe=[i, len(active)]))
             for i in range(len(active))]
    validate_stripes(spec, specs, len(full['rows']))

    def launch(i):
        deployment, cache = active[i]
        path = root/f'lane-{i}'
        if i == 0:
            deployment = dict(deployment, remote_root=primary['remote_root'],
                              operations=parent['operations'], chains=parent['chains'])
            target = policy
        else:
            deployment = dict(deployment, chains=parent['chains'])
            asset_root = Path(deployment['remote_root'] + '-assets')
            remote(deployment, 'mkdir', '-p', str(asset_root.parent))
            remote(deployment, 'mkdir', str(asset_root))
            target = asset_root/policy.name
            subprocess.run(['scp', '-o', 'BatchMode=yes', '-r', str(local_policy),
                            f"{deployment['host']}:{asset_root}"], check=True,
                           timeout=deployment['transfer_timeout'])
        if remote(deployment, 'sha256sum', str(target/'MANIFEST.json')).split()[0] != endpoint['manifest_sha256']:
            raise ValueError('remote scoring manifest differs from the audited endpoint')
        actual = prepare_stripe(path, root, deployment, cache, target, specs[i])
        began = time.monotonic()
        report = run_stripe(path, actual)
        return path, report, time.monotonic()-began

    with ThreadPoolExecutor(max_workers=len(active)) as pool:
        lanes = list(pool.map(launch, range(len(active))))

    def panel_probabilities(path):
        output = {}
        for index in range(len(devices)):
            ids = [row['id'] for row in panel['rows'][index::len(devices)]]
            width, = spec['widths']
            prob, _ = predictions(read(path/'collected/score'/f'worker-{index}/replica-0'/f'batch-{width}.json'),
                                  ids, panel['labels'], width)
            output.update(prob)
        return output

    reference = panel_probabilities(lanes[0][0])
    parity = [compare(panel, reference, panel_probabilities(path), spec['probability_atol'])
              for path, _, _ in lanes[1:]]
    if any(item[key] for item in parity for key in
           ('probabilities_over_atol', 'top1_disagreements', 'class_rank_disagreements')):
        raise ValueError(f'cross-host scoring parity failed: {parity}')
    recordings = sum(proof['recordings'] for _, proof, _ in lanes)
    pairs = sum(proof['pairs'] for _, proof, _ in lanes)
    if recordings != len(full['rows']) or pairs != recordings*len(full['labels']):
        raise ValueError('aggregate scoring population differs')
    first = lanes[0][1]
    report = {k: first[k] for k in ('updates', 'checkpoint_sha256', 'policy_id', 'policy_sha256',
                                   'full_sha256', 'labels', 'batch_rows', 'replicas_per_device')}
    report.update(passed=True, container_exited=True, recordings=recordings, pairs=pairs,
                  hosts=len(lanes), devices=len(lanes)*len(devices),
                  score_sha256=file_hash(root/'entry/score.json'), cross_host_parity=parity,
                  lanes=[dict(host=d['host'], recordings=proof['recordings'], seconds=elapsed,
                              container_id=proof['container_id'], pilot=proof['pilot'],
                              audit_sha256=file_hash(path/'audit.json'),
                              score_sha256=file_hash(path/'entry/score.json'))
                         for (d, _), (path, proof, elapsed) in zip(active, lanes, strict=True)],
                  wall_seconds=time.monotonic()-start)
    block_tasks(root, spec, full, report)
    commit_json(root/'audit.json', report)
    return report
