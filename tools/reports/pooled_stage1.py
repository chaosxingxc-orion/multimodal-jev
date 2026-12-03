"""Run the standard sealed Stage1 window using the configured training pool."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from subprocess import CalledProcessError
import tarfile

from multimodal_jev.baseline import file_hash
from multimodal_jev.experiment_device_plan import deployments
from multimodal_jev.local_config import load_config
from tools.reports.card_evaluation_multihost import replica, spec, write
from tools.reports.card_scoring_multihost import remote
from tools.reports.native_seal_operations import save_once, validate_entry
from tools.reports.watch_stage1_first_updates import REMOTE


def host_asset(path, mounts):
    """Resolve a runtime input using the most specific container bind mount."""
    expected = Path(path)
    for container, host in sorted(mounts.items(), key=lambda item: -len(item[0].parts)):
        if expected.is_relative_to(container):
            return host / expected.relative_to(container)
    raise ValueError(f'Stage1 input is outside the declared mounts: {path}')


def release_assets(training, read_pinned):
    """Collect the original provenance needed even when audio features are packed."""
    from multimodal_jev.slurp_official_training import SCHEMA as legacy_schema

    root = Path(training['release'])
    manifest_path = root/'MANIFEST.json'
    digest = training.get('mixed', {}).get('real_release_sha256', training['release_sha256'])
    manifest = read_pinned(manifest_path, digest)
    assets = {root/name: sha for name, sha in manifest['files'].items()}
    assets[manifest_path] = digest
    if manifest['schema'] == legacy_schema:
        config_path = root/'publication-config.json'
        config = read_pinned(config_path, assets[config_path])
        assets.update({Path(name): sha for name, sha in config['pins'].items()})
        source = Path(config['source'])
        source_manifest_path = source/'MANIFEST.json'
        source_manifest = read_pinned(source_manifest_path, assets[source_manifest_path])
        for role in ('learning', 'selection'):
            for kind in ('requests', 'targets'):
                name = f'{role}.{kind}.jsonl'
                assets[source/name] = source_manifest['files'][name]
    return assets


def verify_prepared_inputs(pool, training, receipt, prior, timeout):
    prepared_paths = prior['by_node']
    def bindings(deploy, prepared):
        shared = Path(deploy['shared_root'])
        result = {shared: shared, Path('/jev-work/prepare'): Path(prepared)}
        for bind in deploy['read_only_mounts']:
            host, container = map(Path, bind.split(':'))
            if container in result:
                raise ValueError(f'duplicate Stage1 mount destination: {container}')
            result[container] = host
        return result

    first_node, first_deploy = pool[0]
    coordinator = bindings(first_deploy, prepared_paths[first_node])

    def read_pinned(path, sha):
        raw = remote(first_deploy, 'cat', '--', str(host_asset(path, coordinator)), timeout=timeout)
        if hashlib.sha256(raw.encode()).hexdigest() != sha:
            raise ValueError(f'Stage1 prepared input changed: {path}')
        return json.loads(raw)

    assets = release_assets(training, read_pinned)
    assets.update({Path(p): sha for p, sha in training['pins'].items()})
    packed = receipt['packed_acoustics']
    index = Path(packed['path'])
    prepared = Path('/jev-work/prepare')
    assets.update({index: packed['sha256'], prepared/'receipt.json': prior['receipt_sha256'],
                   prepared/'card-cache.json': receipt['cache_sha256'],
                   prepared/'single.json': receipt['single_sha256']})
    seed = prior.get('ema_seed')
    if seed is not None:
        seed_root = Path(seed['root'])
        proof_path = seed_root/'base-means.json'
        proof = read_pinned(proof_path, seed['sha256'])
        assets.update({proof_path: seed['sha256'], seed_root/'base-means.pt': proof['sha256']})
    projected = prior.get('projected_audio')
    if projected:
        pin = projected['pin']
        projection_path = Path(pin['path'])
        projection = read_pinned(projection_path, pin['sha256'])
        assets[projection_path] = pin['sha256']
        assets.update({projection_path.parent/name: part['sha256'] for name, part in projection['parts'].items()})
    policy_path = prepared/'policy/MANIFEST.json'
    policy_raw = remote(first_deploy, 'cat', '--', str(host_asset(policy_path, coordinator)), timeout=timeout)
    policy = json.loads(policy_raw)
    if policy['policy_id'] != receipt['policy_id'] or policy['contract']['base_id'] != training['base_id']:
        raise ValueError('prepared policy identity differs')
    assets[policy_path] = hashlib.sha256(policy_raw.encode()).hexdigest()
    assets.update({policy_path.parent/name: sha for name, sha in policy['files'].items()})
    entries = read_pinned(index, packed['sha256'])['entries']
    part_sizes = {}
    for part, offset, size, *_ in entries.values():
        part_sizes[part] = max(part_sizes.get(part, 0), offset + size)
    if len(entries) != receipt['population'] or len(part_sizes) != packed['parts']:
        raise ValueError('incomplete prepared Stage1 acoustic index')

    def verify(item):
        node, deploy = item
        try:
            mounts = bindings(deploy, prepared_paths[node])
            # The process runs as the image user, which can differ from the SSH
            # account. Verify from the same mount namespace without any devices.
            for path in assets:
                host_asset(path, mounts)
            args = ['docker', 'run', '--rm', '--pull=never', '--network=none']
            for container, host in mounts.items():
                args += ['--mount', f'type=bind,source={host},target={container},readonly']
            targets = {str(p): h for p, h in assets.items()}
            got = {p: h for h, p in (line.split(maxsplit=1) for line in
                                    remote(deploy, *args, '--entrypoint', '/usr/bin/sha256sum',
                                           deploy['image'], '--', *targets, timeout=timeout).splitlines())}
            if got != targets:
                raise ValueError('content differs: ' + ', '.join(p for p in targets if got.get(p) != targets[p]))
            parts = {str(host_asset(index.parent/f'part-{part}.bin', mounts)): length
                     for part, length in part_sizes.items()}
            got = {p: int(n) for n, p in (line.split(maxsplit=1) for line in
                                         remote(deploy, 'stat', '-c', '%s %n', '--', *parts,
                                                timeout=timeout).splitlines())}
            if got != parts:
                raise ValueError('acoustic shard size differs: ' + ', '.join(p for p in parts if got.get(p) != parts[p]))
            return node, dict(pinned_files=len(targets), acoustic_parts=len(parts))
        except CalledProcessError as exc:
            raise ValueError(f'Stage1 prepared input check exited {exc.returncode} on {node}; see stderr') from None
        except Exception as exc:
            raise ValueError(f'Stage1 prepared input check failed on {node}: {exc}') from exc

    with ThreadPoolExecutor(max_workers=len(pool)) as threads:
        return dict(threads.map(verify, pool))


def prepare(config):
    pool = deployments(config, 'stage1')
    if not pool:
        raise ValueError('Stage1 requires a configured device pool')
    package = Path(config['package'])
    source = package/'entry'
    base = json.loads((package/'operations-local.json').read_bytes())['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
    validate_entry(base, ('prepare', 'finite', 'formal'))
    training = json.loads((source/'training.json').read_bytes())
    if [d['devices'] for _, d in pool] != training['replicated_dp']['devices_by_node']:
        raise ValueError('the Stage1 entry was compiled for a different accelerator pool')
    root = Path(config['output'])
    options = spec(source, 'finite')
    prior = config['prepared']
    receipt_raw = Path(prior['receipt']).read_bytes()
    receipt = json.loads(receipt_raw)
    if hashlib.sha256(receipt_raw).hexdigest() != prior['receipt_sha256']:
        raise ValueError('prepared Stage1 receipt changed')
    if (receipt['population'] != training['batch_config']['source_queries']
            or receipt['base_id'] != training['base_id']
            or options['compiled_single']['sha256'] != receipt['single_sha256']):
        raise ValueError('prepared policy, cards or TRAIN population differ')
    if 'projected_audio_receipt' in config:
        from multimodal_jev.projected_audio_pack import binding
        projection = json.loads(Path(config['projected_audio_receipt']).read_bytes())
        if (projection['pin']['binding'] != binding(training, receipt['packed_acoustics'], base['image'])
                or projection['population'] != receipt['population']):
            raise ValueError('projection does not match this training package')
        mount = Path(projection['pin']['path']).parent
        pool = [(node, dict(deploy, read_only_mounts=[*deploy['read_only_mounts'],
                 f"{projection['by_node'][node]}:{mount}"])) for node, deploy in pool]
        prior = dict(prior, projected_audio=projection)
    for _, deploy in pool:
        if deploy['image'] != base['image'] or deploy['shared_root'] != base['shared_root']:
            raise ValueError('Stage1 pool must preserve the admitted image and shared input paths')
    inputs = verify_prepared_inputs(pool, training, receipt, prior, config['hash_timeout_seconds'])
    result = []
    start = 0
    for rank, (node, deploy) in enumerate(pool):
        mounts = deploy['read_only_mounts']
        prepared = prior['by_node'][node]
        paths = {p.name: file_hash(p) for p in (source/'training.json', source/'card-plan.json')}
        prepared_input = dict(root='/jev-work/prepare', receipt_sha256=prior['receipt_sha256'],
                              input_pins=paths)
        local = root/f'node-{rank}'
        entry = local/'entry'
        replica(source, entry, ignored={'finite.json', 'formal.json'})
        for role in ('finite', 'formal'):
            opts = spec(source, role)
            opts['prepared_input'] = prepared_input
            if 'projected_audio' in prior:
                opts['projected_audio'] = prior['projected_audio']['pin']
            if 'ema_seed' in prior:
                if 'base_means' in opts:
                    raise ValueError('multiple Stage1 EMA seeds configured')
                opts['base_means'] = prior['ema_seed']
            write(entry, role, opts)
        jobs = {job['name']: dict(job, devices=deploy['devices']) for group in base['chains'][0]
                for job in group if job['name'] in ('finite', 'formal')}
        archive = local/'entry.tar'
        with tarfile.open(archive, 'x') as bundle:
            bundle.add(entry, arcname='entry')
        out = dict(deploy, operations=str(local/'ops'), archive=str(archive),
                   entry_archive_sha256=file_hash(archive),
                   entry_pins=dict(base['entry_pins'], **{role+'.json': file_hash(entry/(role+'.json'))
                                                         for role in jobs}),
                   chains=[[[jobs['finite']], [jobs['formal']]]], idle_devices=deploy['devices'],
                   wait_for_lease=False, device_group_lease=True,
                   static_torchrun=dict(rank=rank, rendezvous=config['rendezvous'], interface=deploy['interface']),
                   read_only_mounts=[*mounts, prepared+':/jev-work/prepare'])
        ranks = list(range(start, start + len(deploy['devices'])))
        start += len(ranks)
        result.append(dict(node=node, ranks=ranks, deployment=out))
        from tools.reports.prepare_tpo_windows import macros
        save_once(local/'operations-local.json', macros('NATIVE_SEAL_OPERATIONS_CONFIG', out))
    save_once(root/'prepared-inputs.json', inputs)
    save_once(root/'pool.json', result)
    return result


def audit_plan(config):
    root = Path(config['output'])
    pool = deployments(config, 'stage1')
    proof = json.loads((root/'pool.json').read_bytes())
    if [(n['node'], n['deployment']['host'], n['deployment']['devices']) for n in proof] != [
            (node, d['host'], d['devices']) for node, d in pool]:
        raise ValueError('prepared Stage1 package does not match the configured pool')
    for node in proof:
        validate_entry(node['deployment'], ('finite', 'formal'))
    save_once(root/'admission.json', dict(passed=True, devices=sum(len(n['ranks']) for n in proof)))
    return proof


def first_updates(nodes, count, timeout):
    from tools.reports.collect_card_first_updates import summarize
    from tools.reports.stop_card_stage1_at_epoch import inspect
    from tools.reports.native_seal_operations import verify_memory

    def observe(node):
        d = node['deployment']
        op = Path(d['operations'])
        handle = json.loads((op/'formal-launch.json').read_bytes())
        state = inspect(handle)
        verify_memory(state, handle['argv'])
        if handle['host'] != d['host'] or handle['remote_root'] != d['remote_root']:
            raise ValueError('formal Stage1 container differs from the frozen node binding')
        base = d['remote_root']+'/formal'
        opts = dict(root=base, ranks=node['ranks'], updates=count, timeout=timeout)
        observed = json.loads(remote(d, 'python3', '-c', REMOTE.replace('CONFIG', repr(opts), 1),
                                     timeout=timeout+30))
        raw = remote(d, 'cat', base+'/config.json').encode()
        config = json.loads(raw)
        finite_raw = (op/'finite-collected.json').read_bytes()
        finite = json.loads(finite_raw)
        if (finite['replicated_ranks'] != node['ranks'] or finite['updates'] != 2
                or finite['engineering_prefix'] is not True or config['engineering_prefix'] is not False
                or config['training_dispatch_allowed'] is not True):
            raise ValueError('missing finite admission for a formal Stage1 node')
        admission = config.pop('finite_graph_admission', None)
        if admission is not None and admission != dict(
                path='/jev-work/finite/receipt.json', sha256=hashlib.sha256(finite_raw).hexdigest()):
            raise ValueError('formal Stage1 used a different local finite receipt')
        return config, hashlib.sha256(raw).hexdigest(), handle['container_id'], observed['records']

    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        results = list(pool.map(observe, nodes))
    configs, config_shas, ids, records = zip(*results, strict=True)
    if any(c != configs[0] for c in configs):
        raise ValueError('Stage1 replicas used different formal configs')
    config = configs[0]
    rows = []
    for i in range(count):
        batch = [r for node, group in zip(nodes, records, strict=True)
                 for r in group[i*len(node['ranks']):(i+1)*len(node['ranks'])]]
        rows.append(summarize(batch, i+1, config))
    return dict(updates=rows, containers=list(ids), config_sha256=list(config_shas))


def execute(config):
    from threading import Lock
    from tools.reports.native_seal_operations import run_pool
    from multimodal_jev.card_experiment_config import settings

    root = Path(config['output'])
    plan = root/'pool.json'
    if not plan.exists():
        prepare(config)
    nodes = audit_plan(config)
    finished = root/'training-finished.json'
    expected = dict(passed=True, nodes=[n['node'] for n in nodes])
    if finished.exists():
        if json.loads(finished.read_bytes()) != expected:
            raise ValueError('completed Stage1 does not match the configured nodes')
        collect_endpoint(config, nodes)
        return
    if any((Path(n['deployment']['operations'])/'formal-launch.json').exists() for n in nodes):
        raise ValueError('existing Stage1 launch without completed training evidence; do not redispatch')
    started = set()
    lock = Lock()
    defaults = settings('startup_audit', {})
    def finish_first_updates():
        proof = first_updates(nodes, defaults['updates'], defaults['timeout_seconds'])
        save_once(root/'first-updates.json', proof)

    with ThreadPoolExecutor(max_workers=1) as observer:
        future = None

        def launched(index, role):
            nonlocal future
            if role == 'formal':
                with lock:
                    started.add(index)
                    if len(started) == len(nodes) and future is None:
                        if not (root/'first-updates.json').exists():
                            future = observer.submit(finish_first_updates)

        run_pool([n['deployment'] for n in nodes], on_started=launched)
        if future is not None:
            future.result()
        elif not (root/'first-updates.json').exists():
            finish_first_updates()
    save_once(finished, expected)
    collect_endpoint(config, nodes)


def collect_endpoint(config, nodes):
    if 'endpoint' in config and not (Path(config['endpoint'])/'receipt.json').is_file():
        from tools.reports.audit_card_training_endpoint import audit
        audit(dict(operations=nodes[0]['deployment']['operations'], output=config['endpoint'],
                   package=config['package'], hash_timeout_seconds=config['hash_timeout_seconds'],
                   replicated_nodes=nodes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('local')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    config, _ = load_config(args.config, args.local)
    if args.prepare_only:
        if not (Path(config['output'])/'pool.json').exists():
            prepare(config)
        audit_plan(config)
    else:
        execute(config)
