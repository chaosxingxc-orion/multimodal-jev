"""Run the standard sealed Stage1 window using the configured training pool."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tarfile

from multimodal_jev.baseline import file_hash
from multimodal_jev.experiment_device_plan import deployments
from multimodal_jev.local_config import load_config
from tools.reports.card_evaluation_multihost import replica, spec, write
from tools.reports.card_scoring_multihost import remote
from tools.reports.native_seal_operations import save_once, validate_entry
from tools.reports.watch_stage1_first_updates import REMOTE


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
    result = []
    start = 0
    for rank, (node, deploy) in enumerate(pool):
        mounts = deploy['read_only_mounts']
        if deploy['image'] != base['image'] or deploy['shared_root'] != base['shared_root']:
            raise ValueError('Stage1 pool must preserve the admitted image and shared input paths')
        prepared = prior['by_node'][node]
        targets = {prepared+'/receipt.json': hashlib.sha256(receipt_raw).hexdigest(),
                   prepared+'/card-cache.json': receipt['cache_sha256'],
                   prepared+'/single.json': receipt['single_sha256']}
        packed = receipt['packed_acoustics']
        mount, = [m.split(':')[0] for m in mounts if m.endswith(':/jev-prior')]
        targets[mount + packed['path'].removeprefix('/jev-prior')] = packed['sha256']
        got = {p: h for h, p in (line.split(maxsplit=1) for line in
                                remote(deploy, 'sha256sum', '--', *targets).splitlines())}
        if got != targets:
            raise ValueError('reused prepared Stage1 bytes differ on '+node)
        paths = {p.name: file_hash(p) for p in (source/'training.json', source/'card-plan.json')}
        prepared_input = dict(root='/jev-work/prepare', receipt_sha256=targets[prepared+'/receipt.json'],
                              input_pins=paths)
        local = root/f'node-{rank}'
        entry = local/'entry'
        replica(source, entry, ignored={'finite.json', 'formal.json'})
        for role in ('finite', 'formal'):
            opts = spec(source, role)
            opts['prepared_input'] = prepared_input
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
        finite = json.loads((op/'finite-collected.json').read_bytes())
        if finite['replicated_ranks'] != node['ranks'] or finite['updates'] != 2 or not finite['engineering_prefix']:
            raise ValueError('missing finite admission for a formal Stage1 node')
        return raw, handle['container_id'], observed['records']

    with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
        results = list(pool.map(observe, nodes))
    configs, ids, records = zip(*results, strict=True)
    if len(set(configs)) != 1:
        raise ValueError('Stage1 replicas used different formal configs')
    config = json.loads(configs[0])
    rows = []
    for i in range(count):
        batch = [r for node, group in zip(nodes, records, strict=True)
                 for r in group[i*len(node['ranks']):(i+1)*len(node['ranks'])]]
        rows.append(summarize(batch, i+1, config))
    return dict(updates=rows, containers=list(ids), config_sha256=hashlib.sha256(configs[0]).hexdigest())


def execute(config):
    from threading import Lock
    from tools.reports.native_seal_operations import run_pool
    from multimodal_jev.card_experiment_config import settings

    root = Path(config['output'])
    plan = root/'pool.json'
    if not plan.exists():
        prepare(config)
    nodes = audit_plan(config)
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
    save_once(root/'training-finished.json', dict(passed=True, nodes=[n['node'] for n in nodes]))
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
