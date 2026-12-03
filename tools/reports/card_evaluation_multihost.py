"""Run the frozen endpoint block plan on local queues, then audit their union."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from multimodal_jev import evaluation_blocks as blocks
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_runtime_storage import check_paths
from tools.reports.card_scoring_shards import collect
from tools.reports.native_seal_operations import run, save_once
from tools.reports.prepare_tpo_windows import macros


def archive(root, entry, deploy, chains, mounts):
    path = root/'entry.tar'
    if not path.exists():
        with tarfile.open(path, 'x') as bundle:
            bundle.add(entry, arcname='entry')
    return dict(deploy, archive=str(path), entry_archive_sha256=file_hash(path),
                entry_pins={str(p.relative_to(entry)): file_hash(p) for p in entry.rglob('*.json')
                            if p.is_file() and not p.is_relative_to(entry/'outputs')
                            and (not p.is_relative_to(entry/'source') or p == entry/'source/FILES.json')},
                chains=[chains], read_only_mounts=mounts, device_group_lease=True, wait_for_lease=False)


def spec(entry, role):
    return blocks.read(entry/(role+'.json'))['macros']['NATIVE_SEAL_CONTAINER_CONFIG']


def write(entry, role, settings):
    commit_json(entry/(role+'.json'), macros('NATIVE_SEAL_CONTAINER_CONFIG', settings))


def replica(source, dest, *, ignored=()):
    import os

    def ignore(directory, names):
        return set(names).intersection(ignored) if Path(directory) == source else []

    shutil.copytree(source, dest, copy_function=os.link, ignore=ignore)


def prepare(root, pool, mounts, pre, prep, checks, calibration, workers, score_jobs, fit, finite,
            admission, endpoint_hosts):
    entry = root/'entry'
    widths = [len(d['devices']) for _, d in pool]
    world = sum(widths)
    if (not score_jobs or any(d['image'] != pool[0][1]['image']
                               or d['shared_root'] != pool[0][1]['shared_root'] for _, d in pool)):
        raise ValueError('pooled evaluation requires one fixed image and shared read-only inputs')
    if finite and admission:
        raise ValueError('choose one independent evaluation parity method')
    original_checks = [spec(entry, job['name']) for job in checks]
    ignored = {job['name']+'.json' for job in [*calibration, *checks, *workers]}
    lanes = []
    first = 0
    for i, ((node, deploy), width) in enumerate(zip(pool, widths, strict=True)):
        local = root/f'lane-{i}'
        lane = local/'entry'
        replica(entry, lane, ignored=ignored)
        stripe = dict(index=i, widths=widths)
        plan = lane/(prep['name']+'.json')
        plan.unlink()
        options = spec(entry, prep['name'])
        if finite:
            options['finite_policy_parity_shards'] = world
            options['pool_parity_shards'] = world
        resume = deploy.get('evaluation_resume_from')
        lane_mounts = list(mounts)
        witness_plan = []
        if resume is not None and checks:
            # HF must evaluate its selected rows even if their predictions were restored.
            # Give the witness its own empty queue with the identical logical plan.
            witness_queue = dict(options['queue'], root='/jev-work/parity-blocks')
            name = 'parity-block-plan'
            write(lane, name, dict(options, queue=witness_queue, pool_stripe=stripe,
                                   result_path='/jev-work/parity-planned.json'))
            witness_plan = [[dict(prep, name=name, collect='parity-planned.json')]]
        if resume is not None:
            prior = Path(resume)
            target = Path(deploy['remote_root'])
            if (not prior.is_absolute() or '..' in prior.parts or prior.name != 'sample-blocks'
                    or prior.is_relative_to(target) or target.is_relative_to(prior)):
                raise ValueError('resume requires a separate local queue from the same host')
            options['queue'] = dict(options['queue'], resume_from=resume)
            lane_mounts.append(f'{prior}:{prior}')
        write(lane, prep['name'], dict(options, pool_stripe=stripe))
        jobs, parity, cal = [], [], []
        for j, dev in enumerate(deploy['devices']):
            role = f'block-worker-{j}'
            job = dict(workers[0], name=role, devices=[dev], collect=role+'.json')
            opts = dict(spec(entry, workers[0]['name']), devices=[dev], pool_stripe=stripe,
                        output='/jev-work/'+role, result_path='/jev-work/'+role+'.json')
            write(lane, role, opts)
            jobs.append(job)
            if checks:
                role = f'hf-check-{j}'
                witness = dict(original_checks[0], devices=[dev], output='/jev-work/'+role,
                               result_path='/jev-work/'+role+'.json')
                if witness_plan:
                    witness['queue'] = witness_queue
                if finite:
                    witness['finite_policy_parity'] = dict(witness['finite_policy_parity'],
                                                           shard=first+j, shards=world)
                    witness['pool_parity_shards'] = world
                if admission:
                    witness.update(single_card_shard=first+j, single_card_shards=world)
                write(lane, role, witness)
                parity.append(dict(job, name=role, collect=role+'.json'))
            if calibration:
                role = f'calibration-{first+j}'
                write(lane, role, dict(spec(entry, calibration[0]['name']), devices=[dev],
                                       output='/jev-work/'+role, shard=first+j, shards=world))
                cal.append(dict(calibration[0], name=role, devices=[dev]))
        first += width
        asset_paths = {}
        for path, host in sorted(endpoint_hosts.items()):
            if deploy['host'] != host:
                staged = deploy['remote_root']+'-policies/'+str(len(asset_paths))
                lane_mounts.remove(f'{path}:{path}')
                asset_paths[path] = staged
        bindings = deploy.get('evaluation_input_paths', {})
        if bindings.keys() - {p.split(':')[1] for p in lane_mounts}:
            raise ValueError('evaluation host binding refers to an unknown input')
        lane_mounts = [f'{bindings.get(target, source)}:{target}'
                       for source, target in (p.split(':') for p in lane_mounts)]
        lane_mounts.extend(f'{staged}:{path}' for path, staged in asset_paths.items())
        common = dict(deploy, operations=str(local/'inference'))
        sealed = archive(local, lane, common, [*pre, [prep], *witness_plan, *([parity] if parity else []),
                                               *([cal] if cal else []), jobs], lane_mounts)
        lanes.append(dict(node=node, deployment=sealed, assets=asset_paths,
                          resume=bool(resume), workers=jobs, calibration=cal))
    config = dict(lanes=lanes, queue=spec(entry, 'score')['queue'], root=str(root),
                  endpoint_hosts=endpoint_hosts, mounts=lanes[0]['deployment']['read_only_mounts'],
                  fit=fit, score_jobs=score_jobs)
    commit_json(root/'multihost-evaluation.json', config)
    return config


def stage_asset(deployment, artifact, dest):
    from tools.reports.card_scoring_multihost import remote

    remote(deployment, 'mkdir', '-p', str(Path(dest).parent))
    exists = remote(deployment, 'sh', '-ec', 'if test -d "$1"; then echo yes; fi', 'sh', dest).strip()
    if not exists:
        incoming = remote(deployment, 'mktemp', '-d', dest+'.incoming-XXXXXXXX').strip()
        subprocess.run(['scp', '-o', 'BatchMode=yes', '-r', str(artifact),
                        f"{deployment['host']}:{incoming}/asset"], check=True,
                       timeout=deployment['transfer_timeout'])
        staged = incoming+'/asset'
    else:
        staged = dest
    pins = {staged+'/'+str(p.relative_to(artifact)): file_hash(p)
            for p in artifact.rglob('*') if p.is_file()}
    got = {p: h for h, p in (line.split(maxsplit=1) for line in
                            remote(deployment, 'sha256sum', '--', *pins).splitlines())}
    if not pins or pins != got:
        raise ValueError('transferred endpoint bytes differ')
    if not exists:
        remote(deployment, 'mv', '-T', '--no-clobber', staged, dest)
        remote(deployment, 'rmdir', incoming)


def copy_assets(root, lanes, endpoint_hosts):
    paths = sorted({p for lane in lanes for p in lane['assets']})
    assets = {}
    for i, path in enumerate(paths):
        target = root/f'policy-{i}'
        parent, name = Path(path).parent, Path(path).name
        if not name.startswith('policy-'):
            names = [f'{name}/policy', f'{name}/receipt.json']
        else:
            names = [name]
        collect_once(dict(host=endpoint_hosts[path]), str(parent), target, names)
        assets[path] = target/name

    def transfer(lane):
        for path, dest in lane['assets'].items():
            stage_asset(lane['deployment'], assets[path], dest)

    with ThreadPoolExecutor(max_workers=len(lanes)) as executor:
        list(executor.map(transfer, lanes))


def collect_once(deployment, remote_root, target, names):
    if target.exists():
        return
    with TemporaryDirectory(prefix='.collect-', dir=target.parent) as temp:
        path = Path(temp)/'outputs'
        collect(deployment['host'], remote_root, path, names)
        path.rename(target)


def merge_blocks(lane_outputs, manifest, namespace, dest, widths, workers):
    """Verify each node published its exact part of the same frozen plan."""
    if len(lane_outputs) != len(widths):
        raise ValueError('evaluation collection is missing a pool member')
    dest.mkdir()
    commit_json(dest/'plan.json', manifest)
    from multimodal_jev.context_execution import map_io

    for i, output in enumerate(lane_outputs):
        if blocks.checked_plan(output, namespace) != manifest:
            raise ValueError('evaluation hosts used different frozen block plans')
        assigned = blocks.pool_blocks(manifest, i, widths)
        expected = {b['key']+'.json' for b in assigned}
        if {p.name for p in output.glob('block-*.json')} != expected:
            raise ValueError(f'evaluation node {i} is missing blocks or published foreign blocks')

        def verify(block):
            products = blocks.read_block(output, manifest, block)
            blocks.publish(dest, manifest, block, products)

        map_io(verify, assigned, workers=workers)


def execute(config):
    from tools.reports.native_seal_operations import joint_device_lease

    root = Path(config['root'])
    check_paths({'evaluation package': root})
    lanes = config['lanes']
    copy_assets(root, lanes, config['endpoint_hosts'])

    def infer(lane):
        d = lane['deployment']
        if run(d, resume=True, joint_lease=True):
            raise ValueError('endpoint inference failed on ' + lane['node'])

    with joint_device_lease([lane['deployment'] for lane in lanes]):
        with ThreadPoolExecutor(max_workers=len(lanes)) as executor:
            list(executor.map(infer, lanes))

    def fetch(lane):
        d = lane['deployment']
        operations = Path(d['operations'])
        dest = operations.parent/'collected'
        names = ['sample-blocks', *(job['name'] for job in lane['calibration'])]
        collect_once(d, d['remote_root'], dest, names)
        return dest

    with ThreadPoolExecutor(max_workers=len(lanes)) as executor:
        outputs = list(executor.map(fetch, lanes))
    primary = lanes[0]['deployment']
    queue = config['queue']
    original = root/'entry'
    final = root/'union'
    entry = final/'entry'
    opts = spec(original, 'score')
    paths = [p/'sample-blocks' for p in outputs]
    manifest = blocks.checked_plan(paths[0], queue['namespace'])
    widths = [len(lane['deployment']['devices']) for lane in lanes]
    if not entry.exists():
        final.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix='.union-', dir=final) as directory:
            staging = Path(directory)/'entry'
            prepare_union(staging, original, paths, manifest, queue, widths, opts, lanes, outputs, config['fit'])
            staging.rename(entry)
    chains = config['score_jobs']
    if config['fit']:
        chains = [[dict(chains[0][0], name='calibration-fit', collect='thresholds.json')], *chains]
    # Reuse the primary's independently verified local evaluation cache.
    stage_mounts = list(config['mounts'])
    for p in spec(original, 'score')['endpoints'].values():
        path = p['cache']['output']
        if Path(path).is_relative_to('/jev-work'):
            stage_mounts.append(primary['remote_root'] + path.removeprefix('/jev-work') + ':' + path)
    final_deploy = archive(final, entry, dict(primary, operations=str(final/'ops'),
        remote_root=primary['remote_root']+'-union', tag=primary['tag']+'-union'), chains, stage_mounts)
    if run(final_deploy, resume=True):
        raise ValueError('merged evaluation failed independent score audit')
    result = blocks.read(final/'ops/score-collected.json')
    observed = result['evaluation_device_pool']
    expected = [(lane['node'], device) for lane in lanes for device in lane['deployment']['devices']]
    if [(row['node'], row['device']) for row in observed] != expected:
        raise ValueError('evaluation worker devices differ from the frozen pool')
    result['device_pool'] = [dict(node=lane['node'], devices=lane['deployment']['devices'])
                             for lane in lanes]
    save_once(root/'metrics.json', result)
    return result


def prepare_union(entry, original, paths, manifest, queue, widths, opts, lanes, outputs, fit_thresholds):
    replica(original, entry, ignored={'score.json', 'calibration-fit.json'})
    (entry/'outputs').mkdir()
    merge_blocks(paths, manifest, queue['namespace'], entry/'outputs/sample-blocks', widths, opts['io_workers'])
    opts['queue'] = dict(queue, root='/jev-entry/outputs/sample-blocks')
    all_jobs = []
    device_pool = []
    for i, (lane, output) in enumerate(zip(lanes, outputs, strict=True)):
        d = lane['deployment']
        for job in lane['workers']:
            p = Path(d['operations'])/(job['name']+'-collected.json')
            receipt = blocks.read(p)
            device, = job['devices']
            if receipt['devices'] != [device] or receipt['plan_sha256'] != manifest['sha256']:
                raise ValueError('evaluation worker does not match its allocated accelerator')
            device_pool.append(dict(node=lane['node'], device=device, blocks=len(receipt['blocks'])))
            if 'replica_audit' in opts and not any(l['resume'] for l in lanes):
                name = f'evaluation-worker-{i}-{device}.json'
                commit_json(entry/name, receipt)
                all_jobs.append(dict(device=device, host=lane['node'], receipt='/jev-entry/'+name))
        for job in lane['calibration']:
            replica(output/job['name'], entry/'outputs'/job['name'])
    if 'replica_audit' in opts:
        if all_jobs:
            opts['replica_audit']['workers'] = all_jobs
        else:
            opts.pop('replica_audit')
    opts['evaluation_device_pool'] = device_pool
    write(entry, 'score', opts)
    if fit_thresholds:
        fit = spec(original, 'calibration-fit')
        fit['shards'] = ['/jev-entry/outputs/'+job['name'] for lane in lanes for job in lane['calibration']]
        write(entry, 'calibration-fit', fit)
