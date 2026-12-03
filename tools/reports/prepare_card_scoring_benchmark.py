"""Freeze the scoring benchmark and dispatch it through the native operations runner."""
import argparse
import ipaddress
import re
import json
from pathlib import Path
from multimodal_jev.card_training_admission import completed_update
import shlex
import shutil
import subprocess
import tarfile
import time

from multimodal_jev.baseline import file_hash
from multimodal_jev.card_device_config import device_count, physical_devices
from multimodal_jev.context_execution import map_io
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.local_runtime_storage import check_paths
from multimodal_jev.source_snapshot import freeze
from tools.reports.audit_card_scoring_benchmark import audit
from tools.reports.card_scoring_benchmark import concurrency, make_panel, pinned
from tools.reports.native_seal_operations import run


def validate_resume_config(current, prior, current_files, prior_files):
    """Allow reuse across the checkpoint serialization repair only."""
    def scoring_inputs(config):
        formal = dict(config['formal'])
        for name in ('resume_from', 'resume_config'):
            formal.pop(name, None)
        return {k: v for k, v in dict(config, formal=formal).items() if k != 'source'}

    checkpoint_repair_files = {
        'tools/reports/card_scoring_benchmark.py',
        'tools/reports/prepare_card_scoring_benchmark.py',
    }
    changed = {name for name in current_files.keys() | prior_files.keys()
               if current_files.get(name) != prior_files.get(name)}
    if (scoring_inputs(current) != scoring_inputs(prior)
            or current['source']['root'] != prior['source']['root']
            or current_files.keys() != prior_files.keys()
            or changed - checkpoint_repair_files):
        raise ValueError('resume requires identical scoring inputs and numerical runtime')


def ssh_limits(c):
    from multimodal_jev.card_experiment_config import settings, positive_int
    limits = settings('scoring_ssh', c)
    if not all(positive_int(v) for v in limits.values()):
        raise ValueError('positive scoring SSH timeouts required')
    return ['ssh', '-o', 'BatchMode=yes', '-o', f"ConnectTimeout={limits['connect_seconds']}"], limits['command_seconds']


def formal_policy(c, train, deploy):
    local = Path(c['formal']['epoch_handoff'])
    proof = json.loads((local/'receipt.json').read_bytes())
    capture = pinned(dict(path=local/'inspect.json', sha256=proof['inspect_sha256']))
    state = capture['State']
    source_devices = physical_devices(train['physical_devices'])
    mounts = [d for d in capture['HostConfig']['Devices']
              if re.fullmatch(r'/dev/davinci[0-9]+', d['PathOnHost'])]
    completed = proof.get('completed_window', False)
    updates = completed_update(train, proof) if completed else train['checkpoint_interval']
    stop = None if completed else json.loads((local/'stop-intent.json').read_bytes())
    if (proof['passed'] is not True or proof['container_exited'] is not True
            or proof['updates'] != updates
            or (not completed and updates >= train['stop_update'])
            or (completed and state['ExitCode'] != 0)
            or proof['config_sha256'] != c['inputs']['training']['sha256']
            or proof['container_id'] != capture['Id']
            or (stop and (stop['container_id'] != capture['Id']
                or any(stop[k] != proof[k] for k in ('policy', 'policy_id', 'manifest_sha256', 'checkpoint_sha256'))))
            or ('execution_design' not in c and proof['host'] != deploy['host'])
            or physical_devices(proof['devices']) != source_devices
            or sorted(d['PathOnHost'] for d in mounts) != sorted(f'/dev/davinci{i}' for i in source_devices)
            or any(d['PathInContainer'] != d['PathOnHost'] for d in mounts)
            or state['Running'] or state['Status'] != 'exited' or state['Pid'] != 0
            or state['OOMKilled'] or proof['exit_code'] != state['ExitCode']):
        raise ValueError('audited, deliberately stopped epoch endpoint on target host required')
    target = Path(proof['policy'])
    if not target.is_absolute() or ':' in str(target) or target.name != f'policy-{updates:04d}':
        raise ValueError('invalid stopped epoch policy path')
    expected = {str(target/'MANIFEST.json'): proof['manifest_sha256'],
                str(target.parent/f'checkpoint-{updates:04d}-committed.json'): proof['checkpoint_sha256']}
    ssh, timeout = ssh_limits(c)
    observed = subprocess.check_output([*ssh,
        proof['host'], shlex.join(['sha256sum', '--', *expected])], text=True, timeout=timeout)
    if {path: digest for digest, path in (line.split(maxsplit=1) for line in observed.splitlines())} != expected:
        raise ValueError('committed Stage1 checkpoint or manifest differs')
    return target, proof['manifest_sha256'], proof['policy_id'], proof['checkpoint_sha256']


def package(c):
    root = Path(c['output'])
    entry = root/'entry'
    repo = Path(__file__).resolve().parents[2]
    deploy = c['deployment'].copy()
    inputs = c['inputs']
    if isinstance(inputs, str):
        root_inputs = Path(c['formal']['epoch_handoff'])
        proof = json.loads((root_inputs/'receipt.json').read_bytes())
        inputs = pinned(dict(path=inputs,sha256=proof['inputs_sha256']))
        c = dict(c, inputs=inputs)
    policy = Path(inputs['policy'])
    names = ('training', 'cards', 'acoustics', 'synthetic', 'real_lengths')
    formal = c.get('formal')
    devices = physical_devices(deploy['devices'])
    if formal:
        check_paths({'scoring package': root})
        c = dict(c, replicas=device_count(devices, c, 'replicas'))
        if (len(c['widths']) != 1 or set(c['streaming']) != {'length_window'}
                or any(type(n) is not int or n < 1 for n in (
                    c['widths'][0], c['recordings_per_block'], c['streaming']['length_window'],
                    c['io_workers'], c['cpu_workers'], c['audit_min_parallel_blocks'],
                    c['torch_threads'], c['worker_timeout_seconds'], c['coordination_seconds'],
                    c['fsdp_timeout_seconds']))
                or type(c['prefetch_audio']) is not int or c['prefetch_audio'] < c['io_workers']
                or not ipaddress.IPv4Address(c['fsdp_master_addr']).is_loopback
                or type(c['fsdp_master_port']) is not int or not 0 < c['fsdp_master_port'] < 65536):
            raise ValueError('one positive batch width and a bounded streaming deployment required')
        train = pinned(inputs['training'])
        target, policy_sha, policy_id, checkpoint_sha = formal_policy(c, train, deploy)
        synthetic_cache = Path(formal['synthetic_cache'])
        if not synthetic_cache.is_absolute() or ':' in str(synthetic_cache):
            raise ValueError('absolute synthetic cache on target host required')
    deploy.pop('devices')
    entry.mkdir(parents=True)
    panel = make_panel(dict(c, **{n: inputs[n] for n in names},
                            policy=str(policy), policy_sha256=inputs['policy_sha256']), entry/'panel.json')
    if formal:
        policy_root = '/jev-endpoint'
        cache_root = '/jev-acoustic-prepare/synthetic-cache'
        mounts = [f'{target}:{policy_root}', f'{synthetic_cache}:{cache_root}']
        prior = None
        if formal.get('resume_from'):
            from multimodal_jev.container_identity import inspect_runtime

            origin = pinned(formal['resume_from'])
            ssh, timeout = ssh_limits(c)
            ssh.append(deploy['host'])
            state, = json.loads(subprocess.check_output([
                *ssh,
                shlex.join(['docker', 'inspect', origin['container_id']])], timeout=timeout))
            if (origin['host'] != deploy['host'] or state['Image'] != deploy['image']
                    or state['State']['Running'] or state['State']['Status'] != 'exited'
                    or state['State']['Pid'] != 0 or state['State']['OOMKilled']):
                raise ValueError('resume requires inspected stopped scoring container on the target host')
            inspect_runtime(state, origin)
            origin_root = Path(origin['remote_root'])
            resume = origin_root/'score'
            if (not origin_root.is_absolute() or '..' in origin_root.parts or ':' in str(origin_root)
                    or origin_root == Path(deploy['remote_root'])):
                raise ValueError('fresh destination required for scoring resume')
            if not resume.is_absolute() or not resume.is_relative_to(Path(deploy['remote_root']).parent):
                raise ValueError('isolated stopped scoring output required')
            runtime_binds = [
                *deploy.get('read_only_mounts', []), *mounts,
                f'{deploy["shared_root"]}:{deploy["shared_root"]}',
                f'{deploy["driver_root"]}:/usr/local/Ascend/driver',
            ]
            if any(f'{bind}:ro' not in state['HostConfig']['Binds'] for bind in runtime_binds):
                raise ValueError('resume requires identical read-only model and data bindings')
            prior_config_pin = formal['resume_from']['config_sha256']

            def copy_prior(remote_path, name, sha256):
                local = entry/name
                with local.open('xb') as stream:
                    subprocess.run([*ssh, shlex.join(['cat', '--', str(remote_path)])],
                                   stdout=stream, check=True, timeout=timeout)
                return pinned(dict(path=local, sha256=sha256))

            prior = copy_prior(origin_root/'entry/score.json', 'resume-score.json',
                               prior_config_pin)['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
            prior_files = copy_prior(origin_root/'entry/source/FILES.json', 'resume-files.json',
                                     prior['source']['sha256'])
            mounts.append(f'{resume}:/jev-score-resume')
        deploy['read_only_mounts'] = [*deploy.get('read_only_mounts', []), *mounts]
    elif inputs.get('synthetic_cache'):
        synthetic_cache = Path(inputs['synthetic_cache'])
        if not synthetic_cache.is_absolute() or ':' in str(synthetic_cache):
            raise ValueError('absolute synthetic cache on target host required')
        cache_root = '/jev-benchmark-synthetic-cache'
        deploy['read_only_mounts'] = [*deploy.get('read_only_mounts', []),
                                     f'{synthetic_cache}:{cache_root}']
        shutil.copytree(policy, entry/'policy')
        policy_root, policy_sha = '/jev-entry/policy', inputs['policy_sha256']
    else:
        from multimodal_jev.encoded_audio_cache import key_for
        keys = sorted({key_for(row['binding'])+'.pt' for row in panel['rows'] if row['synthetic']})
        synthetic = entry/'synthetic-cache'
        synthetic.mkdir()
        with subprocess.Popen([*ssh_limits(c)[0], inputs['cache_host'],
                                shlex.join(['docker', 'exec', inputs['cache_container'], 'tar', '-C',
                                            inputs['cache_path'], '-cf', '-', '--', *keys])],
                               stdout=subprocess.PIPE) as remote:
            with tarfile.open(mode='r|', fileobj=remote.stdout) as stream:
                stream.extractall(synthetic, filter='data')
            if remote.wait() or sorted(p.name for p in synthetic.iterdir()) != keys:
                raise ValueError('failed to transfer matched synthetic feature entries')
        shutil.copytree(policy, entry/'policy')
        policy_root, policy_sha = '/jev-entry/policy', inputs['policy_sha256']
        cache_root = '/jev-entry/synthetic-cache'
    for name in ('training', 'cards'):
        shutil.copyfile(inputs[name]['path'], entry/(name+'.json'))
    snapshot = freeze(repo, entry/'source', patterns=c['source_patterns'], io_workers=c['io_workers'])
    shutil.copyfile(repo/'configs/portable/operations/native-seal-container.json', entry/'native-seal-container.json')
    spec = {k:c[k] for k in ('widths','io_workers','prefetch_audio','torch_threads',
                             'worker_timeout_seconds','max_model_len','probability_atol','seed')}
    if 'scoring_reference' in c:
        spec['scoring_reference'] = c['scoring_reference']
    if 'streaming' in c:
        spec['streaming'] = c['streaming']
    if c.get('capture_host_memory'):
        spec['capture_host_memory'] = True
    spec.update(bind_inference_seed=True, phase='card_scoring_benchmark', devices=devices, output='/jev-work/score',
                worker_config='/jev-entry/score.json', policy=policy_root,
                policy_sha256=policy_sha, synthetic_cache=cache_root,
                source=dict(root='/jev-entry/source', sha256=snapshot['manifest_sha256']))
    entries = ('panel', 'training', 'cards')
    if formal:
        if c.get('reuse_packed_acoustics'):
            spec['packed_acoustics'] = dict(train['packed_acoustics'], path='/jev-scoring-acoustics/index.json')
        if 'projected_audio_receipt' in c:
            projection = json.loads(Path(c['projected_audio_receipt']).read_bytes())
            if train.get('projected_audio') != projection['pin'] or 'packed_acoustics' not in spec:
                raise ValueError('TRAIN scoring requires the Stage1 projection and independent raw-audio parity inputs')
            spec['projected_audio'] = projection['pin']
        entries += ('full', *(f'full-{i}' for i in range(len(devices))))
        spec.update(cpu_workers=c['cpu_workers'], audit_min_parallel_blocks=c['audit_min_parallel_blocks'],
                    seed=c['seed'])
        spec['formal'] = dict(policy_id=policy_id, updates=int(target.name.split('-')[-1]), image=deploy['image'],
                              checkpoint_sha256=checkpoint_sha, coordination_seconds=c['coordination_seconds'],
                              recordings_per_block=c['recordings_per_block'],
                              fsdp_timeout_seconds=c['fsdp_timeout_seconds'],
                              fsdp_master_addr=c['fsdp_master_addr'], fsdp_master_port=c['fsdp_master_port'])
        if 'concurrent_scoring' in c:
            spec['concurrent_scoring'] = c['concurrent_scoring']
            concurrency(spec)
        if formal.get('resume_from'):
            spec['formal']['resume_from'] = '/jev-score-resume'
            spec['formal']['resume_config'] = dict(path='/jev-entry/resume-score.json', sha256=prior_config_pin)
    for name in entries:
        spec[name] = dict(path=f'/jev-entry/{name}.json', sha256=file_hash(entry/(name+'.json')))
    if formal:
        spec['full_shards'] = [spec.pop(f'full-{i}') for i in range(len(devices))]
        if prior is not None:
            validate_resume_config(spec, prior, pinned(
                dict(path=entry/'source/FILES.json', sha256=spec['source']['sha256'])), prior_files)
    commit_json(entry/'score.json', dict(schema='jev-local-macros-v1',
                                        macros=dict(NATIVE_SEAL_CONTAINER_CONFIG=spec)))
    archive = root/'entry.tar'
    with tarfile.open(archive, 'x') as tar:
        tar.add(entry, arcname='entry')
    pins = ['score.json', 'source/FILES.json', 'native-seal-container.json',
            *(name+'.json' for name in entries)]
    if not formal:
        pins.append('policy/MANIFEST.json')
    elif prior is not None:
        pins.append('resume-score.json')
    deploy.update(archive=str(archive), entry_archive_sha256=file_hash(archive),
                  entry_pins=dict(map_io(lambda p: (p, file_hash(entry/p)), pins, workers=c['io_workers'])[0]),
                  chains=[[[dict(name='score', devices=devices, collect='score/receipt.json', **c['resources'])]]],
                  device_group_lease=True, wait_for_lease=bool(formal), idle_devices=devices)
    commit_json(root/'operations.json', deploy)
    return deploy


def execute(config):
    if 'multihost' in config or 'execution_design' in config:
        from tools.reports.card_scoring_multihost import execute as execute_multihost
        return execute_multihost(config)
    root = Path(config['output'])
    start = time.monotonic()
    deployment = package(config)
    if run(deployment):
        raise ValueError('scoring failed; see native operations receipts')
    collected = root/'collected'
    collected.mkdir()
    command = shlex.join(['tar', '-C', deployment['remote_root'], '-cf', '-', 'score'])
    with subprocess.Popen([*ssh_limits(config)[0], deployment['host'], command],
                          stdout=subprocess.PIPE) as remote:
        with tarfile.open(mode='r|', fileobj=remote.stdout) as stream:
            stream.extractall(collected, filter='data')
        if remote.wait():
            raise ValueError('scoring result transport failed')
    report = audit(collected/'score', root/'entry', Path(deployment['operations']))
    if config.get('formal'):
        confusion = dict(report.pop('confusion'), epoch=0, checkpoint_sha256=report['checkpoint_sha256'],
                         policy_id=report['policy_id'], full_sha256=report['full_sha256'])
        confusion_path = root/'confusion-epoch-1.json'
        commit_json(confusion_path, confusion)
        report['confusion_sha256'] = file_hash(confusion_path)
        report.update(wall_seconds=time.monotonic()-start, predictions_root=str(collected/'score'))
    commit_json(root/'audit.json', report)
    return report


def capacity(experiment, local):
    from tools.reports.experiment_ledger import plan
    from tools.reports.experiment_package import REGISTRY, committed

    selected = plan(experiment, states=('in_progress', 'planned'))
    pipeline = json.loads(committed(selected['commit'], REGISTRY/(selected['experiment_id']+'.json')))
    template = Path(pipeline['scoring_capacity_window'])
    if template.read_bytes() != committed(selected['commit'], template):
        raise ValueError('scoring capacity protocol differs from the committed ledger')
    return execute(load_config(template, local)[0])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('local')
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    c, _ = load_config(args.config, args.local)
    result = package(c) if args.prepare_only else execute(c)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
