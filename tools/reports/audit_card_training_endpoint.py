"""Collect the exact completed Stage1 checkpoint and frozen inputs for scoring."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json, sync_directory
from multimodal_jev.local_config import load_config
from tools.reports.native_seal_operations import verify_memory
from tools.reports.stop_card_stage1_at_epoch import endpoint, inspect, read, remote


def audit(c):
    final = Path(c['output'])
    final.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.'+final.name+'-', dir=final.parent) as tmp:
        work = Path(tmp)/'endpoint'
        _audit(c, work, final)
        if final.exists():
            # Accept only the exact one-file prefix left by the former auditor.
            if (final.is_symlink() or not final.is_dir() or {p.name for p in final.iterdir()} != {'training.json'}
                    or (final/'training.json').is_symlink()
                    or file_hash(final/'training.json') != file_hash(work/'training.json')):
                raise ValueError('existing endpoint is not the verified legacy training prefix')
            backup = final.with_name(final.name+'.legacy-prefix')
            if backup.exists():
                raise FileExistsError(backup)
            final.rename(backup)
        work.rename(final)
        sync_directory(final.parent)


def _audit(c, output, final):
    operations = Path(c['operations'])
    handle_path = operations/'formal-launch.json'
    launch = read(handle_path)
    host, cid = launch['host'], launch['container_id']
    original = inspect(launch)
    verify_memory(original, launch['argv'])
    if (original['State']['Status'] != 'exited' or original['State']['Running']
            or original['State']['Pid'] != 0 or original['State']['ExitCode'] != 0
            or read(operations/'formal-wait.json') != {'exit_code': 0}
            or read(operations/'formal-inspect.json')['Id'] != cid):
        raise ValueError('the exact training container has not exited successfully')
    output.mkdir(parents=True, exist_ok=False)
    root = Path(launch['remote_root'])
    training = output/'training.json'
    training.write_bytes(remote(host, 'cat', str(root/'formal/config.json')).stdout)
    train = read(training)
    collected = read(operations/'formal-collected.json')
    nodes = c.get('replicated_nodes')
    node_configs = {}
    if nodes:
        if nodes[0]['deployment']['operations'] != str(operations):
            raise ValueError('the primary operation must be first in the Stage1 pool')
        for node in nodes:
            op = Path(node['deployment']['operations'])
            h = read(op/'formal-launch.json')
            state = inspect(h)
            verify_memory(state, h['argv'])
            local = read(op/'formal-collected.json')
            config_raw = remote(h['host'], 'cat', str(Path(h['remote_root'])/'formal/config.json')).stdout
            from hashlib import sha256
            config_sha = sha256(config_raw).hexdigest()
            config = json.loads(config_raw)
            finite = op/'finite-collected.json'
            if ('training_graph' in config and config.get('finite_graph_admission') != dict(
                    path='/jev-work/finite/receipt.json', sha256=file_hash(finite))):
                raise ValueError('Stage1 formal configuration does not bind the local finite receipt')
            shared = lambda cfg: {k:v for k,v in cfg.items() if k != 'finite_graph_admission'}
            if (any(h[k] != node['deployment'][k] for k in ('host', 'remote_root'))
                    or state['State']['Status'] != 'exited' or state['State']['ExitCode'] != 0
                    or state['State']['Running'] or state['State']['Pid'] != 0
                    or read(op/'formal-wait.json') != {'exit_code': 0}
                    or read(op/'formal-inspect.json')['Id'] != h['container_id']
                    or local['replicated_ranks'] != node['ranks']
                    or local['config_sha256'] != config_sha or shared(config) != shared(train)
                    or any(local[k] != collected[k] for k in ('updates', 'epoch_end_updates'))):
                raise ValueError('Stage1 node did not commit the common endpoint')
            node_configs[h['host']] = config_sha
    dynamic = 'token_buckets' in train
    evidence = {}
    if dynamic:
        from multimodal_jev.card_training_admission import completed_update
        updates = completed_update(train, collected)
        if (collected['engineering_prefix'] is not False or collected['config_sha256'] != file_hash(training)
                or collected['token_buckets'] != train['token_buckets'] or c.get('updates', updates) != updates):
            raise ValueError('bucket endpoint differs from admitted formal configuration')
        evidence['epoch_end_updates'] = collected['epoch_end_updates']
        if 'instance_epoch' in train:
            if (collected['instance_epoch'] != train['instance_epoch']
                    or collected['instance_negative_manifest_sha256'] != train['instance_negative_manifest']['sha256']):
                raise ValueError('training source differs from the frozen instance manifest')
            evidence['stage1_instance_epoch'] = train['instance_epoch']
    elif 'updates' in c:
        updates = c['updates']
    else:
        design = Path(c['package'])/'entry/design.json'
        if file_hash(design) != read(operations/'formal-admission.json')['entry_pins']['design.json']:
            raise ValueError('Stage1 design differs from the admitted package')
        updates = read(design)['stage1']['total_updates']
    if ((not dynamic and train['stop_update'] != updates) or train['source_contract']['base_id'] != train['base_id']
            or read(operations/'formal-collected.json')['stop_update' if train['start_update'] else 'updates'] != updates):
        raise ValueError('training receipt differs from the registered endpoint')
    proof = endpoint(dict(updates=updates, training=dict(sha256=file_hash(training)),
                          hash_timeout_seconds=c['hash_timeout_seconds'], completed_window=True,
                          replicated_nodes=nodes, node_configs=node_configs, **evidence), train, launch)
    views = {'/jev-entry': root/'entry', '/jev-work': root}
    for mount in launch['argv']:
        if mount.endswith(':ro') and mount.count(':') == 2:
            source, destination, _ = mount.split(':')
            views[destination] = Path(source)

    def collect(container_path, filename, expected=None):
        path = Path(container_path)
        for mount in sorted(views, key=len, reverse=True):
            if path.is_relative_to(mount):
                remote_path = views[mount]/path.relative_to(mount)
                local = output/filename
                local.write_bytes(remote(host, 'cat', str(remote_path)).stdout)
                digest = file_hash(local)
                if expected is not None and digest != expected:
                    raise ValueError(f'endpoint input changed: {filename}')
                return dict(path=str(final/filename), sha256=digest)
        raise ValueError('endpoint input was not mounted in the stopped container')

    inputs = {'training': dict(path=str(final/'training.json'), sha256=file_hash(training))}
    for key, name in [('single_card', 'cards'), ('layout_cache', 'acoustics')]:
        source = train[key]
        inputs[name] = collect(source['path'], name+'.json', source['sha256'])
    entry = Path(c['package'])/'entry'
    for name, filename in [('synthetic', 'synthetic.json'), ('real_lengths', 'native-lengths.json')]:
        path = entry/filename
        expected = read(operations/'formal-admission.json')['entry_pins'][filename]
        if file_hash(path) != expected:
            raise ValueError(f'frozen training input changed: {filename}')
        inputs[name] = dict(path=str(path), sha256=expected)
    (output/'source').mkdir()
    manifest = collect(str(Path(train['source_policy'])/'MANIFEST.json'), 'source/MANIFEST.json')
    source = read(output/'source/MANIFEST.json')
    if (source['policy_id'] != train['source_policy_id'] or source['contract'] != train['source_contract']):
        raise ValueError('fresh source manifest differs from the training contract')
    checkpoint_manifest = output/'endpoint-manifest.json'
    checkpoint_manifest.write_bytes(remote(host, 'cat', str(Path(proof['policy'])/'MANIFEST.json')).stdout)
    if file_hash(checkpoint_manifest) != proof['manifest_sha256']:
        raise ValueError('checkpoint manifest changed after audit')
    inputs.update(policy=str(final/'source'), policy_sha256=manifest['sha256'])
    commit_json(output/'inputs.json', inputs)
    commit_json(output/'inspect.json', original)
    if 'stage1_instance_epoch' in evidence:
        proof['stage1_instance_epoch'] = evidence['stage1_instance_epoch']
    commit_json(output/'receipt.json', dict(proof, passed=True, container_exited=True,
                 completed_window=True, ranks=sum(len(n['ranks']) for n in nodes) if nodes else len(train['physical_devices']),
                 container_id=cid, host=host,
                 launch_sha256=file_hash(handle_path), config_sha256=file_hash(training),
                 exit_code=0, inspect_sha256=file_hash(output/'inspect.json'),
                 inputs_sha256=file_hash(output/'inputs.json')))


if __name__ == '__main__':
    audit(load_config(*sys.argv[1:])[0])
