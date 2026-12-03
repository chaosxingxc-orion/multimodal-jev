"""Create a reusable projected TRAIN pack with a configured device pool."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from multimodal_jev.baseline import file_hash
from multimodal_jev.experiment_device_plan import deployments
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.source_snapshot import freeze
from multimodal_jev.projected_audio_pack import SCHEMA, binding
from tools.reports.card_evaluation_multihost import archive, collect_once, stage_asset, write
from tools.reports.card_scoring_multihost import remote
from tools.reports.native_seal_operations import run_pool, save_once


def read(path):
    return json.loads(Path(path).read_bytes())


def run(c):
    root = Path(c['output'])
    root.mkdir(exist_ok=True, parents=True)
    pool = deployments(c, 'stage1')
    training = read(Path(c['package'])/'entry/training.json')
    source = read(c['prepared']['receipt'])['packed_acoustics']
    if file_hash(c['prepared']['receipt']) != c['prepared']['receipt_sha256']:
        raise ValueError('prepared audio identity changed')
    projection = binding(training, source, pool[0][1]['image'])
    population = training['batch_config']['source_queries']
    receipt = root/'receipt.json'
    if receipt.is_file():
        published = read(receipt)
        pin = published['pin']
        if (pin['binding'] != projection or published['population'] != population
                or not {node for node, _ in pool} <= published['by_node'].keys()
                or file_hash(root/'pack/index.json') != pin['sha256']):
            raise ValueError('published projection is incompatible with the current package')
        return
    options = read(c['execution_design']['path'])['acoustic_projection']
    jobs = []
    for i, (node, deploy) in enumerate(pool):
        if projection != binding(training, source, deploy['image']):
            raise ValueError('acoustic projection requires a common fixed runtime image')
        work = root/f'node-{i}'
        entry = work/'entry'
        snap_path = work/'source.json'
        if not snap_path.is_file():
            entry.mkdir(parents=True)
            snap = freeze(Path.cwd(), entry/'source', patterns=options['source_patterns'],
                          io_workers=options['io_workers'])
            shutil.copyfile(Path(c['package'])/'entry/native-seal-container.json',
                            entry/'native-seal-container.json')
            save_once(snap_path, snap)
        snap = read(snap_path)
        part = dict(path=source['path'], binding=projection, source=source, model=training['model'],
                    batch_recordings=options['batch_recordings'], cpu_threads=options['cpu_threads'],
                    devices=len(deploy['devices']), node_index=i, node_count=len(pool))
        if not (entry/'projection.json').exists():
            write(entry, 'projection', dict(phase='projected_audio', projection=part, output='/jev-work/projection',
                  io_workers=options['io_workers'], source=dict(root='/jev-entry/source', sha256=snap['manifest_sha256'])))
        finite = next(job for group in read(Path(c['package'])/'operations-local.json')['macros'][
            'NATIVE_SEAL_OPERATIONS_CONFIG']['chains'][0] for job in group if job['name']=='finite')
        job = dict(finite, name='projection', collect='projection/receipt.json', devices=deploy['devices'])
        requested = dict(deploy, operations=str(work/'ops'), remote_root=deploy['remote_root']+'-projection',
                         tag=deploy['tag']+'-projection', idle_devices=deploy['devices'])
        jobs.append(archive(work, entry, requested, [[job]], deploy['read_only_mounts']))
    run_pool(jobs)
    output = root/'pack'
    if not output.exists():
        def collect(job):
            i, deploy = job
            witness = read(Path(deploy['operations'])/'projection-collected.json')
            if witness['binding'] != projection or witness['population'] <= 0:
                raise ValueError('unexpected projection shard receipt')
            collect_once(deploy, deploy['remote_root'], root/f'collected-{i}', ['projection'])
        with ThreadPoolExecutor(max_workers=len(jobs)) as threads:
            list(threads.map(collect, enumerate(jobs)))
        with TemporaryDirectory(prefix='.pack-', dir=root) as temporary:
            target = Path(temporary)
            entries, parts = {}, {}
            token = None
            for i, deploy in enumerate(jobs):
                local = root/f'collected-{i}'/'projection'
                witness = read(Path(deploy['operations'])/'projection-collected.json')
                if file_hash(local/'index.json') != witness['sha256']:
                    raise ValueError('projection shard index changed')
                index = read(local/'index.json')
                token = index['token'] if token is None else token
                if (index['schema'] != SCHEMA or index['binding'] != projection or index['token'] != token
                        or entries.keys() & index['entries'].keys() or parts.keys() & index['parts'].keys()):
                    raise ValueError('conflicting projected shards')
                for name, proof in index['parts'].items():
                    path = local/name
                    if path.stat().st_size != proof['size'] or file_hash(path) != proof['sha256']:
                        raise ValueError(f'projection shard changed: {name}')
                    (target/name).hardlink_to(path)
                entries.update(index['entries'])
                parts.update(index['parts'])
            if len(entries) != population:
                raise ValueError('incomplete projected TRAIN input')
            commit_json(target/'index.json', dict(schema=SCHEMA, binding=projection, token=token,
                                                  entries=entries, parts=parts))
            target.rename(output)
    pin = dict(path='/jev-projected-audio/index.json', binding=projection, sha256=file_hash(output/'index.json'))
    def copy(item):
        node, deploy = item
        path = deploy['remote_root']+'-projected-audio'
        stage_asset(deploy, output, path)
        return node, path
    with ThreadPoolExecutor(max_workers=len(pool)) as threads:
        by_node = dict(threads.map(copy, pool))
    save_once(receipt, dict(pin=pin, by_node=by_node, population=population))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('local')
    args = parser.parse_args()
    run(load_config(args.config, args.local)[0])
