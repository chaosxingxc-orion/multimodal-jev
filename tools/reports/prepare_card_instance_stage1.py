"""Package online or instance-sampled Stage1 from the same admitted layout and acoustic cache."""
from pathlib import Path
import shutil
import sys
import tarfile

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.source_snapshot import freeze
from tools.reports.card_scoring_benchmark import pinned
from tools.reports.prepare_tpo_windows import macros


def package(c):
    previous = Path(c['layout_package'])
    prior = pinned(dict(path=previous/'operations-local.json',sha256=c['layout_package_sha256']))
    prior = prior['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
    root = Path(c['output'])
    config = dict(c['deployment'])
    if any(config[k] != prior[k] for k in ('host','image','lease','devices','prepared_input','read_only_mounts')):
        raise ValueError('the new Stage1 must retain the admitted layout and environment')
    if config['remote_root'] == prior['remote_root'] or config['operations'] == prior['operations']:
        raise ValueError('the new Stage1 requires fresh output directories')
    online = 'class_logit_ema' in c
    if online and ('audit' in c or 'epoch' in c or 'resume_receipt' in c or 'interrupted_window' in c):
        raise ValueError('EMA and frozen per-instance mining are exclusive')
    if not online:
        audit = pinned(c['audit'])
        manifest = Path(c['audit']['path']).with_name('manifest.json')
        data = pinned(dict(path=manifest,sha256=audit['manifest_sha256']))
        if (audit['schema'] != 'jev-audited-instance-negative-manifest-v1'
                or data['schema'] != 'jev-stage1-instance-negatives-v1'
                or audit['epoch'] != c['epoch'] or data['epoch'] != c['epoch']
                or audit['reference'] != data['reference']
                or prior['entry_pins']['speech-partners.json'] != data['reference']['semantic_sha256']
                or len(data['rows']) != c['population'] or audit['recordings'] != c['population']):
            raise ValueError('instance manifest does not match the requested training epoch')
    entry = root/'entry'
    entry.mkdir(parents=True)
    old = previous/'entry'
    roles = ('prepare','finite','formal')
    changed = {f'{r}.json' for r in roles}
    for rel, sha in prior['entry_pins'].items():
        if rel not in changed and rel != 'source/FILES.json':
            if Path(rel).parent != Path('.'):
                raise ValueError('unexpected layout entry path')
            shutil.copyfile(old/rel,entry/rel)
            if file_hash(entry/rel) != sha:
                raise ValueError(f'layout dependency changed: {rel}')
    if not online:
        shutil.copyfile(manifest,entry/'instance-negatives.json')
        if file_hash(entry/'instance-negatives.json') != audit['manifest_sha256']:
            raise ValueError('instance manifest changed during package assembly')
        pin = dict(path='/jev-entry/instance-negatives.json',sha256=audit['manifest_sha256'])
    overlay = {}
    for key, ref in c.get('train_derived_cards', {}).items():
        source = Path(ref['path'])
        dst = entry/source.name
        shutil.copyfile(source,dst)
        if file_hash(dst) != ref['sha256']:
            raise ValueError('changed TRAIN-derived source card dependency')
        overlay[key] = dict(path='/jev-entry/'+dst.name,sha256=ref['sha256'])
    compiled = c.get('compiled_single')
    if compiled:
        path = entry/'compiled-single.json'
        shutil.copyfile(compiled['path'],path)
        cards = pinned(dict(path=path,sha256=compiled['sha256']))
        if not overlay or cards['plan'] != prior['entry_pins']['card-plan.json']:
            raise ValueError('compiled cards require the same frozen assignment plan')
    if overlay and (set(overlay) != {'bank','criteria'} or 'objective_study' in c):
        raise ValueError('TRAIN-derived cards require one inventory and its criteria')
    snap = freeze(Path(__file__).resolve().parents[2],entry/'source',patterns=c['source_patterns'],
                  io_workers=c['io_workers'])
    resume = None
    if not online and c['epoch']:
        proof = pinned(c['resume_receipt'])
        if (not proof['passed'] or proof['container_exited'] is not True or not proof['completed_window']
                or proof['host'] != config['host'] or proof['stage1_instance_epoch'] != c['epoch']-1
                or proof['checkpoint_sha256'] != data['reference']['checkpoint_sha256']
                or proof['policy_id'] != data['reference']['policy_id']):
            raise ValueError('second epoch reference and exact resume checkpoint must match')
        path = Path(proof['policy']).parent
        config['read_only_mounts'] = [*config['read_only_mounts'],str(path)+':/jev-instance-resume']
        resume = dict(root='/jev-instance-resume',step=proof['updates'],sha256=proof['checkpoint_sha256'])
    interrupted = c.get('interrupted_window')
    if interrupted:
        from tools.reports.stop_card_stage1_at_epoch import inspect, remote

        if resume or c['epoch'] != 0:
            raise ValueError('this recovery packaging requires the interrupted first epoch')
        launch = pinned(interrupted['launch'])
        if launch['host'] != config['host'] or launch['remote_root'] == config['remote_root']:
            raise ValueError('recovery requires a new window on the interrupted host')
        state = inspect(launch)['State']
        if state['Status'] != 'exited' or state['Running'] or state['ExitCode'] == 0:
            raise ValueError('recovery requires an exited, incomplete formal window')
        formal = Path(launch['remote_root'])/'formal'
        import json
        from hashlib import sha256
        raw = remote(launch['host'], 'cat', str(formal/'config.json')).stdout
        original = json.loads(raw)
        if (sha256(raw).hexdigest() != interrupted['formal_sha256']
                or original['engineering_prefix'] is not False
                or original['physical_devices'] != config['devices']
                or original['instance_epoch'] != c['epoch']
                or original['instance_negative_manifest'] != pin):
            raise ValueError('interrupted configuration differs from the admitted epoch')
        config['read_only_mounts'] = [*config['read_only_mounts'], str(formal)+':/jev-interrupted']
        interrupted = {k: interrupted[k] for k in ('step', 'formal_sha256', 'cursor_sha256')}
        interrupted['root'] = '/jev-interrupted'
    study = pinned(c['objective_study']) if 'objective_study' in c else None
    template = pinned(study['single_card_template']) if study and 'single_card_template' in study else None
    select = c.get('positive_select')
    if select:
        if not online or not overlay:
            raise ValueError('positive Select requires matched EMA and TRAIN-derived cards')
        pool_pin = select['pool_manifest']
        pool = pinned(pool_pin)
        if (pool['schema'] != 'jev-fixed-card-replacement-pool-v1' or
                pool['sources']['business_cards'] != overlay['bank']['sha256'] or
                pool['cards_sha256'] != compiled['sha256'] or pool['population'] != c['population']):
            raise ValueError('positive pool and training cards or roster differ')
        src = Path(pool_pin['path']).with_name('pool.json')
        shutil.copyfile(src, entry/'positive-pool.json')
        if file_hash(entry/'positive-pool.json') != pool['files']['pool.json']:
            raise ValueError('invalid frozen TRAIN pair pool')
        select = {k:select[k] for k in ('member_weight','consistency_weight')}
        select['pool'] = dict(path='/jev-entry/positive-pool.json', sha256=pool['files']['pool.json'])
    if 'base_means' in c:
        # The model-side EMA restore additionally checks label order, exact roster,
        # policy, card tokens, acoustic identity, initialization config and tensor hash.
        import json
        proof = pinned(c['base_means']['receipt'])['matched_seed']
        if not online or proof['seed']['binding']['settings'] != c['class_logit_ema']['initialization']:
            raise ValueError('EMA seed settings differ')
        shutil.copyfile(c['base_means']['weights'], entry/'base-means.pt')
        if file_hash(entry/'base-means.pt') != proof['sha256']:
            raise ValueError('audited step-zero EMA bytes differ')
        commit_json(entry/'base-means.json', proof)
    from multimodal_jev.card_contrast import Directions
    for role in roles:
        name = role+'.json'
        ops = pinned(dict(path=old/name,sha256=prior['entry_pins'][name]))['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
        if overlay:
            ops['single_card'] = dict(ops['single_card'],train_derived=overlay)
            ops.pop('reuse_single',None)
            if compiled:
                if cards['config'] != ops['single_card']:
                    raise ValueError('the published tokens belong to another card definition')
                ops['compiled_single'] = dict(path='/jev-entry/compiled-single.json',sha256=compiled['sha256'])
        if template is not None:
            if 'boundary_template' not in template or template['version'] != ops['single_card']['version']:
                raise ValueError('expected a local boundary template for the admitted single-card readout')
            ops['single_card'] = template
            ops.pop('reuse_single', None)
        if study is not None:
            if 'negative_ceiling' in ops['triplet_objective']:
                raise ValueError('base layout already defines a negative ceiling')
            ops['triplet_objective'] = dict(ops['triplet_objective'], negative_ceiling=study['negative_ceiling'])
        if select:
            p, k, n = c['negative_manifest_slots']
            ops['triplet_objective'].update(positive_recordings_per_anchor=p, negative_cards_per_anchor=k,
                                           negative_recordings_per_anchor=n, positive_select=select)
        if 'base_means' in c:
            ops['base_means'] = dict(root='/jev-entry', sha256=file_hash(entry/'base-means.json'))
        objective = Directions.from_objective(ops['triplet_objective'])
        if (objective.positives, objective.cards, objective.recordings) != tuple(c['negative_manifest_slots']):
            raise ValueError('sampling manifest slot geometry differs from the admitted training objective')
        if online:
            if pinned(dict(path=entry/'admission.json',sha256=prior['entry_pins']['admission.json']))['population'] != c['population']:
                raise ValueError('Stage1 population differs from admitted TRAIN')
            if not overlay or c['class_logit_ema']['kind'] != 'matched-marker-ema-v1':
                raise ValueError('expected matched-marker EMA on the frozen card inventory')
            ops['class_logit_ema'] = c['class_logit_ema']
        else:
            del ops['class_logit_ema'], ops['class_scoring']
            ops.update(instance_negative_manifest=pin,instance_epoch=c['epoch'])
        ops['source'] = dict(root='/jev-entry/source',sha256=snap['manifest_sha256'])
        if resume:
            ops['instance_resume'] = resume
            ops.pop('finite_pressure',None)
        if interrupted and role != 'prepare':
            ops['fixed_epoch_recovery'] = interrupted
            ops.pop('finite_pressure', None)
        commit_json(entry/name,macros('NATIVE_SEAL_CONTAINER_CONFIG',ops))
    archive = root/'entry.tar'
    with tarfile.open(archive,'x') as f:
        f.add(entry,arcname='entry')
    pins = [*entry.glob('*.json'),entry/'source/FILES.json']
    if 'base_means' in c:
        pins.append(entry/'base-means.pt')
    config.update(archive=str(archive),entry_pins={str(p.relative_to(entry)):file_hash(p) for p in sorted(pins)},
                  entry_archive_sha256=file_hash(archive),chains=prior['chains'],device_group_lease=True,
                  wait_for_lease=True,idle_devices=config['devices'])
    commit_json(root/'operations-local.json',macros('NATIVE_SEAL_OPERATIONS_CONFIG',config))


if __name__ == '__main__':
    package(load_config(*sys.argv[1:])[0])
