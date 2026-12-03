"""Package online or instance-sampled Stage1 from the same admitted layout and acoustic cache."""
from pathlib import Path
import json
import shutil
import sys
import tarfile

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.source_snapshot import freeze
from tools.reports.card_scoring_benchmark import pinned
from tools.reports.prepare_tpo_windows import macros


def bind_fresh_model(c, old, entry, prior):
    from multimodal_jev.card_token_buckets import validate
    from multimodal_jev.context_model_profile import from_hf, validate_against_config
    from multimodal_jev.context_stage_lora import transition
    from multimodal_jev.context_topology_batch_plan import derive
    from multimodal_jev.policy_identity import checkpoint_identity
    from multimodal_jev.slurp_portable_release import load
    from multimodal_jev.stage1_mixed_schedule import schedule

    design = pinned(dict(path=old/'design.json', sha256=prior['entry_pins']['design.json']))
    train = pinned(dict(path=old/'training.json', sha256=prior['entry_pins']['training.json']))
    init = pinned(c['fresh_model']['initialization'])
    target = pinned(c['fresh_model']['design'])
    profile = from_hf(init['model'])
    base_id, files = checkpoint_identity(init['model'], io_workers=c['io_workers'])
    fresh = c['fresh_model']
    branch = target['stage1'].get('decision_branch', 'transformer')
    profile.decision_branch(branch)
    if (base_id != fresh['base_id'] or files['model.safetensors'] != init['weights_sha256']
            or (base_id == train['base_id'] and (
                fresh.get('allow_same_base') is not True
                or (target['stage1']['lora'] == design['stage1']['lora']
                    and branch == design['stage1'].get('decision_branch', 'transformer'))))):
        raise ValueError('fresh checkpoint identity differs from the registered base')
    design.update(model=target['model'], model_profile=target['model_profile'])
    for stage in ('stage1', 'stage2'):
        design[stage]['lora'] = target[stage]['lora']
    design['stage1']['decision_branch'] = branch
    if 'audio_only_prompt' in target['stage1']:
        if branch != 'linear_marker':
            raise ValueError('standalone speech readout requires the linear branch')
        design['stage1']['audio_only_prompt'] = target['stage1']['audio_only_prompt']
    validate_against_config(profile, design)
    transition(design['stage1']['lora'], design['stage2']['lora'],
               reuse_stage1_adapter=design['stage2']['reuse_stage1_adapter'])
    buckets = c['fresh_model']['token_buckets']
    validate(buckets)
    if buckets['max_tokens'] != design['stage1']['optimizer_batching']['token_buckets']['max_tokens']:
        raise ValueError('fresh capacity must preserve the source bucket boundaries')
    design['stage1']['optimizer_batching']['token_buckets'] = buckets
    width = max(buckets['max_anchors'])
    design['stage1']['batch_config'].update(microbatch=width, per_dp_replica_batch=width)
    train['batch_config'].update(microbatch=width, per_dp_replica_batch=width)
    if 'replicated_dp' in c:
        topology = c['replicated_dp']
        devices = topology['devices_by_node']
        if (topology['backend'] != 'gloo' or not devices
                or any(not d or len(d) != len(devices[0]) or len(set(d)) != len(d)
                       or any(type(i) is not int or i < 0 for i in d) for d in devices)
                or devices[0] != c['deployment']['devices']):
            raise ValueError('replicated Stage1 requires matching node device layouts')
        world = sum(map(len, devices))
        design['stage1']['batch_config']['training_devices'] = world
        train['batch_config']['training_devices'] = world
        train['replicated_dp'] = topology
        train['physical_devices'] = devices[0]
    if train['batch_config'] != design['stage1']['batch_config']:
        raise ValueError('source and design batch contracts differ')
    layout = derive(train['batch_config'])
    rows, _, _ = load(train['release'], train['mixed']['real_release_sha256'],
                      'learning', purpose='optimize')
    synthetic = pinned(dict(path=entry/'synthetic.json', sha256=prior['entry_pins']['synthetic.json']))
    population = {r['id']: r for r in rows + synthetic}
    if len(population) != c['population']:
        raise ValueError('fresh schedule must cover the full admitted population')
    _, manifest = schedule(population, train['batch_config'], train['mixed']['seed'])
    commit_json(entry/'mixed-schedule.json', manifest)
    train.update(schedule_sha256=file_hash(entry/'mixed-schedule.json'),
                 global_batch=layout['global_batch'], microbatch=width)
    design['stage1'].update(global_batch=layout['global_batch'], total_updates=layout['total_updates'],
        updates_per_epoch=layout['updates_per_epoch'], reference_endpoint=layout['total_updates'],
        tail_real=layout['tail_real_queries'], tail_padding=layout['tail_padding_slots'],
        evaluation_steps=list(range(0, layout['total_updates']+1, layout['updates_per_epoch'])))
    old_model = Path(train['model'])
    train['pins'] = {p:h for p,h in train['pins'].items() if not Path(p).is_relative_to(old_model)}
    train['pins'].update({str(Path(init['model'])/name): sha for name, sha in files.items()})
    for key in ('source_policy', 'source_policy_id', 'source_contract', 'stage_lora_transition'):
        train.pop(key, None)
    train.update(model=init['model'], base_id=base_id)
    # The pinned mixed schedule supplies source order; actual optimizer batches are planned by the buckets.
    commit_json(entry/'design.json', design)
    commit_json(entry/'training.json', train)
    commit_json(entry/'init.json', dict(init, base_id=base_id))
    return buckets


def package(c):
    from multimodal_jev.experiment_device_plan import deployments, equal_node_width

    pool = deployments(c, 'stage1')
    if pool is not None:
        nodes = [(node, deployment['devices']) for node, deployment in pool]
        equal_node_width(nodes)
        c = dict(c, deployment=dict(c['deployment'], devices=nodes[0][1]),
                 replicated_dp=dict(c['replicated_dp'], devices_by_node=[devices for _, devices in nodes]))
        admission = json.loads(Path(c['execution_design']['path']).read_bytes())['probe']
    previous = Path(c['layout_package'])
    prior = pinned(dict(path=previous/'operations-local.json',sha256=c['layout_package_sha256']))
    prior = prior['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
    root = Path(c['output'])
    config = dict(c['deployment'])
    fresh = 'fresh_model' in c
    keys = ('host', 'image', 'read_only_mounts') if pool is not None else (
        'host', 'image', 'lease', 'devices', 'read_only_mounts')
    if any(config[k] != prior[k] for k in keys):
        raise ValueError('the new Stage1 must retain the admitted layout and environment')
    if (fresh and config['prepared_input'] is not None
            or not fresh and config['prepared_input'] != prior['prepared_input']):
        raise ValueError('only a fresh model may replace the frozen initial policy')
    if config['remote_root'] == prior['remote_root'] or config['operations'] == prior['operations']:
        raise ValueError('the new Stage1 requires fresh output directories')
    online = 'class_logit_ema' in c
    if fresh and (not online or 'base_means' in c or 'policy_id' in c['class_logit_ema']['initialization']):
        raise ValueError('a fresh model requires new matched EMA means from its own initial policy')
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
    if fresh:
        changed.update({'design.json', 'training.json', 'init.json', 'mixed-schedule.json',
                        'base-means.json', 'base-means.pt'})
    for rel, sha in prior['entry_pins'].items():
        if rel not in changed and rel != 'source/FILES.json':
            if Path(rel).parent != Path('.'):
                raise ValueError('unexpected layout entry path')
            shutil.copyfile(old/rel,entry/rel)
            if file_hash(entry/rel) != sha:
                raise ValueError(f'layout dependency changed: {rel}')
    if fresh:
        buckets = bind_fresh_model(c, old, entry, prior)
        fresh_stage1 = json.loads((entry/'design.json').read_bytes())['stage1']
        # The immutable card plan names the design that compiled it. The fresh
        # design controls policy initialization and optimization independently.
        shutil.copyfile(old/'design.json', entry/'card-layout-design.json')
        if file_hash(entry/'card-layout-design.json') != prior['entry_pins']['design.json']:
            raise ValueError('card layout design changed during assembly')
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
        select = {k:v for k,v in select.items() if k != 'pool_manifest'}
        select['pool'] = dict(path='/jev-entry/positive-pool.json', sha256=pool['files']['pool.json'])
    if 'base_means' in c:
        # The model-side EMA restore additionally checks label order, exact roster,
        # policy, card tokens, acoustic identity, initialization config and tensor hash.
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
        if fresh:
            ops['fresh_card_plan_sha256'] = ops.pop('cache_card_plan_sha256')
            ops['prepared_input'] = None
            ops.pop('base_means', None)
            ops['card_layout_design'] = dict(path='/jev-entry/card-layout-design.json',
                                             sha256=prior['entry_pins']['design.json'])
            width = max(buckets['max_anchors'])
            ops.update(token_buckets=buckets, execution_microbatch=width,
                       effective_anchors_per_rank=width, capacity_widths=[width])
            if 'replicated_dp' in c:
                ops['training_npus'] = sum(map(len, c['replicated_dp']['devices_by_node']))
            if 'audio_only_prompt' in fresh_stage1:
                ops['audio_only_prompt'] = fresh_stage1['audio_only_prompt']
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
        if pool is not None:
            ops.update(finite_updates=admission['finite_training_updates'],
                       parity_passes=admission['finite_inference_passes'],
                       parity_probability_atol=admission['parity_probability_atol'])
            if 'finite_inference_batch_rows' in admission:
                ops['parity_batch_rows'] = admission['finite_inference_batch_rows']
            if role != 'finite':
                ops.pop('finite_pressure', None)
        commit_json(entry/name,macros('NATIVE_SEAL_CONTAINER_CONFIG',ops))
    archive = root/'entry.tar'
    with tarfile.open(archive,'x') as f:
        f.add(entry,arcname='entry')
    pins = [*entry.glob('*.json'),entry/'source/FILES.json']
    if 'base_means' in c:
        pins.append(entry/'base-means.pt')
    chains = [[[dict(job, devices=config['devices']) if job['devices'] else job for job in group]
               for group in chain] for chain in prior['chains']]
    config.update(archive=str(archive),entry_pins={str(p.relative_to(entry)):file_hash(p) for p in sorted(pins)},
                  entry_archive_sha256=file_hash(archive),chains=chains,device_group_lease=True,
                  wait_for_lease=True,idle_devices=config['devices'])
    commit_json(root/'operations-local.json',macros('NATIVE_SEAL_OPERATIONS_CONFIG',config))


if __name__ == '__main__':
    package(load_config(*sys.argv[1:])[0])
