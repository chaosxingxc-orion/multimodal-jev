"""Freeze one paired evaluation from audited single-card training endpoints."""
import json
from pathlib import Path
from multimodal_jev.card_training_admission import completed_update
import shutil
import sys
import tarfile

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.source_snapshot import freeze
from tools.reports.prepare_card_evaluation import pinned
from tools.reports.prepare_tpo_evaluation import queue_jobs
from tools.reports.prepare_tpo_windows import macros


def history_result_key(experiment):
    import re
    match = re.fullmatch(r'JEV-([0-9]+)', experiment)
    if not match:
        raise ValueError('expected a registered JEV experiment comparison')
    return 'versus_' + match[1]


def read_pinned(pin):
    return pinned(pin["path"], pin["sha256"])


def evaluation_card_text(pin, dataset, seal):
    """A diagnostic can change target card text without altering the trained prompt contract."""
    overlay = read_pinned(pin)
    ref = read_pinned(overlay['source_reference'])
    if (overlay['schema'] != 'jev-task-card-evaluation-overlay-v1' or overlay['dataset'] != dataset
            or overlay['seal_sha256'] != seal or overlay['source'] != 'project_interpretation_of_task_metadata'):
        raise ValueError('evaluation-only card overlay and sealed task differ')
    rows = overlay['cards']
    ids = [r['id'] for r in ref['candidates']]
    if [r['id'] for r in rows] != ids or len(set(ids)) != len(ids):
        raise ValueError('target cards must cover the source task in native order')
    result = {}
    for row, source in zip(rows, ref['candidates'], strict=True):
        peers = row['peers']
        if (row['meaning'] != source['description'] or not row['evidence'].strip() or not peers
                or len(set(peers)) != len(peers) or set(peers) - (set(ids)-{row['id']})):
            raise ValueError('invalid task-derived membership or directional boundary')
        result[row['id']] = row['meaning'] + ' Distinguish from ' + ', '.join(peers) + '. ' + row['evidence']
    return result


def train_card_port(entry, name, port, pins):
    overlay, evidence, train, test = (read_pinned(pins[k]) for k in ('cards','support','train','test'))
    seal = port['cache']['seal']
    root = Path(seal['root'])
    def member(key):
        rel = f'inference/{name}/{key}.json'
        manifest = read_pinned(dict(path=root/'MANIFEST.json',sha256=seal['sha256']))
        return read_pinned(dict(path=root/rel,sha256=manifest['files'][rel]))
    ids = {r['id'] for r in member('rows')}
    labels = member('panel')['candidate_ids']
    tr,te = set(train),set(test)
    if (train != sorted(tr) or test != sorted(te) or not tr or not te or tr & te or tr|te != ids
            or overlay['schema'] != 'jev-train-derived-cards-v1' or overlay['dataset'] != name
            or overlay['seal_sha256'] != seal['sha256'] or overlay['evidence_sha256'] != pins['support']['sha256']
            or read_pinned(pins['splits'])[name]['rosters'] != overlay['split_sha256']
            or overlay['split_sha256'] != {k:pins[k]['sha256'] for k in ('train','test')}
            or file_hash(pins['definition']) != overlay['definition_sha256']
            or file_hash(pins['clauses']) != overlay['clause_sha256']
            or set(evidence) != set(labels) or set(overlay['rules']) != set(labels)):
        raise ValueError('unbound TRAIN rules or overlapping evaluation split')
    for label in labels:
        proof = evidence[label]
        if not proof['boundaries'] or not proof['clauses'] or not overlay['rules'][label].strip():
            raise ValueError('missing directional boundary')
        for clause in proof['clauses']:
            members = set(clause['support_ids'])
            if not members or not members <= tr or clause['positive'] != len(members):
                raise ValueError('rule witness outside TRAIN')
    filename = 'test-roster-'+name+'.json'
    shutil.copyfile(pins['test']['path'],entry/filename)
    if file_hash(entry/filename) != pins['test']['sha256']:
        raise ValueError('copied roster changed')
    port['cache'] = dict(port['cache'],test_roster=dict(path='/jev-entry/'+filename,sha256=pins['test']['sha256']))
    port['evaluation_cards'] = {k:overlay['rules'][k] for k in labels}


def source_card_projection(pin, training_labels):
    from multimodal_jev.train_derived_cards import project
    original = project(pin['bank'],pin['criteria'],training_labels,read_pinned(pin['menu']))
    if 'contract_rules' not in pin:
        return original
    from multimodal_jev.card_label_overlay import apply_labels
    canonical = project(pin['bank'],pin['criteria'],training_labels,training_labels)
    rules = read_pinned(pin['contract_rules'])
    return {k:apply_labels(text,rules[k],canonical[k],active=original) for k,text in original.items()}


def settings(pin):
    return read_pinned(pin)['macros']['NATIVE_SEAL_CONTAINER_CONFIG']


def bind_shared_evaluation_inputs(ports, publication, shared_root, *, io_workers):
    """Bind read-only encoded inputs without changing a panel's sealed identity."""
    from tools.reports.native_evaluation_cache import preflight

    shared = Path(shared_root).resolve()
    if set(publication) != set(ports):
        raise ValueError('declare a shared evaluation cache for every selected dataset')
    mounts = {}
    for dataset, port in ports.items():
        source = port['cache']
        binding = publication[dataset]
        if set(binding) - {'output', 'cache_identity', 'seal_replica'}:
            raise ValueError('invalid shared evaluation input binding')

        def location(value):
            path = Path(value)
            if not path.is_absolute() or not path.resolve().is_relative_to(shared):
                raise ValueError('evaluation inputs must be published under the read-only shared root')
            return str(path)

        output = location(binding['output'])
        existing = source['cache_identity']
        if binding['cache_identity'] != existing:
            raise ValueError('shared cache does not match the registered evaluation tensors')
        cache = dict(source, output=output, cache_identity=existing)
        if 'seal_replica' in binding:
            canonical = source['seal']['root']
            replica = location(binding['seal_replica'])
            if canonical in mounts and mounts[canonical] != replica:
                raise ValueError('one canonical evaluation seal has conflicting replicas')
            mounts[canonical] = replica
        # Full inventory verification runs once on the controller, without reserving cards.
        checked = dict(cache, seal=dict(cache['seal'], root=mounts.get(cache['seal']['root'], cache['seal']['root'])))
        preflight(checked, io_workers=io_workers)
        port['cache'] = cache
        port['cache_verification'] = str(Path(output)/'VERIFIED.json')
    return mounts


def bind_evaluation_inputs(ports, publication, shared_root, pool, *, io_workers):
    if 'local_root' not in publication:
        return bind_shared_evaluation_inputs(ports, publication, shared_root, io_workers=io_workers)
    # One verified controller copy; every runtime gets an explicit read-only replica.
    if not pool or set(publication) != {'local_root', 'datasets'}:
        raise ValueError('local evaluation inputs require a registered replica pool')
    root = Path(publication['local_root'])
    if not root.is_absolute() or root.resolve().is_relative_to(Path(shared_root).resolve()):
        raise ValueError('local evaluation root must be absolute and outside shared storage')
    required = {v['output'] for v in publication['datasets'].values()}
    required.update(ports[name]['cache']['seal']['root'] for name, v in publication['datasets'].items()
                    if 'seal_replica' in v and name in ports)
    for node, deploy in pool:
        paths = deploy.get('evaluation_input_paths', {})
        if not required <= paths.keys() or any(not Path(paths[k]).is_absolute() for k in required):
            raise ValueError('missing local evaluation cache or seal binding on ' + node)
    return bind_shared_evaluation_inputs(ports, publication['datasets'], str(root), io_workers=io_workers)


def extend_official(entry, inputs, clean):
    """Evaluate only the extra official rows; share the clean predictions."""
    name = inputs['dataset']
    prior_root = Path(clean['seal']['root'])
    prior = read_pinned(dict(path=prior_root/'MANIFEST.json', sha256=clean['seal']['sha256']))
    paths = {key: prior_root/f'{folder}/{clean["dataset"]}/{key}.json'
             for key, folder in [('panel', 'inference'), ('rows', 'inference'), ('targets', 'scoring')]}
    panel, clean_rows, clean_gold = (read_pinned(dict(path=p, sha256=prior['files'][str(p.relative_to(prior_root))]))
                                    for p in paths.values())
    official = {}
    for key in ('requests', 'targets'):
        path = Path(inputs[key]['path'])
        if file_hash(path) != inputs[key]['sha256']:
            raise ValueError('official SLURP input identity changed')
        with path.open() as stream:
            data = [json.loads(line) for line in stream]
        official[key] = {r['id']: r for r in data}
        if not len(data) == len(official[key]) == inputs['population']:
            raise ValueError('incomplete official SLURP population')
    if official['requests'].keys() != official['targets'].keys():
        raise ValueError('official requests and targets differ')
    clean_ids = {r['id'] for r in clean_rows}
    if len(clean_ids) != len(clean_rows) or not clean_ids < official['requests'].keys():
        raise ValueError('official TEST must contain the full clean subset')

    def audio_row(row):
        return dict(id=row['id'], audio=row['input']['audio'], audio_sha256=row['audio_sha256'])

    def gold(row):
        t = official['targets'][row['id']]['target']
        return t['scenario']+'_'+t['action']

    official_gold_mismatches = 0
    for row, target in zip(clean_rows, clean_gold, strict=True):
        native = official['requests'][row['id']]
        if audio_row(native) != row or target['id'] != row['id']:
            raise ValueError('official and clean input identity differs')
        official_gold_mismatches += gold(native) != target['gold']
    if official_gold_mismatches:
        raise ValueError('clean SLURP scores cannot be reused for the official metric')
    extra = [r for uid, r in official['requests'].items() if uid not in clean_ids]
    score = [dict(id=r['id'], audio_sha256=r['audio_sha256'], gold=gold(r), group=r['source_group'])
             for r in extra]
    if any(r['gold'] not in panel['candidate_ids'] for r in score):
        raise ValueError('official gold outside the frozen decision menu')
    seal = entry/'official-supplement'
    members = {f'inference/{name}/panel.json': panel, f'inference/{name}/rows.json': list(map(audio_row, extra)),
               f'scoring/{name}/targets.json': score}
    for path, payload in members.items():
        location = seal/path
        location.parent.mkdir(parents=True, exist_ok=True)
        commit_json(location, payload)
    manifest = dict(schema=prior['schema'], prompt_layout=prior['prompt_layout'], target_tuning_allowed=False,
                    datasets={name:dict(recordings=len(extra), candidates=len(panel['candidate_ids']),
                                        split='official_test_outside_clean_subset')},
                    files={path:file_hash(seal/path) for path in members})
    commit_json(seal/'MANIFEST.json', manifest)
    cache = dict(clean, dataset=name, output='/jev-work/official-extra-cache',
                 seal=dict(root='/jev-entry/official-supplement', sha256=file_hash(seal/'MANIFEST.json')))
    return cache, dict(clean=clean['dataset'], extra=name, dataset=inputs['report_dataset'],
                       population=inputs['population'])



def bind_completed_endpoints(c):
    inputs = c['completed_endpoints']
    proof_path = Path(inputs['stage1_receipt'])
    proof_pin = dict(path=str(proof_path), sha256=file_hash(proof_path))
    proof = read_pinned(proof_pin)
    training_dir = Path(inputs['stage2_package'])
    staged = training_dir/'entry'
    target = staged/'targets/MANIFEST.json'
    training = staged/'tpo.json'
    train_pin = dict(path=str(training), sha256=file_hash(training))
    bound = settings(train_pin)
    if file_hash(target) != bound['training']['target_sha']:
        raise ValueError('audited TPO target schedule changed')
    manifest = read_pinned(dict(path=str(target), sha256=bound['training']['target_sha']))
    if (manifest['source_policy'] != proof['policy_id']
            or manifest['card_input']['checkpoint_sha256'] != proof['checkpoint_sha256']):
        raise ValueError('evaluation endpoints do not belong to the same training run')
    card = proof_path.with_name('cards.json')
    cards = dict(path=str(card), sha256=manifest['card_input']['cards_sha256'])
    stage2_updates = manifest['updates']
    if 'optimizer_sha' in bound['training']:
        from tools.reports.card_tpo_bucket_package import load
        t = bound['training']
        plan = load(staged, t['optimizer_sha'], t['target_sha'], t['world_size'], manifest['schedule']['epochs'])
        stage2_updates = len(plan['updates'])
    deployment = training_dir/'operations-local.json'
    result = dict(c, stage1_snapshot=proof['policy'], stage1_audit=proof_pin,
                  stage1_manifest=dict(path=str(proof_path.with_name('endpoint-manifest.json')), sha256=proof['manifest_sha256']),
                  cards=cards, stage2_updates=stage2_updates, training_config=train_pin,
                  training_deployment=dict(path=str(deployment), sha256=file_hash(deployment)))
    result['completed_endpoints'] = dict(inputs, stage1_training=dict(
        path=str(proof_path.with_name('training.json')), sha256=proof['config_sha256']))
    if 'stage1_updates' not in result:
        result['stage1_updates'] = completed_update(read_pinned(result['completed_endpoints']['stage1_training']), proof)
    return result

def single_card_modes(config):
    modes = {}
    projections = config.get('combined_tile_projections')
    for dataset, entry in config.get('single_card_modes', {}).items():
        mode = entry
        if isinstance(entry, dict):
            if set(entry) != {'mode', 'combined_tile_projections'} or entry['mode'] != 'reuse_audio_tiles':
                raise ValueError('invalid combined-tile mode configuration')
            mode = entry['mode']
            selected = entry['combined_tile_projections']
            if projections is not None and projections != selected:
                raise ValueError('combined-tile modes must share the frozen projection allowlist')
            projections = selected
        if mode not in ('bounded_batch', 'matched_shape', 'reuse_audio_length', 'reuse_audio_batch',
                        'reuse_audio_attention', 'reuse_audio_tiles', 'hf_singleton'):
            raise ValueError('unsupported single-card benchmark mode')
        modes[dataset] = mode
    if 'reuse_audio_tiles' in modes.values():
        if (not isinstance(projections, list) or not projections
                or not all(isinstance(name, str) and name for name in projections)
                or len(set(projections)) != len(projections)):
            raise ValueError('combined tiles require a nonempty list of distinct projection names')
    return modes, projections


def stage1_reuse(proof, deployment, common, ports, roster, mounts, *, fit_harness=True):
    mandatory = {'deployment', 'terminal', 'score', 'remote_plan'}
    if set(proof) != mandatory | ({'train_thresholds'} if fit_harness else set()):
        raise ValueError('completed Stage1 reuse requires pinned package, score and plan')
    previous = read_pinned(proof['deployment'])['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
    terminal = read_pinned(proof['terminal'])
    score = read_pinned(proof['score'])
    previous_entry = Path(proof['deployment']['path']).parent/'entry'
    prior_worker = settings(dict(path=previous_entry/'block-worker-0.json',
                                 sha256=previous['entry_pins']['block-worker-0.json']))
    for key in ('batch', 'single_card', 'reference_inference', 'parent_sha'):
        if prior_worker.get(key) != common.get(key):
            raise ValueError('previous Stage1 scoring contract differs: '+key)
    if (terminal != dict(exit_code=0, status='declared_stages_finished')
            or score['schema'] != 'jev-audited-probability-panels-v1'
            or prior_worker['endpoints'] != ports
            or any(previous[k] != deployment[k] for k in ('host', 'image'))
            or proof['remote_plan']['path'] != previous['remote_root']+'/sample-blocks/plan.json'
            or set(ports) != set(score['seals'])
            or any(score['datasets'][name]['arms']['stage1']['policy_id'] != roster['policy_ids']['stage1']
                   for name in ports)):
        raise ValueError('Stage1 test and TRAIN receipts differ from the current policy or scope')
    thresholds = None
    if fit_harness:
        thresholds = read_pinned(proof['train_thresholds'])
        prior_roster = settings(dict(path=previous_entry/'calibration-fit.json',
                                     sha256=previous['entry_pins']['calibration-fit.json']))['calibration']
        if (any(prior_roster[key] != roster[key] for key in ('roster','recordings','absent_classes'))
                or score['thresholds_sha256'] != proof['train_thresholds']['sha256']
                or thresholds['schema'] != 'jev-source-train-harness-thresholds-v1'
                or thresholds['roster_sha256'] != roster['roster']['sha256']
                or thresholds['arms']['stage1']['queries'] != roster['recordings']
                or thresholds['arms']['stage1']['policy_id'] != roster['policy_ids']['stage1']
                or not 0 <= thresholds['arms']['stage1']['threshold'] <= 1):
            raise ValueError('Stage1 source TRAIN threshold identity differs')
    mounts.add(str(Path(proof['remote_plan']['path']).parent))
    return dict(arm='stage1', plan=proof['remote_plan']), thresholds


def single_endpoint(c):
    if any(k in c for k in ('completed_endpoints','stage2_updates','reuse_stage1_evaluation','reuse')):
        raise ValueError('standalone Stage1 evaluation cannot bind a second endpoint')
    path = Path(c['stage1_only']['receipt'])
    proof = json.loads(path.read_bytes())
    training = pinned(path.with_name('training.json'),proof['config_sha256'])
    manifest = pinned(path.with_name('endpoint-manifest.json'),proof['manifest_sha256'])
    inputs = pinned(path.with_name('inputs.json'),proof['inputs_sha256'])
    if (proof['passed'] is not True or proof['container_exited'] is not True or proof['exit_code'] != 0
            or proof['host'] != c['deployment']['host'] or proof['policy_id'] != manifest['policy_id']
            or training['instruction_objective']['kind'] != c['stage1_only']['objective']
            or completed_update(training,proof) != proof['updates']
            or training['single_card']['sha256'] != inputs['cards']['sha256']):
        raise ValueError('Stage1-only evaluation requires the expected independently audited endpoint')
    parent = read_pinned(c['old_parent'])
    parent.update(model=training['model'], base_id=training['base_id'], source_policy=proof['policy'],
                  source_policy_id=proof['policy_id'], source_contract=manifest['contract'])
    return (dict(c, stage1_snapshot=proof['policy'], cards=inputs['cards']), parent,
            dict(stage1=proof['policy_id']), {}, {proof['policy']})


def paired_endpoints(c):
    if 'pooled_stage2_endpoint' in c:
        return pooled_endpoints(c)
    c = bind_completed_endpoints(c) if 'completed_endpoints' in c else c
    parent = read_pinned(c['old_parent'])
    policy_proof = read_pinned(c['stage1_audit'])
    endpoint = read_pinned(c['stage1_manifest'])
    terminal = read_pinned(c['training_config'])
    trained_deploy = read_pinned(c['training_deployment'])['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
    train = terminal['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    binding = {k:train['training'][k] for k in ('target_sha','parent_sha','world_size')}
    binding['source'] = train['source']['sha256']
    if 'optimizer_sha' in train['training']:
        binding['optimizer_sha'] = train['training']['optimizer_sha']
    receipt = json.loads((Path(trained_deploy['operations'])/'tpo-collected.json').read_bytes())
    train_status = json.loads((Path(trained_deploy['operations'])/'terminal.json').read_bytes())
    if (train_status != dict(exit_code=0, status='declared_stages_finished')
            or receipt['binding'] != binding or receipt['passed'] is not True
            or receipt['updates'] != c['stage2_updates'] or receipt['window'] != 'formal'
            or receipt['arm'] != 'tpo' or receipt['endpoint'] == endpoint['policy_id']
            or not policy_proof['passed'] or policy_proof['container_exited'] is not True
            or policy_proof['updates'] != c['stage1_updates']
            or policy_proof['manifest_sha256'] != c['stage1_manifest']['sha256']
            or policy_proof['policy_id'] != endpoint['policy_id']
            or trained_deploy['host'] != c['deployment']['host']
            or trained_deploy['lease'] != c['deployment']['lease']):
        raise ValueError('paired evaluation requires the audited training endpoints and exact host')
    policies = dict(stage1=endpoint['policy_id'], tpo=receipt['endpoint'])
    parent.update(source_policy=c['stage1_snapshot'], source_policy_id=endpoint['policy_id'],
                  source_contract=endpoint['contract'])
    if 'completed_endpoints' in c:
        stage1 = read_pinned(c['completed_endpoints']['stage1_training'])
        parent.update(model=stage1['model'], base_id=stage1['base_id'])
    return (c, parent, policies, dict(trained=trained_deploy['remote_root'], updates=c['stage2_updates'],
                                      binding=binding), {c['stage1_snapshot'], str(Path(trained_deploy['remote_root'])/'tpo')})


def pooled_endpoints(c):
    """Bind the menu trainer's independently audited endpoint to the paired scorer."""
    completed = c['pooled_stage2_endpoint']
    first = Path(completed['stage1_receipt'])
    s1 = json.loads(first.read_bytes())
    train = pinned(first.with_name('training.json'), s1['config_sha256'])
    cards = pinned(first.with_name('inputs.json'), s1['inputs_sha256'])['cards']
    manifest = pinned(first.with_name('endpoint-manifest.json'), s1['manifest_sha256'])
    locations = read_pinned(completed['stage2_result'])
    receipt = Path(locations['receipt'])
    s2 = json.loads(receipt.read_bytes())
    if 'arm' in locations:
        if locations['arm'] != completed['stage2_arm']:
            raise ValueError('stage2 arm differs from collected policy')
        fit_policy = json.loads(Path(locations['policy_manifest']).read_bytes())['policy_id']
        trace = s2['trace']
    else:
        fit = json.loads(Path(locations['fit']).read_bytes())
        fit_policy, trace = fit['policy_id'], fit['trace']
    if (s1['passed'] is not True or s1['container_exited'] is not True or s1['exit_code'] != 0
            or completed_update(train, s1) != s1['updates'] or s1['policy_id'] != manifest['policy_id']
            or train['single_card']['sha256'] != cards['sha256']
            or locations['passed'] is not True or s2['passed'] is not True or s2['window'] != 'formal'
            or s2['source_policy_id'] != s1['policy_id']
            or s2['endpoint'] != locations['endpoint'] or s2['endpoint'] != fit_policy
            or s2['updates'] != len(trace) or s2['endpoint'] == s1['policy_id']
            or file_hash(locations['policy_manifest']) != s2['manifest_sha256']):
        raise ValueError('paired evaluation requires audited and related Stage1 and Stage2 endpoints')
    root = str(Path(locations['remote_root'])/completed['stage2_arm'])
    parent = read_pinned(c['old_parent'])
    parent.update(model=train['model'], base_id=train['base_id'], source_policy=s1['policy'],
                  source_policy_id=s1['policy_id'], source_contract=manifest['contract'])
    args = dict(audited_endpoints=dict(tpo=dict(root=root, receipt_sha256=file_hash(receipt),
                                    policy_id=s2['endpoint'], updates=s2['updates'])))
    return (dict(c, stage1_snapshot=s1['policy'], cards=cards), parent,
            dict(stage1=s1['policy_id'], tpo=s2['endpoint']), args, {s1['policy'], root})


def run(c):
    from multimodal_jev.experiment_device_plan import deployments

    pool = deployments(c, 'evaluation')
    if pool is not None:
        blocks = dict(c['sample_blocks'], devices=pool[0][1]['devices'])
        if ('resume_from' in blocks or set(c) & {'reuse_stage1_evaluation', 'performance_comparison',
                                                'single_card_probe', 'exact_probability_archive'}):
            raise ValueError('pooled evaluation requires new inference on a frozen block plan')
        c = dict(c, sample_blocks=blocks, deployment=pool[0][1])
    deployment = dict(c['deployment'])
    evaluation = deployment.pop('evaluation_options', {})
    if (not isinstance(evaluation, dict)
            or evaluation.keys() - {'fit_harness_thresholds', 'reuse_stage1_evaluation',
                                    'exact_probability_archive'}
            or evaluation.keys() & c.keys()):
        raise ValueError('invalid or duplicate evaluation options in the deployment binding')
    c = dict(c, deployment=deployment, **evaluation)
    if pool is not None and set(evaluation) & {'reuse_stage1_evaluation', 'exact_probability_archive'}:
        raise ValueError('pooled evaluation requires new inference on a frozen block plan')
    base = settings(c['eval_plan'])
    score_base = settings(c['eval_score'])
    cal_previous = settings(c['eval_calibration'])
    if 'stage1_only' in c:
        c,parent,policies,training_args,inputs = single_endpoint(c)
    else:
        c,parent,policies,training_args,inputs = paired_endpoints(c)
    if c.get('final_stage2_only'):
        policies = {'tpo':policies['tpo']}
    arms = list(policies)
    root = Path(c['output'])
    entry = root/'entry'
    entry.mkdir(parents=True)
    cards = read_pinned(c['cards'])
    if 'single_card_template' in c and cards['config'] != read_pinned(c['single_card_template']):
        raise ValueError('trained cards differ from the registered evaluation template')
    if len(cards['labels']) != c['training_labels']:
        raise ValueError('wrong trained card catalog')
    for name, pin in [('cards.json', c['cards']), ('calibration-roster.json', c['calibration_roster'])]:
        if file_hash(pin['path']) != pin['sha256']:
            raise ValueError('changed calibration or card input')
        shutil.copyfile(pin['path'], entry/name)
    view = read_pinned(c['old_cards_view'])
    single = dict(cards=dict(path='/jev-entry/cards.json', sha256=c['cards']['sha256']),
                  encoding=view['encoding'], witness=view['witness'], pair_batch=c['pair_batch'],
                  token_cache_entries=c['token_cache_entries'])
    if 'max_batch_audio_chunks' in c:
        single.update(max_batch_audio_chunks=c['max_batch_audio_chunks'], parity_pairs=c['parity_pairs'])
    if 'boundary_template' in cards['config']:
        single['template_schema'] = cards['config']['boundary_template']['schema']
    modes, projections = single_card_modes(c)
    if 'reuse_audio_tiles' in modes.values():
        single['combined_tile_projections'] = projections
    from multimodal_jev.card_experiment_config import reference_settings
    parent['reference_inference'] = reference_settings(c)
    commit_json(entry/'parent.json', parent)
    repo = Path(__file__).resolve().parents[2]
    runtime_repo = repo
    if 'resume_runtime' in c:
        from multimodal_jev.source_snapshot import verify
        pin = c['resume_runtime']
        if not pool or not all(d.get('evaluation_resume_from') for _, d in pool):
            raise ValueError('a pinned earlier runtime requires exact resumed evaluation queues')
        runtime_repo = Path(pin['root'])
        verify(runtime_repo, manifest_sha256=pin['sha256'], io_workers=c['io_workers'])
    frozen = freeze(runtime_repo, entry/'source', patterns=c['source_patterns'], io_workers=c['io_workers'])
    if 'resume_runtime' in c and frozen['manifest_sha256'] != c['resume_runtime']['sha256']:
        raise ValueError('repackaged evaluation runtime differs from the original')
    source = dict(root='/jev-entry/source', sha256=frozen['manifest_sha256'])
    common = dict(source=source, parent='/jev-entry/parent.json', parent_sha=file_hash(entry/'parent.json'),
                  reference_inference=parent['reference_inference'], arms=arms, batch=c['batch'], io_workers=c['io_workers'], single_card=single,
                  **training_args)
    single_validation = c.get('eval_single_validation', False)
    if type(single_validation) is not bool:
        raise ValueError('eval_single_validation must be a Boolean')
    if single_validation:
        common['eval_single_validation'] = True
    exact_archive = c.get('exact_probability_archive')
    if exact_archive is not None:
        if (not isinstance(exact_archive, dict) or set(exact_archive) - {'blocks'} != {'path', 'sha256'}
                or not isinstance(exact_archive['path'], str)
                or not Path(exact_archive['path']).is_absolute()
                or Path(exact_archive['path']).name != 'plan.json'
                or not isinstance(exact_archive['sha256'], str)
                or ('blocks' in exact_archive and (not isinstance(exact_archive['blocks'], list)
                    or not exact_archive['blocks'] or not all(isinstance(k, str) for k in exact_archive['blocks'])))
                or any(key in c for key in ('performance_comparison', 'single_card_probe', 'reuse'))
                or 'resume_from' in c['sample_blocks']):
            raise ValueError('exact probability comparison requires a pinned archive and no resume')
    benchmark = c.get('performance_comparison')
    if benchmark is not None:
        if (set(benchmark) != {'role', 'archive_plan'} or benchmark['role'] not in {'standard', 'candidate'}
                or not c.get('single_card_reference') or 'single_card_probe' in c
                or benchmark['role'] == 'standard' and set(modes.values()) != {'bounded_batch'}
                or set(benchmark['archive_plan']) != {'path', 'sha256'}
                or Path(benchmark['archive_plan']['path']).name != 'plan.json'
                or not Path(benchmark['archive_plan']['path']).is_absolute()):
            raise ValueError('invalid full performance comparison')
        common['performance_comparison'] = benchmark
    ports = base['endpoints']
    partitions = dict(base['queue']['partitions'])
    subset = c.get('dataset_subset')
    if subset is not None:
        if (not isinstance(subset, list)
                or not subset or any(not isinstance(d, str) for d in subset)
                or len(set(subset)) != len(subset) or not set(subset) <= ports.keys()
                or not set(subset) <= partitions.keys()):
            raise ValueError('explicit dataset subset must be in the sealed comparison')
        ports = {name: ports[name] for name in subset}
        partitions = {name: partitions[name] for name in subset}
    shared_seals = {}
    if 'shared_evaluation_inputs' in c:
        shared_seals = bind_evaluation_inputs(ports, c['shared_evaluation_inputs'],
                                              deployment['shared_root'], pool, io_workers=c['io_workers'])
    test_rosters = c.get('test_rosters', {})
    if set(test_rosters) - ports.keys() or set(test_rosters) & c.get('train_derived_overlays', {}).keys():
        raise ValueError('TEST roster needs one unambiguous sealed panel')
    for name, pin in test_rosters.items():
        from multimodal_jev.evaluation_holdout import selected
        cache = ports[name]['cache']
        seal = read_pinned(dict(path=Path(cache['seal']['root'])/'MANIFEST.json', sha256=cache['seal']['sha256']))
        rel = f'inference/{name}/rows.json'
        rows = read_pinned(dict(path=Path(cache['seal']['root'])/rel, sha256=seal['files'][rel]))
        selected(rows, pin, key=lambda r:r['id'])
        filename = 'test-roster-'+name+'.json'
        shutil.copyfile(pin['path'], entry/filename)
        if file_hash(entry/filename) != pin['sha256']:
            raise ValueError('copied TEST roster differs')
        ports[name]['cache'] = dict(cache, test_roster=dict(path='/jev-entry/'+filename, sha256=pin['sha256']))
    ontologies = c.get('target_ontologies', {})
    overlays = c.get('evaluation_card_overlays', {})
    derived = c.get('train_derived_overlays', {})
    if set(derived) - ports.keys() or set(derived) & (set(overlays)|set(ontologies)|set(c['source_card_datasets'])):
        raise ValueError('TRAIN rules require their own exclusive target panel')
    if set(overlays) & (set(ontologies) | set(c['source_card_datasets'])) or set(overlays) - ports.keys():
        raise ValueError('card overlays apply only to declared native target panels')
    if ontologies.keys() - ports.keys():
        raise ValueError('target ontology without registered dataset')
    projections = c.get('source_card_projections',{})
    if set(projections)-set(c['source_card_datasets']) or set(projections)-ports.keys():
        raise ValueError('source projection requires a declared source dataset')
    target_rules = read_pinned(c['frozen_transfer_rules'])['rules'] if 'frozen_transfer_rules' in c else {}
    if set(target_rules) - (ports.keys() - set(c['source_card_datasets'])):
        raise ValueError('unexpected frozen transfer task')
    for name, port in ports.items():
        if name in projections:
            port['source_card_text'] = source_card_projection(projections[name],cards['labels'])
        port.pop('evaluation_cards', None)
        if name in derived:
            train_card_port(entry,name,port,derived[name])
        if name in overlays:
            port['evaluation_cards'] = evaluation_card_text(overlays[name], name, port['cache']['seal']['sha256'])
        if name in target_rules:
            port['evaluation_cards'] = target_rules[name]
        port.pop('ontology_rules', None)
        if name in ontologies:
            ontology = read_pinned(ontologies[name])
            if ('template_schema' not in single or name in c['source_card_datasets']
                    or ontology['dataset'] != name or ontology['seal_sha256'] != port['cache']['seal']['sha256']
                    or ontology['source'] != 'approved_business_ontology' or not ontology['source_reference']
                    or not ontology['semantic_rules']):
                raise ValueError('target boundaries require independently documented rules for the sealed task')
            reference = ontology['source_reference']
            if set(reference) != {'path', 'sha256'} or file_hash(reference['path']) != reference['sha256']:
                raise ValueError('target business ontology source witness changed')
            port['ontology_rules'] = ontology['semantic_rules']
        port.pop('card_view', None)
        port['use_source_cards'] = name in c['source_card_datasets']
    panels = {k:dict(score_base['probability_panels'][k], comparisons=['stage1'] if {'tpo','stage1'} <= set(arms) else []) for k in ports}
    if 'select_thresholds' in c:
        for panel in panels.values():
            panel['select_thresholds'] = c['select_thresholds']


    if 'routing_comparison' in c:
        for panel in panels.values():
            panel['routing_comparison'] = c['routing_comparison']

    def write(name, opts):
        commit_json(entry/(name+'.json'), macros('NATIVE_SEAL_CONTAINER_CONFIG', opts))

    def cpu(name, path=None):
        return dict(name=name, devices=[], **c['cache_container'], **(dict(collect=path) if path else {}))

    pre = []
    official = None
    if c.get('official_test'):
        official_spec = c['official_test']
        clean = ports[official_spec['clean_dataset']]
        if subset and official_spec['clean_dataset'] not in subset:
            raise ValueError('official supplement requires its clean endpoint')
        cache, official = extend_official(entry, official_spec, clean['cache'])
        cache.pop('cache_identity', None)
        cache.pop('publication_key', None)
        cache['processor'] = dict(cache['processor'], policy=c['stage1_snapshot'])
        cache.update(io_workers=c['io_workers'], prefetch=c['sample_blocks']['prefetch'],
                     progress_interval=c['progress_interval'])
        name = official_spec['dataset']
        partitions[name] = 1
        panels[name] = dict(panels[official_spec['clean_dataset']], primary='top1_accuracy', cluster='id',
                            comparisons=[])
        prior = c.get('official_cache_reuse', c.get('reuse'))
        if prior:
            proof = read_pinned(prior['official_receipt'])
            if (proof['status'] != 'full_stable_prefix_cache_verified' or proof['model_calls'] != 0
                    or proof['npu_executed'] is not False
                    or proof['recordings'] != read_pinned(dict(path=entry/'official-supplement/MANIFEST.json',
                                                               sha256=cache['seal']['sha256']))['datasets'][name]['recordings']):
                raise ValueError('full official supplement verification required')
            cache.update(output=str(Path(prior['remote_root'])/'official-extra-cache'),
                         cache_identity=dict(manifest_sha256=proof['manifest_sha256'],
                                             verification_sha256=prior['official_receipt']['sha256']))
            preflight_result = 'official-cache-preflight.json'
            write('official-preflight', dict(common, phase='preflight_eval_cache', cache=cache,
                                             result_path='/jev-work/'+preflight_result))
            pre.append([cpu('official-preflight', preflight_result)])
        else:
            for phase in ('encode','verify'):
                role = 'official-'+phase
                write(role, dict(common, phase=phase, cache=cache))
                pre.append([cpu(role, 'official-extra-cache/VERIFIED.json' if phase == 'verify' else None)])

        ports[name] = dict(cache=cache, cache_verification=cache['output']+'/VERIFIED.json',
                           audio_token_id=parent['audio_token_id'], use_source_cards=True,
                           **({'source_card_text':clean['source_card_text']} if 'source_card_text' in clean else {}))

    if modes.keys() - ports.keys():
        raise ValueError('unknown dataset in single-card modes')
    for name, mode in modes.items():
        ports[name]['single_card_mode'] = mode

    deploy = dict(c['deployment'])
    # Each concurrent worker checks its own cards before mounting them.
    deploy.pop('idle_devices', None)
    datasets = {name:dict(logical_partitions=n) for name,n in partitions.items()}
    inferred = {name:arms for name in datasets}
    if exact_archive is not None:
        inputs.add(str(Path(exact_archive['path']).parent))
    if benchmark is not None:
        inputs.add(str(Path(benchmark['archive_plan']['path']).parent))
    probe = c.get('single_card_probe')
    if probe:
        if (set(probe) - {'compare_reuse', 'trace_padding', 'trace_blocks', 'latency_rounds', 'latency_reference'} != {'plan', 'first_blocks', 'batches_per_block', 'edge_and_middle'}
                or any(type(probe[k]) is not int or probe[k] < 1
                       for k in ('first_blocks', 'batches_per_block'))
                or type(probe['edge_and_middle']) is not bool
                or set(probe['plan']) != {'path', 'sha256'}
                or not Path(probe['plan']['path']).is_absolute()):
            raise ValueError('finite probe requires a pinned failed plan and a declared sample budget')
        inputs.add(str(Path(probe['plan']['path']).parent))
    admission = c.get('single_card_reference')
    if admission:
        if probe or len(modes) != len(ports):
            raise ValueError('full single-card evaluation requires modes for every referenced dataset')
        reference = read_pinned(admission)
        if (reference['schema'] != 'jev-single-card-hf-panel-v1'
                or reference['policies'] != policies or set(reference['inputs']) != set(ports)):
            raise ValueError('independent HF evidence differs from evaluation scope')
        commit_json(entry/'hf-reference.json', reference)
        if file_hash(entry/'hf-reference.json') != admission['sha256']:
            raise ValueError('cannot reproduce the independent HF evidence')
        c = dict(c, single_card_reference=dict(path='/jev-entry/hf-reference.json', sha256=admission['sha256']))
    cal = dict(cal_previous['calibration'], policy_ids=policies, prefetch=c['sample_blocks']['prefetch'])
    if cal['roster']['sha256'] != c['calibration_roster']['sha256']:
        raise ValueError('calibration population differs')
    fit_harness = c.get('fit_harness_thresholds', True)
    if type(fit_harness) is not bool or not fit_harness and 'reuse' in c:
        raise ValueError('invalid harness threshold fit mode')
    dual = c.get('harness_calibration')
    if dual is not None:
        from multimodal_jev.harness_decision import RULE
        from multimodal_jev.evaluation_blocks import content_key
        if (not fit_harness or 'reuse' in c or 'reuse_stage1_evaluation' in c
                or dual['decision_rule'] != RULE or not 0 < dual['tie_anchor'] < 1):
            raise ValueError('strict harness needs fresh source TRAIN calibration')
        if 'wrong_execution_cost' in dual:
            cal['wrong_execution_cost'] = dual['wrong_execution_cost']
        source_text = ports[dual['source_menu']]['source_card_text']
        cal.update(decision_rule=RULE, tie_anchor=dual['tie_anchor'], source_card_digest=content_key(source_text))
        for panel in panels.values():
            panel['decision_rule'] = RULE
    reused, reused_thresholds = None, None
    if 'reuse_stage1_evaluation' in c:
        if probe or benchmark or admission or 'reuse' in c:
            raise ValueError('completed Stage1 reuse applies to a new formal comparison')
        reused, reused_thresholds = stage1_reuse(c['reuse_stage1_evaluation'], deploy, common, ports, cal, inputs,
                                               fit_harness=fit_harness)
    finite = c.get('finite_policy_parity')
    devices = []
    if finite:
        if admission or probe or len(modes) != len(ports) or type(finite['batches_per_block']) is not int or finite['batches_per_block'] < 1:
            raise ValueError('explicit finite parity specification for every evaluation dataset required')
        from multimodal_jev.card_device_config import physical_devices
        finite = dict(finite)
        devices = physical_devices(finite.pop('devices', c['sample_blocks']['devices']))
        if not set(devices) <= set(c['sample_blocks']['devices']):
            raise ValueError('finite parity devices must be part of the formal evaluation pool')
    prep, workers, queue = queue_jobs(c, entry, common, datasets, ports, inferred, inputs, deploy['image'],
                                      reuse_policy=reused, finite_parity_shards=len(devices) if finite else None)
    checks = []
    if finite:
        by_device = {job['devices'][0]: job for job in workers}
        for shard, device in enumerate(devices):
            job = by_device[device]
            name = 'hf-check-' + job['name'].rsplit('-', 1)[-1]
            opts = settings(dict(path=entry/(job['name']+'.json'),
                                 sha256=file_hash(entry/(job['name']+'.json'))))
            if reused:
                opts['inferred_arms'] = {name: ['tpo'] for name in inferred}
            write(name, dict(opts, output='/jev-work/'+name, result_path='/jev-work/'+name+'.json',
                             replicas_per_device=1,
                             finite_policy_parity=dict(finite, shard=shard, shards=len(devices))))
            checks.append(dict(job, name=name, collect=name+'.json', visible_ordinal='0'))
    if admission:
        for i, job in enumerate(workers):
            name = f'hf-check-{i}'
            opts = settings(dict(path=entry/(job['name']+'.json'),
                                 sha256=file_hash(entry/(job['name']+'.json'))))
            write(name, dict(opts, output='/jev-work/'+name, result_path='/jev-work/'+name+'.json',
                             replicas_per_device=1,
                             single_card_reference=c['single_card_reference'],
                             single_card_shard=i, single_card_shards=len(workers)))
            checks.append(dict(job, name=name, collect=name+'.json', visible_ordinal='0'))

    calibration, shards = [], []
    for i, device in enumerate(c['sample_blocks']['devices'] if fit_harness else ()):
        name = f'calibration-{i}'
        shards.append('/jev-work/'+name)
        opts = dict(common, phase='tpo_eval', endpoint=cal_previous['endpoint'], calibration=cal,
                    devices=[device], shard=i, shards=len(c['sample_blocks']['devices']),
                    output=shards[-1], prefetch=cal['prefetch'])
        if dual:
            opts['single_card'] = dict(single, source_card_text=source_text)
            if dual.get('use_source_inference_mode'):
                opts['single_card']['mode'] = modes[dual['source_menu']]
        if reused_thresholds:
            opts['arms'] = ['tpo']
        write(name, opts)
        calibration.append(dict(name=name, devices=[device], **c['eval_container']))
    for job in calibration+workers:
        job['visible_ordinal'] = '0'
    fit = dict(common, phase='tpo_score', calibration=cal, calibration_fit=True,
               shards=shards, output='/jev-work/thresholds.json')
    if reused_thresholds and fit_harness:
        name = 'prior-stage1-thresholds.json'
        source = c['reuse_stage1_evaluation']['train_thresholds']
        shutil.copyfile(source['path'], entry/name)
        if file_hash(entry/name) != source['sha256']:
            raise ValueError('Stage1 threshold receipt changed while copying')
        fit['reused_stage1_thresholds'] = dict(path='/jev-entry/'+name, sha256=source['sha256'])
    cal_groups = []
    score = dict(common, phase='tpo_score', queue=queue, endpoints=ports, inferred_arms=inferred,
                 probability_panels=panels, output='/jev-work/metrics.json',
                 official_combination=official)
    if 'require_concurrent_workers' in c:
        from tools.reports.card_evaluation_replicas import replica_count
        count = replica_count(c['require_concurrent_workers'])
        if (count <= 1 or c['sample_blocks'].get('replicas_per_device') != count
                or not finite or not single_validation or probe
                or 'resume_from' in c['sample_blocks']):
            raise ValueError('concurrent endpoint evaluation requires the admitted replica group')
        score['replica_audit'] = dict(replicas_per_device=count, workers=[
            dict(device=job['devices'][0], receipt='/jev-work/'+job['collect']) for job in workers])
        if reused:
            score['replica_audit']['reused_arm'] = reused['arm']
    if 'fixed_card_holdout' in c:
        from tools.reports.fixed_card_holdout import SCHEMA
        pin = c['fixed_card_holdout']
        holdout = read_pinned(pin)
        dataset = holdout['dataset']
        if (holdout['schema']!=SCHEMA or dataset not in ports or not ports[dataset]['use_source_cards']
                or holdout['seal_sha256']!=ports[dataset]['cache']['seal']['sha256']
                or holdout['card_catalog_sha256']!=c['cards']['sha256']):
            raise ValueError('fixed-card holdout does not match the sealed evaluation')
        target = entry/'fixed-card-holdout.json'
        shutil.copyfile(pin['path'],target)
        if file_hash(target) != pin['sha256']:
            raise ValueError('fixed-card holdout changed while freezing')
        score['fixed_card_holdout'] = dict(dataset=dataset,path='/jev-entry/'+target.name,sha256=pin['sha256'])
    if fit_harness:
        write('calibration-fit', fit)
        cal_groups = [calibration, [cpu('calibration-fit','thresholds.json')]]
        score.update(thresholds='/jev-work/thresholds.json', calibration_roster_sha256=cal['roster']['sha256'])
        if dual:
            if 'wrong_execution_cost' in cal:
                score['wrong_execution_cost'] = cal['wrong_execution_cost']
            score.update(decision_rule=cal['decision_rule'], calibration_card_digest=cal['source_card_digest'])
    if exact_archive is not None:
        score['exact_probability_archive'] = exact_archive
    if 'reuse' in c:
        reuse = c['reuse']
        old_deploy = read_pinned(reuse['deployment'])['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
        failure = read_pinned(reuse['terminal'])
        threshold = read_pinned(reuse['thresholds'])
        if (old_deploy['remote_root'] != reuse['remote_root'] or deploy['host'] != old_deploy['host']
                or deploy['image'] != old_deploy['image'] or failure['exit_code'] != 1 or failure['restart'] is not False
                or threshold['schema'] != 'jev-source-train-harness-thresholds-v1'
                or threshold['roster_sha256'] != cal['roster']['sha256']
                or {arm: fit['policy_id'] for arm, fit in threshold['arms'].items()} != policies
                or any(fit['queries'] != cal['recordings'] or not 0 <= fit['threshold'] <= 1
                       for fit in threshold['arms'].values())):
            raise ValueError('calibration reuse must match the exact evaluated policies, roster and runtime')
        commit_json(entry/'thresholds.json', threshold)
        if file_hash(entry/'thresholds.json') != reuse['thresholds']['sha256']:
            raise ValueError('collected calibration did not reproduce the committed receipt')
        score.update(thresholds='/jev-entry/thresholds.json', thresholds_sha256=reuse['thresholds']['sha256'])
        cal_groups = []
    if 'historical_comparison' in c:
        history = c['historical_comparison']
        metrics = read_pinned(history['metrics'])
        path = Path(history['archive_root'])
        if (not path.is_absolute() or not history['datasets'] or
                any(d not in panels or panels[d]['primary'] != 'top1_macro_f1' for d in history['datasets'])):
            raise ValueError('historical comparison requires approved macro-F1 panels and an absolute archive')
        inputs.add(str(path))
        commit_json(entry/'historical-metrics.json',metrics)
        if file_hash(entry/'historical-metrics.json') != history['metrics']['sha256']:
            raise ValueError('historical metrics serialization differs')
        score['historical_comparison'] = dict(history, result_key=history_result_key(history['experiment']), metrics=dict(history['metrics'],path='/jev-entry/historical-metrics.json'))
    write('score', score)
    shutil.copyfile(repo/'configs/portable/operations/native-seal-container.json',
                    entry/'native-seal-container.json')
    if probe and cal_groups:
        raise ValueError('numerical-only replay requires reusable calibration')
    score_jobs = [] if probe else [[cpu('score','metrics.json')]]
    if checks:
        cal_groups = [checks, *cal_groups] if finite else [*cal_groups, checks]
    for port in ports.values():
        inputs.update((port['cache']['output'], port['cache']['seal']['root']))
    mounts = [shared_seals.get(p, p)+':'+p for p in sorted(inputs)
              if not any(Path(p).is_relative_to(r) for r in
                         (deploy['shared_root'], '/jev-entry', '/jev-work'))]
    if pool is not None:
        from json import loads

        completed = c['pooled_stage2_endpoint']
        s1 = loads(Path(completed['stage1_receipt']).read_bytes())
        s2 = read_pinned(completed['stage2_result'])
        endpoint_hosts = {parent['source_policy']: s1['host']}
        endpoint_hosts.update({p['root']: s2['host'] for p in training_args['audited_endpoints'].values()})
        # Scope the host replica catalog to this evaluated subset. Required inputs
        # were checked above; the multihost packer still rejects unbound targets.
        if 'local_root' in c.get('shared_evaluation_inputs', {}):
            required = {port['cache']['output'] for port in ports.values()} | set(shared_seals)
            pool = [(node, dict(d, evaluation_input_paths={k:v for k,v in
                     d['evaluation_input_paths'].items() if k in required})) for node,d in pool]
        from tools.reports.card_evaluation_multihost import prepare
        return prepare(root, pool, mounts, pre, prep, checks, calibration if cal_groups and 'reuse' not in c else [],
                       workers, score_jobs, fit_harness and 'reuse' not in c, finite, admission,
                       endpoint_hosts)
    with tarfile.open(root/'entry.tar', 'x') as archive:
        archive.add(entry, arcname='entry')
    entry_pins = {str(p.relative_to(entry)):file_hash(p) for p in
                  [*entry.glob('*.json'), *entry.glob('official-supplement/**/*.json'), entry/'source/FILES.json']}
    deploy.update(archive=str(root/'entry.tar'), entry_archive_sha256=file_hash(root/'entry.tar'), entry_pins=entry_pins,
                  chains=[[*pre, [prep], *cal_groups, workers, *score_jobs]],
                  read_only_mounts=mounts,
                  wait_for_lease=True, device_group_lease=True)
    commit_json(root/'operations-local.json', macros('NATIVE_SEAL_OPERATIONS_CONFIG',deploy))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('local')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    c, _ = load_config(args.config, args.local)
    if args.execute:
        from tools.reports.card_evaluation_multihost import execute
        path = Path(c['output'])/'multihost-evaluation.json'
        execute(json.loads(path.read_bytes()) if path.exists() else run(c))
    else:
        run(c)
