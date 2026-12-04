"""Registered two-host factorial: four-device training and complete held-out scoring per strategy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.stage2_step_control import CONTROL_FILE, PROBE_SCALED_ADAM, enabled, probe_scale, audit_updates
from tools.reports.transfer_probe_observation import historical, transfer_plan, measure, audit, read
from tools.reports.audit_transfer_reversals import read_endpoints


def bind_execution(c):
    """Compile a pinned experiment design into the existing menu worker config."""
    from multimodal_jev.experiment_device_plan import bind_pool, equal_node_width

    pool = bind_pool(c, 'stage2')
    if pool is not None:
        equal_node_width([(node, binding['devices']) for node, binding in pool])
        c = dict(c, width=sum(len(binding['devices']) for _, binding in pool),
                 distributed_devices=[binding['devices'] for _, binding in pool])
    if 'stage2_execution_design' not in c:
        return c
    from multimodal_jev.bucket_menu_training import menu_runtime
    from tools.reports.card_scoring_benchmark import pinned

    c = dict(c)
    binding = c.pop('stage2_execution_design')
    design = pinned(binding)
    if (design['schema'] != 'jev-experiment-design-v1' or not design['experiment_id']
            or 'bucket_training' not in c or 'formal' not in c):
        raise ValueError('a full-menu formal runtime is required for the Stage2 execution design')
    stage = design['stage2']
    if stage['epochs'] != 1:
        raise ValueError('full-menu runtime executes a single view epoch')
    model = design['model']
    size = binding.get('model_size', model['size'])
    profile = {k: model[k] for k in ('size', 'hidden_size')}
    profile.update(lora_rank=model['lora']['rank'], lora_alpha=model['lora']['alpha'])
    geometry, runtime = stage['candidate_bucket_geometry'], stage['grouped_menus']
    if size != model['size']:
        matches = [p for p in model.get('additional_probe_profiles', ()) if p['size'] == size]
        if len(matches) != 1 or size not in stage.get('candidate_runtime_by_model', {}):
            raise ValueError('no explicit Stage2 runtime for this model size')
        profile = matches[0]
        override = stage['candidate_runtime_by_model'][size]
        micros = override['microbatch_per_rank_by_bucket']
        geometry = dict(geometry, buckets=[dict(bucket, microbatch_per_rank=micro)
                       for bucket, micro in zip(geometry['buckets'], micros, strict=True)])
        runtime = dict(runtime, **override['grouped_menus'])
    c['bucket_training'] = dict(c['bucket_training'], design=geometry, grouped_menus=runtime)
    menu_runtime(c['bucket_training'], c['reward'])
    if 'training_graph' in stage:
        c['training_graph'] = stage['training_graph']
    if design['stage_transition'].get('same_trainable_parameter_set'):
        if (design['stage_transition'].get('reuse_stage1_adapter') is not True
                or design['stage_transition'].get('reuse_stage1_readout') is not True
                or model['lora']['target_language_layers'] != 'all'
                or model['readout']['kind'] != 'linear_marker'):
            raise ValueError('full shared Stage1 LoRA and linear readout contract required')
        c['layer_count'] = model['num_language_layers']
        c['train_from_stage1_scope'] = {k: profile[k] for k in ('hidden_size', 'lora_rank', 'lora_alpha')}
    c['stage2_design_sha256'] = binding['sha256']
    return c


def bind_stage1_endpoint(c, root):
    """Prepare Stage2 metadata from the audited endpoint and its mined TRAIN view."""
    from tools.reports.card_scoring_benchmark import pinned
    from tools.reports.native_seal_operations import save_once

    endpoint = Path(c['completed_stage1_endpoint'])
    score = Path(c['completed_train_score'])/'audit.json'
    view = Path(c['formal']['view'])
    receipt = read(endpoint/'receipt.json')
    train = pinned(dict(path=endpoint/'training.json', sha256=receipt['config_sha256']))
    policy = pinned(dict(path=endpoint/'endpoint-manifest.json', sha256=receipt['manifest_sha256']))
    report = read(score)
    manifest = read(view/'MANIFEST.json')
    if (receipt['passed'] is not True or receipt['container_exited'] is not True or receipt['exit_code'] != 0
            or report['passed'] is not True or report['container_exited'] is not True
            or not receipt['policy_id'] == policy['policy_id'] == report['policy_id'] == manifest['source_policy']
            or manifest['reference_sha256'] != file_hash(score)
            or manifest['source_policy_sha256'] != receipt['manifest_sha256']
            or manifest['card_input']['checkpoint_sha256'] != receipt['checkpoint_sha256']):
        raise ValueError('Stage2 requires the corresponding audited Stage1 endpoint and TRAIN scores')
    cards_sha = manifest['card_input']['cards_sha256']
    cards = pinned(dict(path=view/'cards.json', sha256=cards_sha))
    frozen = root/'frozen'
    (frozen/'targets').mkdir(parents=True, exist_ok=True)
    parent = dict(model=train['model'], base_id=train['base_id'], source_policy='/jev-endpoint',
                  source_policy_id=policy['policy_id'], source_contract=policy['contract'])
    save_once(frozen/'parent.json', parent)
    target = frozen/'targets/cards.json'
    if not target.exists():
        target.hardlink_to(view/'cards.json')
    if (file_hash(target) != cards_sha or train['single_card']['sha256'] != cards_sha
            or cards['labels'] != manifest['candidate_ids']):
        raise ValueError('Stage2 menu differs from the audited Stage1 cards')
    packed = dict(train['packed_acoustics'], path='/jev-stage2-acoustics/index.json')
    assets = dict(cache=packed)
    if 'projected_audio_receipt' in c:
        projection = read(c['projected_audio_receipt'])
        if train.get('projected_audio') != projection['pin']:
            raise ValueError('Stage2 requires the same projection as Stage1')
        assets['projected_audio'] = projection['pin']
    save_once(frozen/'optimizer-buckets.json', assets)
    return dict(c, formal=dict(c['formal'], manifest=file_hash(view/'MANIFEST.json')),
                parent_sha=file_hash(frozen/'parent.json'), cards_sha=cards_sha,
                buckets_sha=file_hash(frozen/'optimizer-buckets.json'))


def prepare(c):
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    if 'distributed_devices' not in c:
        if sorted(a for h in c['hosts'] for a in h['arms'])!=sorted(c['arms']):raise ValueError('incorrect assignment')
        if len({h['train']['host'] for h in c['hosts']})!=len(c['hosts']):raise ValueError('duplicate host')
        for h in c['hosts']:
            devices=h['train']['devices']
            if len(set(devices))!=len(devices) or len(devices)!=c['width']*len(h['arms']) or devices!=h['eval']['devices']:raise ValueError('device geometry')
    elif len(c['arms']) != 1:
        raise ValueError('a distributed Stage2 pool runs one strategy at a time')
    if 'completed_stage1_endpoint' in c:
        c = bind_stage1_endpoint(c, root)
    if 'formal' in c:
        from tools.reports.full_menu_panel import prepare_full
        pins=prepare_full(c,root)
    else:
        pins=c['panel_pins']
        for name,pin in c['panel_pins'].items():
            p=Path(c['panel'])/name
            if file_hash(p)!=pin:raise ValueError('unverified source population')
            shutil.copyfile(p,root/name)
    control={k:v for k,v in c.items() if k not in (
        'hosts','output','panel','archive_local','resources','archive_config','node_bindings','deployment',
        'packed_acoustics')}
    if 'boundary_policy' in c:
        spec=c['boundary_policy']; bank=Path(spec['bank_path'])
        if file_hash(bank)!=spec['bank_sha256']:raise ValueError('boundary bank changed')
        control['boundary_policy']=dict(spec,bank=read(bank))
    control.update(panel_sha=pins['panel.json'],arrays_sha=pins['panel.npz'])
    commit_json(root/'config.json',control)
    with tarfile.open(root/'source.tgz','w:gz') as tar:
        for k in ('src','tools'):tar.add(k,arcname=k,filter=lambda x:None if '__pycache__' in x.name else x)
    return dict(prepared=True,config=file_hash(root/'config.json'),source=file_hash(root/'source.tgz'))


def remote(d,*args):
    return subprocess.check_output(['ssh','-o','BatchMode=yes',d['host'],shlex.join(map(str,args))],text=True).strip()


def train_host(c,h,finite=False):
    root=Path(c['output']);d=h['train'];work=d['remote']+('-finite' if finite else '')
    prep=read(root/'prepare.json')
    remote(d,'mkdir','-p',work+'/code')
    for name in ('config.json','panel.npz','panel.json','source.tgz'):
        p=root/name; subprocess.run(['scp','-q',str(p),d['host']+':'+work+'/'],check=True)
        if remote(d,'sha256sum',work+'/'+name).split()[0]!=file_hash(p):raise ValueError('staging mismatch')
    remote(d,'tar','-xzf',work+'/source.tgz','-C',work+'/code')
    def one(entry):
        i,arm=entry;w=c['width'];devs=d['devices'][i*w:(i+1)*w]
        cmd=['docker','create','--name',d['tag']+'-'+arm+('-finite' if finite else ''),'--network','none','--memory',d['memory'],'--cpus',d['cpus'],'--shm-size',d['shm']]
        for node in [*(f'/dev/davinci{dev}' for dev in devs),'/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc']:cmd+=['--device',node+':'+node]
        for mount in [*d['mounts'],work+':/work',work+'/code:/code:ro']:cmd+=['-v',mount]
        cmd+=['-w','/code','-e','PYTHONPATH=/code:/code/src','-e','PYTHONDONTWRITEBYTECODE=1','-e','GLOO_SOCKET_IFNAME=lo',
              d['image'],'python','-u','-m','torch.distributed.run','--master-addr','127.0.0.1','--nproc-per-node',str(w),'--module','tools.reports.dynamic_menu_worker',arm]
        if finite:cmd.append('--finite')
        cid=remote(d,*cmd);remote(d,'docker','start',cid);print(arm,cid,flush=True)
        wait=remote(d,'docker','wait',cid)
        if wait!='0' or remote(d,'docker','inspect','--format','{{.State.Status}} {{.State.ExitCode}} {{.Image}}',cid)!='exited 0 '+d['image']:
            raise RuntimeError(arm+' '+remote(d,'docker','logs','--tail','15',cid))
        if finite:
            from multimodal_jev.bucket_menu_training import check_epoch
            sub=root/(arm+'-finite');sub.mkdir()
            receipt=sub/'finite.json'
            subprocess.run(['scp','-q',d['host']+':'+work+'/'+sub.name+'/finite.json',str(receipt)],check=True)
            result=read(receipt)
            if (result['config']!=prep['config'] or result['source']!=prep['source'] or result['world']!=w
                    or len(result['trace'])!=c['bucket_training']['finite_updates']
                    or not all(np.isfinite(row['loss']) and np.isfinite(row['norm']) and
                               -c['projection_parity']<=row['kl']<=c['max_step_kl'] for row in result['trace'])):
                raise ValueError('invalid finite bucket training')
            check_epoch(result['trace'],read(root/'panel.json')['hold_offset'],w,c['bucket_training']['design'],
                        finite=True, credit='business_credit' in c['reward'])
            return dict(arm=arm,cid=cid,receipt=file_hash(receipt))
        sub=root/arm;sub.mkdir()
        for name in ('fit.json','weights.pt'):
            subprocess.run(['scp','-q',d['host']+':'+work+'/'+arm+'/'+name,str(sub)],check=True)
        fit=read(sub/'fit.json')
        if 'bucket_training' in c:
            from multimodal_jev.bucket_menu_training import check_epoch
            check_epoch(fit['trace'],read(root/'panel.json')['hold_offset'],w,c['bucket_training']['design'],
                        credit='business_credit' in c['reward'])
            steps=len(fit['trace'])
        else:steps=c['steps']
        if (fit['source']!=prep['source'] or fit['config']!=prep['config'] or fit['weights']!=file_hash(sub/'weights.pt') or
            len(fit['trace'])!=steps or len({x['rank'] for x in fit['ranks']})!=w or fit['final']['updates']!=steps+1 or
            fit['initial']['distribution_sha256']==fit['final']['distribution_sha256']):raise ValueError('invalid trained endpoint')
        return dict(arm=arm,cid=cid,devices=devs,weights=fit['weights'])
    with ExitStack() as locks:
        for lease in sorted(d['leases']):fcntl.flock(locks.enter_context(open(lease,'a')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if remote(d,'docker','image','inspect','--format','{{.Id}}',d['image'])!=d['image']:raise ValueError('image mismatch')
        status=remote(d,'npu-smi','info')
        if any(f'No running processes found in NPU {dev} ' not in status for dev in d['devices']):raise ValueError('device already in use')
        with ThreadPoolExecutor(max_workers=len(h['arms'])) as pool:return list(pool.map(one,enumerate(h['arms'])))


def eval_host(c,h):
    root=Path(c['output']);sub=root/h['tag'];sub.mkdir()
    ec=dict(c,source=str(sub),output=str(sub),deployment=h['eval'])
    src=file_hash(root/'train.json')
    plan=dict(arms={},statistics=c['statistics'],panels={},shards_per_endpoint=c['width'])
    for i,arm in enumerate(h['arms']):
        p=root/arm/'weights.pt'
        if file_hash(p)!=read(root/arm/'fit.json')['weights']:raise ValueError('weights differ')
        dest=sub/f'probe-{i}';dest.mkdir();(dest/'weights.pt').hardlink_to(p)
        plan['arms'][arm]=dict(key=arm,lane=i,sha256=file_hash(p),layer_count=c['layer_count'])
    commit_json(sub/'prepare.json',transfer_plan(ec,historical(ec),plan,src))
    commit_json(sub/'npu.json',measure(ec))
    return audit(ec)


def formal_optimizer(worker, prepared, path, geometry, runtime_sha):
    proof = read(path)
    if (proof['config'] != prepared['config'] or proof['source'] != prepared['source']
            or proof['world'] != worker['width'] or [g['devices'] for g in geometry] != worker['distributed_devices']):
        raise ValueError('KL probe does not belong to the prepared worker and device pool')
    audit_updates(worker, proof['trace'])
    scale = probe_scale(worker, proof['trace'])
    return dict(mode=PROBE_SCALED_ADAM, config=proof['config'], source=proof['source'],
                runtime_sha256=runtime_sha, device_pool=geometry, finite_trace_sha256=file_hash(path),
                base_lr=worker['lr'], step_scale=scale, effective_lr=worker['lr'] * scale)


def train_pool(c, phase):
    from multimodal_jev.experiment_device_plan import deployments
    from multimodal_jev.source_snapshot import freeze
    from tools.reports.card_evaluation_multihost import archive, replica, write
    from tools.reports.native_seal_operations import run_pool, save_once
    from multimodal_jev.bucket_menu_training import check_epoch

    pool = deployments(c, 'stage2')
    geometry = [dict(node=node, devices=d['devices']) for node, d in pool]
    root = Path(c['output'])
    prepared = read(root/'prepare.json')
    if phase == 'train':
        admission = read(root/'finite.json')
        if (admission['admitted'] is not True or admission['prepare'] != file_hash(root/'prepare.json')
                or admission['device_pool'] != geometry):
            raise ValueError('Stage2 requires finite admission for this exact configuration')
    finite = phase == 'finite'
    arm, = c['arms']
    sparse = 'contract_select' in c
    receipt = arm+'-finite/finite.json' if finite else arm+('/receipt.json' if sparse else '/fit.json')
    package = root/('cluster-'+phase)
    common = package/'common'
    names = ('config.json', 'panel.json', 'panel.npz', 'source.tgz')
    repo = Path(__file__).resolve().parents[2]
    if sparse:
        names = tuple(prepared['pins'])
    if not common.exists():
        common.mkdir(parents=True)
        shutil.copyfile(repo/'configs/portable/operations/native-seal-container.json',
                        common/'native-seal-container.json')
        snap = freeze(repo, common/'source', patterns=c['source_patterns'], io_workers=c['io_workers'])
        for name in names:
            (common/name).hardlink_to(root/name)
        from tools.reports.card_evaluation_multihost import replica

        replica(root/'frozen', common/'frozen')
        save_once(package/'source.json', snap)
    snap = read(package/'source.json')
    pins = {name: file_hash(common/name) for name in names}
    worker = read(common/'config.json')
    allocation = read(common/'paired-devices.json') if 'paired-devices.json' in pins else worker
    if (pins['config.json'] != prepared['config'] or pins['source.tgz'] != prepared['source']
            or allocation['distributed_devices'] != c['distributed_devices']):
        raise ValueError('Stage2 pooled inputs differ from the prepared configuration')
    control = None
    if sparse and (pins != prepared['pins'] or (not finite and admission['runtime'] != snap['manifest_sha256'])):
        raise ValueError('contract runtime or its inputs changed after admission')
    if not sparse and not finite and enabled(worker):
        probe = root/'cluster-finite/node-0/ops/finite-collected.json'
        control = formal_optimizer(worker, prepared, probe, geometry, snap['manifest_sha256'])
        if control != admission.get('formal_optimizer'):
            raise ValueError('formal optimizer differs from admitted probe, code or hardware')
        save_once(common/CONTROL_FILE, control)
        pins[CONTROL_FILE] = file_hash(common/CONTROL_FILE)
    endpoint = read(Path(c['completed_stage1_endpoint'])/'receipt.json')
    endpoint_path = Path(endpoint['policy'])
    pack_sha = read(common/'frozen/optimizer-buckets.json')['cache']['sha256']
    from tools.reports.card_evaluation_multihost import collect_once, stage_asset
    from tools.reports.card_scoring_multihost import remote

    def mounts(item):
        node, deployment = item
        pack = c['packed_acoustics'][node]
        policy = endpoint_path
        if deployment['host'] != endpoint['host']:
            policy = Path(deployment['remote_root']+'-stage1-policy')
            stage_asset(deployment, package/'endpoint'/endpoint_path.name, str(policy))
        for path, identity in ((str(policy/'MANIFEST.json'), endpoint['manifest_sha256']),
                               (str(Path(pack)/'index.json'), pack_sha)):
            if remote(deployment, 'sha256sum', '--', path).split()[0] != identity:
                raise ValueError('Stage2 mounted artifact differs on ' + node)
        bindings = [*deployment['read_only_mounts'], f'{pack}:/jev-stage2-acoustics',
                    f'{policy}:/jev-endpoint']
        if 'projected_audio_receipt' in c:
            projection = read(c['projected_audio_receipt'])
            path = Path(projection['by_node'][node])
            pin = projection['pin']
            if (pin['binding']['image'] != deployment['image']
                    or remote(deployment, 'sha256sum', '--', str(path/'index.json')).split()[0] != pin['sha256']):
                raise ValueError('Stage2 projected input differs on ' + node)
            bindings.append(f"{path}:{Path(pin['path']).parent}")
        return bindings

    if any(d['host'] != endpoint['host'] for _, d in pool):
        collect_once(dict(host=endpoint['host']), str(endpoint_path.parent),
                     package/'endpoint', [endpoint_path.name])
    with ThreadPoolExecutor(max_workers=len(pool)) as executor:
        node_mounts = list(executor.map(mounts, pool))
    requests = []
    for rank, (node, deployment) in enumerate(pool):
        run_root = package/f'node-{rank}'
        entry = run_root/'entry'
        if not entry.exists():
            replica(common, entry)
            write(entry, phase, dict(phase='dynamic_menu_training', arm=arm, finite=finite,
                  inputs='/jev-entry', work='/jev-work', pins=pins, nodes=len(pool),
                  devices_per_node=len(deployment['devices']), io_workers=c['io_workers'],
                  source=dict(root='/jev-entry/source', sha256=snap['manifest_sha256'])))
        if control is not None:
            from tools.reports.card_evaluation_multihost import spec
            if spec(entry, phase)['pins'] != pins or file_hash(entry/CONTROL_FILE) != pins[CONTROL_FILE]:
                raise ValueError('staged formal optimizer pin differs')
        job = dict(c['container'], name=phase, devices=deployment['devices'])
        if rank == 0:
            job['collect'] = receipt
        requests.append(archive(run_root, entry, dict(deployment, operations=str(run_root/'ops'),
            remote_root=deployment['remote_root']+'-'+phase, tag=deployment['tag']+'-'+phase,
            idle_devices=deployment['devices'], static_torchrun=dict(
                rank=rank, rendezvous=c['rendezvous'], interface=deployment['interface'])),
            [[job]], node_mounts[rank]))
    run_pool(requests)
    primary = requests[0]
    if sparse:
        from tools.reports.contract_select_release import collect
        return collect(c, phase, prepared, geometry, requests, pins, snap['manifest_sha256'])
    proof = read(Path(primary['operations'])/(phase+'-collected.json'))
    if proof['config'] != prepared['config'] or proof['source'] != prepared['source']:
        raise ValueError('invalid pooled Stage2 update evidence')
    audit_updates(worker, proof['trace'], control['step_scale'] if control is not None else None)
    check_epoch(proof['trace'], read(root/'panel.json')['hold_offset'], c['width'],
                c['bucket_training']['design'], finite=finite, credit='business_credit' in c['reward'])
    observed = [read(Path(r['operations'])/(phase+'-launch.json'))['container_id'] for r in requests]
    if finite:
        if proof['world'] != c['width'] or len(proof['trace']) != c['bucket_training']['finite_updates']:
            raise ValueError('incomplete finite Stage2 pool evidence')
        result = dict(admitted=True, prepare=file_hash(root/'prepare.json'), device_pool=geometry, containers=observed)
        if enabled(worker):
            result['formal_optimizer'] = formal_optimizer(worker, prepared,
                Path(primary['operations'])/'finite-collected.json', geometry, snap['manifest_sha256'])
        return result
    if control is not None and any(r.get('formal_optimizer_sha256') != pins[CONTROL_FILE] for r in proof['ranks']):
        raise ValueError('not every rank used the admitted optimizer')
    if {r['rank'] for r in proof['ranks']} != set(range(c['width'])):
        raise ValueError('incomplete formal Stage2 rank set')
    collect_once(primary, primary['remote_root'], root/arm, [arm+'/weights.pt', arm+'/fit.json',
                                                              arm+'/policy', arm+'/receipt.json'])
    collected = root/arm/arm
    if (file_hash(collected/'weights.pt') != proof['weights'] or read(collected/'fit.json') != proof
            or file_hash(collected/'policy/MANIFEST.json') != proof['policy_manifest_sha256']):
        raise ValueError('transferred Stage2 policy did not match the formal run')
    return dict(passed=True, endpoint=proof['policy_id'], device_pool=geometry, containers=observed,
                **({'formal_optimizer':control} if control is not None else {}),
                host=primary['host'], remote_root=primary['remote_root'], fit=str(collected/'fit.json'),
                receipt=str(collected/'receipt.json'), policy_manifest=str(collected/'policy/MANIFEST.json'))


def run(c,phase):
    c = bind_execution(c)
    if phase=='prepare':
        if 'contract_select' in c:
            from tools.reports.contract_select_release import prepare as prepare_contract
            return prepare_contract(c)
        return prepare(c)
    if 'stage2_design_sha256' in c:
        root = Path(c['output'])
        frozen = root/'config.json'
        prep = read(root/'prepare.json')
        worker = read(frozen)
        if (file_hash(frozen) != prep['config'] or any(worker.get(key) != c.get(key) for key in
                ('stage2_design_sha256', 'bucket_training', 'training_graph', 'layer_count', 'train_from_stage1_scope'))):
            raise ValueError('Stage2 execution design differs from the prepared runtime')
    if 'distributed_devices' in c:
        if phase not in ('finite', 'train'):
            raise ValueError('use the paired-endpoint evaluation entry for a pooled run')
        return train_pool(c, phase)
    with ThreadPoolExecutor(max_workers=len(c['hosts'])) as pool:
        if phase=='finite':
            return dict(admitted=True,hosts=list(pool.map(lambda h:train_host(c,h,True),c['hosts'])),
                        prepare=file_hash(Path(c['output'])/'prepare.json'))
        if phase=='train':
            if 'bucket_training' in c:
                root=Path(c['output'])
                admission=read(root/'finite.json')
                if not admission['admitted'] or admission['prepare']!=file_hash(root/'prepare.json'):
                    raise ValueError('missing finite admission for this candidate')
            hosts=list(pool.map(lambda h:train_host(c,h),c['hosts']))
            root=Path(c['output'])
            with np.load(root/'panel.npz',allow_pickle=False) as f:
                n=read(root/'panel.json')['hold_offset']
                ix=np.sort(np.random.default_rng(c['validation_seed']).choice(np.arange(n,len(f['gold'])),size=c['validation_queries'],replace=False))
                y=f['gold'][ix];base=f['baseline'][ix]
            def metrics(p):
                if p.shape!=base.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('invalid source probabilities')
                hit=p.argmax(1)==y;prior=base.argmax(1)==y
                return dict(correct=int(hit.sum()),fixed=int((hit&~prior).sum()),lost=int((prior&~hit).sum()),**select_metrics(p,y,c['reward']))
            source={'baseline':metrics(base)}
            for arm in c['arms']:
                val=read(root/arm/'fit.json')['validation']
                if val['indices']!=ix.tolist():raise ValueError('validation roster differs')
                source[arm]=metrics(np.asarray(val['prob']))
            b=source['baseline']
            recommended=[a for a in c['arms'] if source[a]['correct']>=b['correct'] and source[a]['both_bounds']>b['both_bounds'] and source[a]['same_label_pair_mse']<=b['same_label_pair_mse']]
            return dict(completed=True,hosts=hosts,source_validation=source,source_candidates=recommended)
        results=list(pool.map(lambda h:eval_host(c,h),c['hosts']))
    panels={}; arch=historical(c)
    for spec in arch['panels']:
        ds=spec['dataset'];_,_,_,y,_,_=read_endpoints(arch,spec)
        combined={}
        for h,result in zip(c['hosts'],results,strict=True):
            if not result['audited']:raise ValueError('missing audited transfer result')
            for arm,val in result['panels'][ds].items():
                if arm=='baseline':
                    if arm in combined and combined[arm]!=val:raise ValueError('reference differs')
                elif arm not in h['arms'] or arm in combined:raise ValueError('unexpected endpoint')
                combined[arm]=val
            for arm in h['arms']:
                p=np.array(read(Path(c['output'])/h['tag']/(arm+'.json'))['panels'][ds]['prob'])
                combined[arm].update(select_metrics(p,y,c['reward'],ds!='MMSU_polysemy'))
        _,_,_,_,(base,_),_=read_endpoints(arch,spec)
        combined['baseline'].update(select_metrics(base,y,c['reward'],ds!='MMSU_polysemy'))
        panels[ds]=combined
    return dict(audited=True,panels=panels)


def select_metrics(p,y,r,semantic=True):
    v=p[np.arange(len(y)),y];wrong=np.where(np.arange(p.shape[1])==y[:,None],-1,p).max(1)
    # All distinct positive pairs, fixed rule, equal weight per supported class.
    mse=[2*len(g)/(len(g)-1)*np.var(g) for j in np.unique(y) if len(g:=v[y==j])>1]
    return dict(true_above=int((v>r['positive_floor']).sum()),wrong_below=int((wrong<r['negative_cap']).sum()),
                both_bounds=int(((v>r['positive_floor'])&(wrong<r['negative_cap'])).sum()),**({'same_label_pair_mse':float(np.mean(mse))} if semantic and mse else {}))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('config','local','phase'):cli.add_argument(key)
    a=cli.parse_args();c,_=load_config(a.config,a.local)
    commit_json(Path(c['output'])/(a.phase+'.json'),run(c,a.phase))
