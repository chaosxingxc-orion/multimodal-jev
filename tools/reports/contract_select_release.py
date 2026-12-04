"""Seal the source-TRAIN contracts and independently audit a sparse distributed epoch."""
import math
import shutil
from collections import Counter
from pathlib import Path

from multimodal_jev.baseline import file_hash
from tools.reports.build_stage2_contract_select import load, pinned


def prepare(c):
    root = Path(c['output']); root.mkdir(parents=True, exist_ok=True)
    spec = c['contract_select']
    design = load(Path(spec['design']))
    evidence = pinned(Path(design['microbatch_probe']['evidence']), design['microbatch_probe']['evidence_sha256'])
    layout = pinned(Path(spec['layout']), design['bucket_training']['layout_sha256'])
    data = Path(spec['support_root'])
    src = Path(spec['prepared_worker'])
    receipt = load(data/'receipt.json')
    endpoint = load(Path(c['completed_stage1_endpoint'])/'receipt.json')
    old = load(src/'prepare.json')
    margin = design.get('margin_training')
    topk = design.get('recording_topk')
    if topk is not None:
        from multimodal_jev.recording_topk import validate
        if topk.get('mode') == 'global_actor_harness':
            from multimodal_jev.harness_topk import validate
        if topk.get('mode') == 'global_actor_dual':
            from multimodal_jev.harness_topk import validate_dual as validate
        if any(k in design for k in ('margin_training','paired_design','select')):
            raise ValueError('recording Top-K must be the only training mode')
        validate(topk,len(layout['tiles']))
        if design['microbatch_probe'].get('status') == 'prior_capacity_explicit_micro_dp_finite_pending':
            prior = evidence['recording_topk']
            geo = design['bucket_training']
            if (dict(prior, selection_credit=topk['selection_credit']) != topk
                    or evidence['max_tokens'] != geo['max_tokens']
                    or evidence['max_reserved_fraction'] != design['microbatch_probe']['max_reserved_fraction']
                    or not all(row['bucket'] == i and any(
                        lane['micro'] == micro and lane['safe'] and
                        lane['peak_reserved_fraction'] <= evidence['max_reserved_fraction'] for lane in row['lanes'])
                        for i, (row, micro) in enumerate(zip(evidence['buckets'], geo['microbatch_per_rank'], strict=True)))):
                raise ValueError('requested microbatch lacks matching prior capacity evidence')
        elif design['microbatch_probe'].get('status') == 'measured_single_npu_dp_finite_pending':
            geometry = design['bucket_training']
            if (evidence['recording_topk'] != topk or evidence['max_tokens'] != geometry['max_tokens']
                    or [row['selected'] for row in evidence['buckets']] != geometry['microbatch_per_rank']):
                raise ValueError('measured single-device buckets differ from the training configuration')
    if (not endpoint['passed'] or endpoint['policy_id'] != layout['stage1']
            or any(receipt[k] != evidence[k] for k in ('stage1','pairs_sha256','rules_sha256','support_sha256'))
            or layout['pairs_sha256'] != receipt['pairs_sha256'] or layout['rules_sha256'] != receipt['rules_sha256']
            or design['sampling']['support_sha256'] != receipt['support_sha256']
            or evidence['layout_sha256'] != file_hash(spec['layout'])
            or not (margin or topk) and [b['selected'] for b in evidence['buckets']] != design['bucket_training']['microbatch_per_rank']):
        raise ValueError('source inputs, endpoint and probed bucket design must agree')
    pins = {}
    for name, source, expected in (
            ('contract-select.json',spec['design'],file_hash(spec['design'])),
            ('layout.json',spec['layout'],evidence['layout_sha256']),
            ('pairs.json',data/'pairs.json',receipt['pairs_sha256']),
            ('support.json',data/'support.json',receipt['support_sha256']),
            ('config.json',src/'config.json',layout['config_sha256']),
            ('panel.json',src/'panel.json',load(src/'config.json')['panel_sha']),
            ('source.tgz',src/'source.tgz',old['source'])):
        if not (root/name).exists():
            shutil.copyfile(source,root/name)
        pins[name] = file_hash(root/name)
        if pins[name] != expected:
            raise ValueError('invalid prepared input: '+name)
    if margin or topk:
        from tools.reports.contract_margin_inputs import prepare as prepare_prior
        if margin:
            from multimodal_jev.contract_margin import validate
            validate(margin)
        if not (root/'rules.json').exists():
            shutil.copyfile(data/'rules.json',root/'rules.json')
        pinned(root/'rules.json',receipt['rules_sha256'])
        pins['rules.json'] = receipt['rules_sha256']
        if topk and topk.get('mode') in ('global_actor_harness','global_actor_dual'):
            from multimodal_jev.local_checkpoint import commit_json
            bank = pinned(Path(design['mining']['bank']),design['mining']['bank_sha256'])
            order = bank['label_order']
            if len(set(order)) != len(order) or set(order) != layout['tiles'].keys():
                raise ValueError('frozen label order differs from compiled cards')
            path = root/'menu-order.json'
            if not path.exists(): commit_json(path,order)
            if load(path) != order: raise ValueError('menu order differs')
            pins[path.name] = file_hash(path)
        else:
            pins['prior.npz'] = prepare_prior(Path(spec['score']),Path(spec['view']),load(root/'support.json'),
                                               endpoint['policy_id'],root/'prior.npz',spec['sources'])
        if margin and 'text_aux' in margin:
            import numpy as np
            from multimodal_jev.local_checkpoint import commit_json
            from multimodal_jev.stage2_text_aux import bind_pool, validate as validate_text
            text_cfg = margin['text_aux']
            validate_text(text_cfg)
            examples = pinned(Path(spec['text_examples']),text_cfg['examples_sha256'])
            bank = pinned(Path(design['mining']['bank']),design['mining']['bank_sha256'])
            view = Path(spec['view'])
            reserved = pinned(view/'calibration.json',load(view/'MANIFEST.json')['files']['calibration.json'])
            with np.load(root/'prior.npz',allow_pickle=False) as prior:
                groups = dict(zip(prior['ids'].tolist(),prior['groups'].tolist(),strict=True))
            text_pool = bind_pool(bank,examples,load(root/'support.json'),groups,reserved,text_cfg['shots'])
            path = root/'text-pool.json'
            if path.exists():
                if load(path) != text_pool:
                    raise ValueError('existing text pool differs from TRAIN')
            else:
                commit_json(path,text_pool)
            pins[path.name] = file_hash(path)
        if 'paired_design' in design:
            from tools.reports.prepare_paired_pool import prepare_pool
            pins.update(prepare_pool(root,design,spec))
        if 'paired_design' in design or topk:
            from multimodal_jev.local_checkpoint import commit_json
            path = root/'paired-devices.json'
            geometry = dict(width=c['width'],distributed_devices=c['distributed_devices'])
            if path.exists() and load(path)!=geometry:
                raise ValueError('frozen paired allocation differs')
            if not path.exists():
                commit_json(path,geometry)
            pins[path.name] = file_hash(path)
        if margin and 'matched_retrieval' in margin:
            seed = Path(spec['matched_seed'])
            name = 'matched-seed.npz'
            if not (root/name).exists():
                shutil.copyfile(seed,root/name)
            pins[name] = file_hash(root/name)
            if pins[name] != margin['matched_retrieval']['seed_sha256']:
                raise ValueError('unexpected matched positive-pair seed')
    if not (root/'frozen').exists():
        shutil.copytree(src/'frozen',root/'frozen')
    counts = [b['anchors'] for b in evidence['buckets']]
    if sum(counts) != len(load(root/'pairs.json')):
        raise ValueError('incomplete bucket evidence')
    return dict(prepared=True, config=pins['config.json'], source=pins['source.tgz'], pins=pins,
                bucket_counts=counts, stage1=endpoint['policy_id'])


def collect(c, phase, prepared, geometry, requests, pins, runtime):
    from tools.reports.card_evaluation_multihost import collect_once
    root = Path(c['output']); design = load(root/'contract-select.json'); arm = design['arm']
    p = requests[0]; proof = load(Path(p['operations'])/(phase+'-collected.json'))
    margin = design.get('margin_training')
    trace = proof['trace']
    topk = design.get('recording_topk')
    w = (topk or margin or design['select'])['weights']
    from multimodal_jev.contract_margin import TERMS, roster_digest
    terms = TERMS if margin else ('positive','negative','consistency')
    if margin and 'text_aux' in margin:
        terms = (*terms,'text_aux')
        w = dict(w,text_aux=margin['text_aux']['weight'])
    paired = 'paired_design' in design
    if paired:
        from multimodal_jev.paired_contract_credit import TERMS as terms, effective_weights
        paired_cfg = load(root/'paired-design.json')
        w = effective_weights(paired_cfg['credit'])
    if topk:
        from multimodal_jev.recording_topk import TERMS as terms, audit_counts
    if topk and topk.get('mode') == 'global_actor_harness':
        from multimodal_jev.harness_topk import TERMS as terms, audit_counts
    if topk and topk.get('mode') == 'global_actor_dual':
        from multimodal_jev.harness_topk import DUAL_TERMS as terms, audit_counts
        prev = topk['initial_threshold']
    world = sum(len(g['devices']) for g in geometry)
    micros = design['bucket_training']['microbatch_per_rank']
    finite = phase == 'finite'
    if (proof['world'] != world or proof['backend'] != design['trainer']['collective_backend']
            or proof['config'] != pins['contract-select.json'] or proof['layout'] != pins['layout.json']
            or not trace or proof['source_policy_id'] != prepared['stage1']
            or proof['endpoint'] == prepared['stage1']):
        raise ValueError('unrelated sparse training receipt')
    counts = Counter()
    for step,t in enumerate(trace,1):
        parts = [t[k] for k in terms]
        if (t['step'] != step or not 0 <= t['bucket'] < len(micros)
                or not 0 < t['anchors'] <= world*micros[t['bucket']]
                or (not (margin or topk) and not 0 <= t['pair_count'] <= t['anchors'])
                or any(not math.isfinite(x) or x < -1e-6 for x in parts)
                or not math.isfinite(t['norm']) or t['norm'] <= 0
                or not math.isclose(t['loss'],sum(a*w[k] for a,k in zip(parts,terms)),
                                    abs_tol=1e-6,rel_tol=1e-5)):
            raise ValueError(f'invalid sparse update {step}')
        if topk:
            audit_counts(t,topk)
            if topk.get('mode') == 'global_actor_dual':
                raw, used = t['raw_threshold'], t['threshold']
                if not 0 < raw < 1 or not math.isclose(used, prev+(1-topk['ema_beta'])*(raw-prev), abs_tol=1e-12):
                    raise ValueError('invalid macro threshold history')
                prev = used
        if margin and 'text_aux' in margin and not (
                0 <= t['text_classes'] <= t['anchors'] and (t['text_classes'] or t['text_aux']==0)):
            raise ValueError('invalid macro text denominator')
        if paired and (t['text_classes']!=paired_cfg['text']['classes_per_logical_microbatch'] or
                       not 0<=t['active_edges']<=paired_cfg['confusion']['top_k']*t['anchors']):
            raise ValueError('invalid paired-card coverage')
        if margin and not paired and not (0 <= t.get("all_top_hits",0) <= t["audited"] and 0 <= t['detected_violations'] <= t['full_violations'] <= t['audited'] <= t['anchors']
                           and 0 <= t['top_hits'] <= margin['hard_cards']*t['audited']
                           and 0 <= t['edited'] <= t['anchors']):
            raise ValueError('invalid sampled margin counters')
        counts[t['bucket']] += t['anchors']
    if finite:
        if (len(trace) != design['trainer']['finite_updates']
                or not any(t['anchors'] == world*micros[t['bucket']] for t in trace)
                or not any(t['anchors'] % world if world > 1 else t['anchors'] < micros[t['bucket']] for t in trace)):
            raise ValueError('missing full or uneven finite batch')
    elif margin or topk:
        anchors = load(root/'pairs.json')
        epochs = design['trainer']['epochs']
        if (proof.get('anchor_digests') != [roster_digest(anchors)]*epochs
                or sum(counts.values()) != len(anchors)*epochs):
            raise ValueError('incomplete dynamic margin epoch')
    elif (list(counts[i] for i in range(len(micros))) != prepared['bucket_counts']
          or len(trace) != sum(math.ceil(n/(world*m)) for n,m in zip(prepared['bucket_counts'],micros))):
        raise ValueError('incomplete sparse epoch')
    name = arm+'-finite' if finite else arm
    rc = 'finite.json' if finite else 'receipt.json'
    collect_once(p,p['remote_root'],root/name,[name+'/'+rc,name+'/policy'])
    saved=root/name/name
    manifest=saved/'policy/MANIFEST.json'
    if (load(saved/rc) != proof or file_hash(manifest) != proof['manifest_sha256']
            or load(manifest)['policy_id'] != proof['endpoint']
            or any(file_hash(manifest.parent/k)!=v for k,v in load(manifest)['files'].items())):
        raise ValueError('exported policy does not match the collected update')
    common = dict(prepare=file_hash(root/'prepare.json'),runtime=runtime,device_pool=geometry,
                  containers=[load(Path(r['operations'])/(phase+'-launch.json'))['container_id'] for r in requests])
    if finite:
        return dict(common, admitted=True, updates=len(trace))
    return dict(common, passed=True, endpoint=proof['endpoint'], receipt=str(saved/rc),
                arm=arm, policy_manifest=str(manifest), host=p['host'],remote_root=p['remote_root'])
