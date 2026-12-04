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
    if (not endpoint['passed'] or endpoint['policy_id'] != layout['stage1']
            or any(receipt[k] != evidence[k] for k in ('stage1','pairs_sha256','rules_sha256','support_sha256'))
            or layout['pairs_sha256'] != receipt['pairs_sha256'] or layout['rules_sha256'] != receipt['rules_sha256']
            or design['sampling']['support_sha256'] != receipt['support_sha256']
            or evidence['layout_sha256'] != file_hash(spec['layout'])
            or not margin and [b['selected'] for b in evidence['buckets']] != design['bucket_training']['microbatch_per_rank']):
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
    if margin:
        from multimodal_jev.contract_margin import validate
        from tools.reports.contract_margin_inputs import prepare as prepare_prior
        validate(margin)
        if not (root/'rules.json').exists():
            shutil.copyfile(data/'rules.json',root/'rules.json')
        pinned(root/'rules.json',receipt['rules_sha256'])
        pins['rules.json'] = receipt['rules_sha256']
        pins['prior.npz'] = prepare_prior(Path(spec['score']),Path(spec['view']),load(root/'support.json'),
                                           endpoint['policy_id'],root/'prior.npz',spec['sources'])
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
    w = margin['weights'] if margin else design['select']['weights']
    from multimodal_jev.contract_margin import TERMS, roster_digest
    terms = TERMS if margin else ('positive','negative','consistency')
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
                or (not margin and not 0 <= t['pair_count'] <= t['anchors'])
                or any(not math.isfinite(x) or x < -1e-6 for x in parts)
                or not math.isfinite(t['norm']) or t['norm'] <= 0
                or not math.isclose(t['loss'],sum(a*w[k] for a,k in zip(parts,terms)),
                                    abs_tol=1e-6,rel_tol=1e-5)):
            raise ValueError(f'invalid sparse update {step}')
        if margin and not (0 <= t['detected_violations'] <= t['full_violations'] <= t['audited'] <= t['anchors']
                           and 0 <= t['top_hits'] <= margin['hard_cards']*t['audited']
                           and 0 <= t['edited'] <= t['anchors']):
            raise ValueError('invalid sampled margin counters')
        counts[t['bucket']] += t['anchors']
    if finite:
        if (len(trace) != design['trainer']['finite_updates']
                or not any(t['anchors'] == world*micros[t['bucket']] for t in trace)
                or not any(t['anchors'] % world for t in trace)):
            raise ValueError('missing full or uneven finite batch')
    elif margin:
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
