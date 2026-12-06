"""Verify harness TRAIN probe receipts before choosing the fastest memory-safe micro."""
import json
import math
from pathlib import Path

from multimodal_jev.baseline import file_hash
from multimodal_jev.harness_topk import audit_counts


def collect(root):
    def load(name): return json.loads((root/name).read_bytes())
    d = load('design.json'); layout = load('layout.json'); cfg = d['microbatch_probe']
    geo, objective = d['bucket_training'], d['recording_topk']
    joint = 'template_inputs' in d
    metric = 'including_source_read' if joint else 'anchors_per_second'
    if joint and file_hash(root/'template-assets.json')!=d['template_inputs']['asset_sha256']:
        raise ValueError('different probe asset')
    bins = cfg['probe_candidates']; seen = set(); images = set(); buckets = []
    for b, candidates in enumerate(bins):
        entries = []; matched = set(); initial = []
        for j, micro in enumerate(candidates):
            lane = j*len(bins)+b; state = load(f'state-{lane}.json'); bind = load(f'binding-{lane}.json')
            slot = (bind['host'], bind['device']); images.add(bind['image'])
            if slot in seen or state['Running'] or state['Status'] != 'exited' or state['ExitCode'] or state['OOMKilled'] or not state['FinishedAt']:
                raise ValueError(f'lane {lane}: missing independent clean exit')
            seen.add(slot); r = load(f'result-{lane}.json'); n = cfg['measured_anchors']; base = cfg.get('baseline_microbatch_per_rank', geo['microbatch_per_rank'])[b]
            if 'throughput_search' in cfg and r.get('status')=='device_oom':
                if (r['bucket'],r['micro'],r['template_asset_sha256']) != (b,micro,d.get('template_inputs',{}).get('asset_sha256')):
                    raise ValueError('invalid capacity receipt')
                matched.add((r['roster_sha256'],r['population'],r['max_tokens']))
                initial.append(r['initial_loss'])
                entries.append(dict(lane=lane,micro=micro,safe=False,status='device_oom',receipt_sha256=file_hash(root/f'result-{lane}.json')))
                continue
            if (r['bucket'],r['micro'],r['bounds'],r['policy'],r['matched_anchors'],r['baseline_micro']) != (b,micro,geo['max_tokens'][:-1],d['initialization']['policy_id'] if isinstance(d.get('initialization'),dict) else layout['stage1'],n,base):
                raise ValueError(f'lane {lane}: mismatched probe identity')
            if joint and r['template_asset_sha256'] != d['template_inputs']['asset_sha256']:
                raise ValueError('lane template asset differs')
            pre = cfg['warmup_updates']+cfg['baseline_updates']; trace = r['trace']; measured = trace[pre:]
            if (n % micro and 'throughput_search' not in cfg) or len(measured) != math.ceil(n/micro): raise ValueError('incomplete exposure')
            for step,t in enumerate(trace,1):
                audit_counts(t,objective)
                gated = 'selection' in objective['weights']
                if (gated and not 0 < t['threshold'] < 1 or not gated and
                        any(k in t for k in ('threshold','raw_threshold','selection'))):
                    raise ValueError('probe threshold contract differs')
                if t['step'] != step or t['bucket'] != b or t['anchors'] != (base if step<=pre else min(micro,n-(step-pre-1)*micro)) or not all(math.isfinite(t[key]) for key in ('loss','norm',*objective['weights'])) or t['norm'] <= 0:
                    raise ValueError(f'lane {lane}: invalid update {step}')
            if joint and objective['paired_template']['few_shot_count'] and not any(
                    t['template_counts']['few_pairs'] for t in measured):
                raise ValueError('no measured few-shot interventions')
            elapsed = sum(t['timing']['macro_seconds'] for t in measured); read = sum(t['timing']['seconds']['source_read'] for t in measured)
            if not all(math.isclose(x,y) for x,y in ((n/elapsed,r['end_to_end']),(n/(elapsed-read),r['anchors_per_second']))):
                raise ValueError('timing mismatch')
            peak = max(t['peak_reserved'] for t in trace)/r['device_bytes']; matched.add((r['roster_sha256'],r['population'],r['max_tokens']))
            initial.append(trace[0]['loss']); entries.append(dict(lane=lane,micro=micro,anchors_per_second=r['anchors_per_second'],including_source_read=r['end_to_end'],baseline_rate=r['baseline_anchors_per_second'],peak_reserved_fraction=peak,safe=peak<=cfg['max_reserved_fraction'],receipt_sha256=file_hash(root/f'result-{lane}.json')))
        if len(matched)!=1 or max(initial)!=min(initial): raise ValueError('different roster or initial loss')
        roster,population,longest=matched.pop(); selected=max((e for e in entries if e['safe']),key=lambda e:e[metric])
        buckets.append(dict(bucket=b,anchors=population,longest=longest,roster_sha256=roster,initial_loss=initial[0],selected=selected['micro'],largest_tested_success=max(e['micro'] for e in entries if e.get('status')!='device_oom'),largest_safe=max(e['micro'] for e in entries if e['safe']),lanes=entries))
    if len(images)!=1: raise ValueError('mixed images')
    if joint and [b['anchors'] for b in buckets]!=d['template_inputs']['bucket_counts']:
        raise ValueError('probe population differs from template plan')
    extra = dict(template_asset_sha256=d['template_inputs']['asset_sha256'],selection_metric=metric) if joint else {}
    return dict(**extra,initialization=d.get('initialization'),stage1=layout['stage1'],layout_sha256=file_hash(root/'layout.json'),pairs_sha256=file_hash(root/'pairs.json'),rules_sha256=file_hash(root/'rules.json'),support_sha256=file_hash(root/'support.json'),scope='source TRAIN single-device capacity and measured training throughput; no DP or quality claim',image=images.pop(),worker_archive_sha256=file_hash(root/'worker.tgz'),probe_design_sha256=file_hash(root/'design.json'),max_tokens=geo['max_tokens'],max_reserved_fraction=cfg['max_reserved_fraction'],matched_anchors_per_lane=cfg['measured_anchors'],recording_topk=objective,buckets=buckets)


def publish(path, value):
    encoded = json.dumps(value, indent=2, allow_nan=False) + chr(10)
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError('refusing to overwrite a different result: '+str(path))
    else:
        with path.open('x') as stream:
            stream.write(encoded)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--formal-design',type=Path)
    args = parser.parse_args()
    result = collect(args.root)
    publish(args.dest,result)
    selected = [b['selected'] for b in result['buckets']]
    if args.formal_design:
        design = json.loads((args.root/'design.json').read_bytes())
        if design['microbatch_probe']['status'] != 'pending' or 'template_inputs' not in design:
            raise ValueError('expected pending joint template probe')
        design['bucket_training']['microbatch_per_rank'] = selected
        design['microbatch_probe'].update(status='measured_single_npu_dp_finite_pending',
            evidence=str(args.dest),evidence_sha256=file_hash(args.dest))
        design['status'] = 'measured_single_npu_dp_finite_pending'
        publish(args.formal_design,design)
    print(selected)
