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
    bins = cfg['probe_candidates']; seen = set(); images = set(); buckets = []
    for b, candidates in enumerate(bins):
        entries = []; matched = set(); initial = []
        for j, micro in enumerate(candidates):
            lane = j*len(bins)+b; state = load(f'state-{lane}.json'); bind = load(f'binding-{lane}.json')
            slot = (bind['host'], bind['device']); images.add(bind['image'])
            if slot in seen or state['Running'] or state['Status'] != 'exited' or state['ExitCode'] or state['OOMKilled'] or not state['FinishedAt']:
                raise ValueError(f'lane {lane}: missing independent clean exit')
            seen.add(slot); r = load(f'result-{lane}.json'); n = cfg['measured_anchors']; base = cfg.get('baseline_microbatch_per_rank', geo['microbatch_per_rank'])[b]
            if (r['bucket'],r['micro'],r['bounds'],r['policy'],r['matched_anchors'],r['baseline_micro']) != (b,micro,geo['max_tokens'][:-1],layout['stage1'],n,base):
                raise ValueError(f'lane {lane}: mismatched probe identity')
            pre = cfg['warmup_updates']+cfg['baseline_updates']; trace = r['trace']; measured = trace[pre:]
            if n % micro or len(measured) != n//micro: raise ValueError('incomplete exposure')
            for step,t in enumerate(trace,1):
                audit_counts(t,objective)
                if t['step'] != step or t['bucket'] != b or t['anchors'] != (base if step<=pre else micro) or not all(math.isfinite(t[key]) for key in ('loss','norm','threshold',*objective['weights'])) or t['norm'] <= 0 or not 0 < t['threshold'] < 1:
                    raise ValueError(f'lane {lane}: invalid update {step}')
            elapsed = sum(t['timing']['macro_seconds'] for t in measured); read = sum(t['timing']['seconds']['source_read'] for t in measured)
            if not all(math.isclose(x,y) for x,y in ((n/elapsed,r['end_to_end']),(n/(elapsed-read),r['anchors_per_second']))):
                raise ValueError('timing mismatch')
            peak = max(t['peak_reserved'] for t in trace)/r['device_bytes']; matched.add((r['roster_sha256'],r['population'],r['max_tokens']))
            initial.append(trace[0]['loss']); entries.append(dict(lane=lane,micro=micro,anchors_per_second=r['anchors_per_second'],including_source_read=r['end_to_end'],baseline_rate=r['baseline_anchors_per_second'],peak_reserved_fraction=peak,safe=peak<=cfg['max_reserved_fraction'],receipt_sha256=file_hash(root/f'result-{lane}.json')))
        if len(matched)!=1 or max(initial)!=min(initial): raise ValueError('different roster or initial loss')
        roster,population,longest=matched.pop(); selected=max((e for e in entries if e['safe']),key=lambda e:e['anchors_per_second'])
        buckets.append(dict(bucket=b,anchors=population,longest=longest,roster_sha256=roster,initial_loss=initial[0],selected=selected['micro'],largest_tested_success=max(candidates),largest_safe=max(e['micro'] for e in entries if e['safe']),lanes=entries))
    if len(images)!=1: raise ValueError('mixed images')
    return dict(stage1=layout['stage1'],layout_sha256=file_hash(root/'layout.json'),pairs_sha256=file_hash(root/'pairs.json'),rules_sha256=file_hash(root/'rules.json'),support_sha256=file_hash(root/'support.json'),scope='source TRAIN single-device capacity and measured training throughput; no DP or quality claim',image=images.pop(),worker_archive_sha256=file_hash(root/'worker.tgz'),probe_design_sha256=file_hash(root/'design.json'),max_tokens=geo['max_tokens'],max_reserved_fraction=cfg['max_reserved_fraction'],matched_anchors_per_lane=cfg['measured_anchors'],recording_topk=objective,buckets=buckets)


if __name__=='__main__':
    import sys
    root, dest = map(Path, sys.argv[1:])
    result = collect(root)
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + chr(10))
    print([b['selected'] for b in result['buckets']])
