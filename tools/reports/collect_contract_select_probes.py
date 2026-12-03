"""Audit terminal single-device results and select the fastest admissible lane per bucket."""
import argparse
import json
import math
from pathlib import Path

from multimodal_jev.baseline import file_hash
from tools.reports.build_stage2_contract_select import load


def collect(root, design, layout):
    design = load(design)
    cfg = design['microbatch_probe']
    counts = maximum = None
    plan = load(layout)
    expected = {(b,m) for b in range(len(plan['counts'])) for m in cfg['micro_candidates']}
    cells, samples = {}, {}
    for state_path in sorted(root.glob('node-*/lane-*/state.json')):
        lane = state_path.parent
        state, task = load(state_path), load(lane/'task.json')
        b,m = key = (task['bucket'],task['micro'])
        if (state['Running'] or state['Status'] != 'exited' or state['ExitCode'] != int((lane/'exit').read_text())
                or key not in expected or key in cells or task['layout_sha256'] != file_hash(layout)):
            raise ValueError('invalid terminal lane')
        if 'support_sha256' in design['sampling'] and task.get('support_sha256') != design['sampling']['support_sha256']:
            raise ValueError('probe omitted or changed full-TRAIN support')
        if state['ExitCode']:
            if 'torch.OutOfMemoryError: NPU out of memory' not in (lane/'worker.log').read_text():
                raise ValueError('unexpected worker failure')
            cells[key] = dict(status='npu_oom')
            continue
        result = load(lane/'out/result.json')
        steps = result['trace'][cfg['warmup_updates']:]
        n = cfg['measured_anchors_per_bucket']
        current = result.get('epoch_bucket_counts',plan['counts'])
        upper = result.get('epoch_max_tokens',max(plan['lengths'].values()))
        if counts is None:
            counts,maximum = current,upper
        if current != counts or upper != maximum or sum(counts) != len(plan['lengths']):
            raise ValueError('inconsistent sampled population')
        if (result['task'] != task or result['population'] != counts[b] or sum(s['anchors'] for s in steps) != n
                or any(s['anchors'] != m or not 0 <= s['loss'] < math.inf or not math.isfinite(s['norm'])
                       or not 0 < s['seconds'] < math.inf for s in steps)
                or samples.setdefault(b,result['sample_sha256']) != result['sample_sha256']):
            raise ValueError('incompatible exposures or updates')
        cells[key] = dict(status='passed' if result['passed'] and result['parity'] <= cfg['parity_atol'] else 'parity_failed',
                max_probability_error=result['parity'],anchors_per_second=n/sum(s['seconds'] for s in steps),
                peak_allocated_bytes=max(s['peak_allocated'] for s in result['trace']),
                peak_reserved_bytes=max(s['peak_reserved'] for s in result['trace']),
                padding_fraction=1-sum(s['real_tokens'] for s in steps)/sum(s['padded_tokens'] for s in steps),
                optimizer_updates=len(steps))
    if set(cells) != expected:
        raise ValueError('incomplete probe matrix')
    rows = []
    for b,count in enumerate(counts):
        ok = [m for m in cfg['micro_candidates'] if cells[b,m]['status']=='passed']
        rows.append(dict(anchors=count,max_tokens=(plan['bounds']+[maximum])[b],
                    selected=max(ok,key=lambda m: cells[b,m]['anchors_per_second']),largest_passed=max(ok),
                    exposure_sha256=samples[b],cells={m:cells[b,m] for m in cfg['micro_candidates']}))
    return dict(stage1=plan['stage1'],layout_sha256=file_hash(layout),worker_archive_sha256=file_hash(root/'worker.tgz'),
                rules_sha256=plan['rules_sha256'],pairs_sha256=plan['pairs_sha256'],buckets=rows)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('root','design','layout'):
        ap.add_argument(key,type=Path)
    print(json.dumps(collect(**vars(ap.parse_args())),indent=2))
