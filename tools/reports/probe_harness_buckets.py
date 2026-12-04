"""Run one matched TRAIN bucket using the production harness objective on one device."""
import hashlib
import json
import math
import random
import sys
from bisect import bisect_left
from pathlib import Path

import torch

from multimodal_jev.harness_topk import audit_counts
from tools.reports.build_stage2_contract_select import load
from tools.reports.contract_select_worker import load_trainer
from tools.reports.recording_topk_worker import RecordingTopKRun


def run_lane(data, entry, out, lane):
    import torch_npu

    d = load(data/'design.json')
    cfg, geo = d['microbatch_probe'], d['bucket_training']
    bucket = lane % len(cfg['probe_candidates'])
    micro = cfg['probe_candidates'][bucket][lane // len(cfg['probe_candidates'])]
    base = cfg.get('baseline_microbatch_per_rank', geo['microbatch_per_rank'])[bucket]
    n = cfg['measured_anchors']
    bounds = geo['max_tokens'][:-1]
    if torch.npu.device_count() != 1 or n % micro:
        raise ValueError('invalid isolated device or exposure')
    device = torch.device('npu', 0)
    torch.npu.set_device(device)
    torch.npu.matmul.allow_hf32 = False
    _, pairs, pack, model, tiles, params, master, optimizer, opt, parent, handle, c = load_trainer(
        dict(d['trainer'], layout_sha256=geo['layout_sha256']),entry,data,out,device)
    worker = RecordingTopKRun(data,d,pairs,load(data/'support.json'),pack,model,tiles,opt,parent,device)
    ids = [i for i,length in worker.lengths.items() if bisect_left(bounds,length)==bucket]
    random.Random(cfg['seed']+bucket).shuffle(ids)
    worst = ids.index(max(ids,key=worker.lengths.__getitem__))
    ids[0], ids[worst] = ids[worst], ids[0]
    ref_count = cfg['baseline_updates']
    if len(ids) < n+(ref_count+1)*base or ref_count < 1:
        raise ValueError('insufficient matched reference samples')
    warm = ids[n:n+base]
    schedule = [warm]*cfg['warmup_updates']
    schedule.extend(ids[n+i*base:n+(i+1)*base] for i in range(1,ref_count+1))
    schedule.extend(ids[i:i+micro] for i in range(0,n,micro))
    worker.timing_steps = list(range(1,len(schedule)+1))
    trace, seen = [], []
    for batch in schedule:
        torch.npu.reset_peak_memory_stats()
        worker.epoch(seed=c['seed'],epoch=0,bounds=bounds,micros=geo['microbatch_per_rank'],
                     world=1,rank=0,limit=d['sampling']['context_limit'],finite=False,
                     params=params,master=master,optimizer=optimizer,clip=c['grad_clip'],
                     reduce_grads=lambda values: None,sum_tensor=lambda x:x.detach(),
                     trace=trace,seen=seen,probe_batches=[(bucket,batch)])
        row = trace[-1]
        row['peak_reserved'] = torch.npu.max_memory_reserved()
        row['peak_allocated'] = torch.npu.max_memory_allocated()
        audit_counts(row,worker.cfg)
        if not math.isfinite(row['norm']) or row['norm'] <= 0 or not math.isfinite(row['loss']):
            raise ValueError('invalid update')
    first = cfg['warmup_updates']
    baseline = trace[first:first+ref_count]
    measured = trace[first+ref_count:]
    def speed(rows, exclude_read):
        elapsed = sum(r['timing']['macro_seconds'] -
                      (r['timing']['seconds']['source_read'] if exclude_read else 0) for r in rows)
        return sum(r['anchors'] for r in rows)/elapsed
    result = dict(policy=parent['policy_id'],bucket=bucket,micro=micro,bounds=bounds,baseline_micro=base,
                  max_tokens=worker.lengths[ids[0]],population=len(ids),matched_anchors=n,
                  device_bytes=torch.npu.get_device_properties(0).total_memory,
                  roster_sha256=hashlib.sha256(json.dumps([worker.ids[i] for i in ids[:n]]).encode()).hexdigest(),
                  trace=trace,baseline_anchors_per_second=speed(baseline,True),
                  anchors_per_second=speed(measured,True),end_to_end=speed(measured,False))
    (out/'result.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    handle.remove()


if __name__ == '__main__':
    run_lane(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
