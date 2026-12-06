"""Choose one capacity-safe micro and freeze bounded gradient calibration on TRAIN only."""
import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

from multimodal_jev.baseline import file_hash
from tools.reports.collect_harness_buckets import collect, publish


def choose_micro(probe):
    for micro in (128, 96):
        if all(len(group := [r for r in b['lanes'] if r['micro']==micro])==3
               and all(r['safe'] for r in group) for b in probe['buckets']):
            return micro
    raise ValueError('neither uniform micro meets the memory limit on all hosts and buckets')


def calibrated_design(evidence):
    micro=choose_micro(evidence['probe'])
    w=evidence['source_objective']['weights']
    norm=evidence['mean_raw_logit_gradient_norm']
    if set(norm)!=set(w) or not all(math.isfinite(g) and g>=0 for g in norm.values()):
        raise ValueError('invalid logit-gradient panel')
    active={k:w[k]*g for k,g in norm.items() if g>0}
    if not active: raise ValueError('no gradient in calibration')
    center=geometric_mean(active.values())
    # Bounded log-space shrinkage: dormant terms retain their prior, not an inverse zero.
    raw={k:v*(min(4.,max(.25,math.sqrt(center/active[k]))) if k in active else 1.) for k,v in w.items()}
    return {k:v/sum(raw.values()) for k,v in raw.items()},micro


def freeze(root,receipt,formal):
    p=collect(root)
    d=json.loads((root/'design.json').read_bytes())
    micro=choose_micro(p)
    cfg=d['microbatch_probe']
    pop=sum(b['anchors'] for b in p['buckets'])
    w=d['recording_topk']['weights']
    norm=dict.fromkeys(w,0.)
    for b in p['buckets']:
        # Three hardware replicas of the same TRAIN roster count once.
        measured=[]
        for lane in b['lanes']:
            if lane['micro']!=micro: continue
            r=json.loads((root/f"result-{lane['lane']}.json").read_bytes())
            rows=r['trace'][cfg['warmup_updates']+cfg['baseline_updates']:]
            measured.append({k:sum(t['anchors']*t['mean_logit_gradient_norms'][k] for t in rows)/r['matched_anchors'] for k in w})
        for k in w: norm[k]+=b['anchors']/pop*median(m[k] for m in measured)
    ev=dict(probe=p,schedule_sha256=d['plain_ablation']['schedule_sha256'],source_objective=d['recording_topk'],
            mean_raw_logit_gradient_norm=norm)
    weights,micro=calibrated_design(ev)
    ev['effective_weights']=weights
    ev['selected_micro']=micro
    publish(receipt,ev)
    d.pop('microbatch_probe')
    d['recording_topk']=dict(d['recording_topk'],weights=weights)
    d['recording_topk'].pop('omitted_template_credit')
    d['bucket_training']['microbatch_per_rank']=[micro]*len(p['buckets'])
    d['credit_calibration']=dict(evidence=str(receipt),sha256=file_hash(receipt))
    d['status']='measured_capacity_and_gradient_scale_requires_finite'
    publish(formal,d)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('root','receipt','formal'):p.add_argument(a,type=Path)
    freeze(**vars(p.parse_args()))
