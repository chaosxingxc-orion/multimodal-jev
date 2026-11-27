"""Verify the Stage2 strict-repair contract against a sealed single-policy TRAIN score archive."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multimodal_jev.context_execution import map_cpu, map_io
from multimodal_jev.frozen_probability import reference_logits, transform
from multimodal_jev.local_config import load_config
from multimodal_jev.tpo_decision_gap import repair_certificate
from tools.reports.audit_card_scoring_benchmark import read
from tools.reports.build_membership_tpo import checked
from tools.reports.card_scoring_benchmark import read_block
from tools.reports.review_stage2_gap import roster


def load_block(task):
    path, digest, lineage = task
    prob = read_block(checked(path, digest), lineage)['records']
    return [r['id'] for r in prob], np.asarray([r['prob'] for r in prob], dtype=np.float64)


def from_receipt(binding, full_root, manifest, rows, settings):
    path = Path(binding['audit'])
    receipt = read(checked(path, binding['audit_sha256']))
    if not (receipt['passed'] is True and receipt['container_exited'] is True
            and receipt['policy_id'] == binding['policy'] and receipt['checkpoint_sha256'] == binding['checkpoint']
            and receipt['labels'] == manifest['candidate_ids'] and len(receipt['workers']) == receipt['replicas']):
        raise ValueError('different policy, seal or incomplete audit')
    full = read(checked(Path(full_root), receipt['full_sha256']))
    if (full['labels'] != manifest['candidate_ids'] or full['source_cards_sha256'] != manifest['card_input']['cards_sha256']
            or full['card_arm'] != manifest['card_input']['arm'] or full['acoustic_common'] != manifest['card_input']['acoustic_common']):
        raise ValueError('different card or audio inputs')
    by_id = {v['id']: v for v in full['rows']}
    if (len(by_id) != len(full['rows']) or len(by_id) != receipt['recordings'] or
            receipt['pairs'] != len(by_id)*len(full['labels']) or not rows.keys() <= by_id.keys() or
            any(any(by_id[key][f] != row[f] for f in ('intent','audio_sha256','synthetic')) for key,row in rows.items())):
        raise ValueError('invalid official TRAIN population')
    root = Path(receipt['predictions_root'])
    def worker(item):
        rank, stamp = item
        folder = root/f'worker-{rank}'
        info = read(checked(folder/'result.json', stamp['result_sha256']))
        blocks = info['blocks']
        if [b['name'] for b in blocks] != [f'block-{i:06d}.json' for i in range(len(blocks))]:
            raise ValueError('invalid score block ordering')
        return [(folder/b['name'], b['sha256'], info['lineage']) for b in blocks]
    groups, _ = map_io(worker, enumerate(receipt['workers']), workers=settings['io_workers'])
    tasks = [t for group in groups for t in group]
    blocks, _ = map_cpu(load_block, tasks, workers=settings['cpu_workers'],
                        min_parallel=settings['min_parallel'], chunk=settings['chunk'], window=settings['window'])
    k = len(full['labels'])
    values = np.empty((len(rows), k), dtype=np.float64)
    seen = set()
    for ids, block in blocks:
        if (len(set(ids)) != len(ids) or seen.intersection(ids) or block.shape != (len(ids),k)
                or not np.isfinite(block).all() or np.min(block)<0 or np.max(block)>1):
            raise ValueError('incomplete menu or invalid prediction')
        seen.update(ids)
        for pos,key in enumerate(ids):
            if key in rows:
                values[rows[key]['index']] = block[pos]
    if seen != by_id.keys():
        raise ValueError('archive and scoring roster differ')
    return torch.from_numpy(values), len(blocks), receipt


def transitions(gap0, gap1):
    names = ('wrong', 'tie', 'correct')
    start, end = gap0.sign().long()+1, gap1.sign().long()+1
    table = torch.bincount(3*start+end, minlength=9).reshape(3,3).tolist()
    return {name:dict(zip(names,r,strict=True)) for name,r in zip(names,table,strict=True)}


def measure(raw0, raw1, gold, scale, cfg, cohorts=None):
    z0, z1 = [reference_logits(p,scale) for p in (raw0,raw1)]
    h0, h1 = [transform(z,scale) for z in (z0,z1)]
    # The inference readout is FP32 sigmoid, so a numerical tie on the wire counts as a tie.
    q0, q1 = [transform(z.float(),scale).sigmoid().double() for z in (z0,z1)]
    mask = F.one_hot(gold, raw0.shape[1]).bool()
    def gap(s):
        return s.gather(1,gold[:,None])[:,0]-s.masked_fill(mask,-torch.inf).amax(1)
    origin = gap(raw0)
    if not torch.equal(origin.sign(), gap(q0).sign()):
        raise ValueError('calibrated source and frozen error definition differ')
    hard = origin < 0
    if not hard.any():
        raise ValueError('empty original-error denominator')
    board = transitions(origin,gap(q1))
    def metrics(q, raw, logits):
        positive = q[mask]
        negative = q[~mask]
        pred = raw.argmax(1)
        classes = raw.shape[1]
        tp = torch.bincount(gold[pred==gold],minlength=classes)
        support = torch.bincount(gold,minlength=classes)+torch.bincount(pred,minlength=classes)
        # NLL is evaluated before FP32 sigmoid rounding (the equivalent stable log score).
        bins = []
        bounds = cfg['probability_bin_edges']
        if bounds[0]!=0 or bounds[-1]!=1 or any(b<=a for a,b in zip(bounds,bounds[1:])):
            raise ValueError('invalid predeclared probability bins')
        bin_id = torch.bucketize(q, torch.tensor(bounds[1:-1],dtype=q.dtype),right=True)
        n = len(bounds)-1
        n_all = torch.bincount(bin_id.flatten(), minlength=n)
        n_pos = torch.bincount(bin_id[mask], minlength=n)
        sum_q = torch.bincount(bin_id.flatten(),weights=q.flatten(),minlength=n)
        for i in range(n):
            count = int(n_all[i])
            bins.append(dict(lower=bounds[i],upper=bounds[i+1],count=count,positives=int(n_pos[i]),
                             mean_reported=float(sum_q[i]/count) if count else None,
                             empirical_rate=float(n_pos[i].double()/count) if count else None))
        return dict(positive_nll=float(F.softplus(-logits[mask]).mean()),
                    negative_nll=float(F.softplus(logits[~mask]).mean()),calibrated_member_reliability=bins,
                    positive_brier=float((1-positive).square().mean()),negative_brier=float(negative.square().mean()),
                    raw_top1_accuracy=float((pred==gold).double().mean()),
                    raw_top1_macro_f1=float((2*tp.double()/support.clamp_min(1)).mean()),
                    mean_raw_top1_probability=float(raw.amax(1).double().mean()))
    before, after = metrics(q0,raw0,h0), metrics(q1,raw1,h1)
    required = math.ceil(cfg['strict_repair_goal']*int(hard.sum()))
    repaired = board['wrong']['correct']
    lost = board['correct']['wrong']+board['correct']['tie']
    rho = (1+cfg['minimum_target_probability_gap'])/2
    u = (1-rho)*h0.sigmoid()+rho*mask.double()
    theoretical = repair_certificate(h1[hard],u[hard],gold[hard])
    # Rounded readouts may tie even with positive real-logit gap. Enlarge the
    # bound for those rows (and any other observed wire disagreement).
    wire_gap = gap(q1)
    wire_bound = torch.maximum(theoretical, (wire_gap[hard]<=0).double())
    gates = dict(strict_repairs=repaired>=required, previously_correct_protection=lost<repaired,
                 positive_brier=after['positive_brier']-before['positive_brier']<=cfg['positive_brier_tolerance'],
                 negative_brier=after['negative_brier']-before['negative_brier']<=cfg['negative_brier_tolerance'])
    by_cohort = {}
    if cohorts is not None:
        ix, fields = cohorts
        if not torch.equal(ix.sort().values, torch.where(hard)[0]):
            raise ValueError('incomplete or duplicate strict-error cohorts')
        for name, values in fields.items():
            by_cohort[name] = {}
            for v in sorted(set(values)):
                ids = ix[torch.tensor([item == v for item in values])]
                counts = torch.bincount(wire_gap[ids].sign().long()+1,minlength=3).tolist()
                by_cohort[name][v] = dict(zip(('wrong','tie','correct'),counts,strict=True))
    return dict(cohorts=by_cohort,rows=len(gold),cards=raw0.shape[1],original_strict_errors=int(hard.sum()),required_fixes=required,
                transition_counts=board,raw_transition_counts=transitions(origin,gap(raw1)),
                repaired=repaired,lost=lost,reference_metrics=before,endpoint_metrics=after,
                failure_rate_bound_with_rounding=float(wire_bound.mean()),gates=gates,all_source_gates_pass=all(gates.values()))


def run(config, binding, cohort_path):
    torch.set_num_threads(config['cpu_threads'])
    base, man, rows = roster(config,'pool')
    _, view, _ = roster(config,'view')
    if view['pool_manifest_sha256']!=config['pool_sha256'] or view['source_policy']!=man['source_policy']:
        raise ValueError('different calibration reference')
    ref = torch.load(checked(base/'reference.pt',man['files']['reference.pt']),weights_only=True,map_location='cpu').double()
    candidate, blocks, receipt = from_receipt(binding,binding['full_roster'],man,rows,config['score_execution'])
    control = binding['policy'] == man['source_policy']
    if control and not torch.equal(candidate,ref):
        raise ValueError('same-policy control does not exactly reproduce the frozen matrix')
    if ref.shape != candidate.shape or candidate.shape!=(len(rows),len(man['candidate_ids'])):
        raise ValueError('reference and endpoint have different menus')
    ordered = sorted(rows.values(),key=lambda r:r['index'])
    lines = checked(Path(cohort_path),config['cohort_sha256']).read_text().splitlines()
    ids, *columns = zip(*(line.split('\t') for line in lines),strict=True)
    names = ('rank','replica','partner','recording_type')
    cohorts = torch.tensor([rows[key]['index'] for key in ids]),dict(zip(names,columns,strict=True))
    stats = measure(ref,candidate,torch.tensor([r['gold'] for r in ordered]),view['membership_objective']['scale'],config,cohorts)
    return dict(role='stage1_identity_control' if control else 'scored_endpoint',policy_id=binding['policy'],
                checkpoint_sha256=binding['checkpoint'],score_audit_sha256=binding['audit_sha256'],
                scoring_full_roster_sha256=receipt['full_sha256'],pool_sha256=config['pool_sha256'],view_sha256=config['view_sha256'],
                archive_blocks=blocks,archive_rows=receipt['recordings'],**stats)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('config','local','binding'):
        ap.add_argument(name)
    ap.add_argument('--cohorts', type=Path, required=True)
    args = ap.parse_args()
    config,binding = [load_config(p,args.local)[0] for p in (args.config,args.binding)]
    print(json.dumps(run(config,binding,args.cohorts),indent=2,allow_nan=False))
