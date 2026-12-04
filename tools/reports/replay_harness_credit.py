"""Replay output-level credit, without fitting model weights or reading any TEST data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from multimodal_jev.harness_decision import decide, fit_interval


def report(directory, design, reference):
    read = lambda path: json.loads(path.read_bytes())
    job = read(directory / 'job.json')
    cfg = read(design)['recording_topk']
    ref = read(reference)
    digest = hashlib.sha256((directory / 'job.json').read_bytes()).hexdigest()
    if (job['policy'] != ref['policy'] or digest != ref['job_sha256']
            or cfg['rank_temperature'] != 1 or cfg['gate_temperature'] != 1):
        raise ValueError('unexpected frozen panel or analytic replay temperature')
    rows = {}
    ordered = [r['id'] for r in job['rows']]
    for i in range(job['lanes']):
        shard = read(directory / f'scores-{i}.json')
        if (shard['job'] != digest or shard['policy'] != job['policy'] or shard['labels'] != job['labels']
                or len(set(shard['ids'])) != len(shard['ids']) or rows.keys() & set(shard['ids'])):
            raise ValueError('unrelated or duplicate scores')
        rows.update(zip(shard['ids'], shard['prob'], strict=True))
    if len(set(ordered)) != len(ordered) or set(rows) != set(ordered) or len(rows) != ref['n']:
        raise ValueError('incomplete historical panel')
    y = np.array([job['labels'].index(r['intent']) for r in job['rows']])
    P = np.array([rows[u] for u in ordered], dtype=float)
    if P.shape != (len(y), cfg['classes']) or not np.isfinite(P).all() or ((P < 0) | (P > 1)).any():
        raise ValueError('invalid full menu probabilities')
    win = P.argmax(1)
    ii = np.arange(len(y))
    p = P[ii,y]
    N = P.copy()
    N[ii,y] = -1
    k = cfg['top_k']
    neg = np.sort(N, axis=1)[:, -k:][:, ::-1]
    h = neg[:,0]
    if (win == y).sum() != ref['correct']:
        raise ValueError('archived ranking not reproduced')
    t = fit_interval(p, h, cfg['initial_threshold'])
    actions = decide(P, t)
    # Clip only to invert saved probabilities; logit saturation cannot be recovered exactly.
    V = np.column_stack((p, neg))
    eps = np.finfo(float).eps
    S = np.clip(V, eps, 1-eps)
    z = np.log(S/(1-S))
    q = np.exp(z-z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    qy = q[:,0]
    a = (1-t)*p/((1-t)*p + t*(1-p))
    b = t*(1-neg)/(t*(1-neg)+(1-t)*neg)
    wrong_rank = win != y
    masks = {'all': np.ones(len(y),dtype=bool), 'choice_error': wrong_rank, 'correct_execute': actions==y,
             'wrong_execute': (actions>=0)&wrong_rank, 'defer_correct_choice': (actions<0)&~wrong_rank,
             'defer_wrong_choice': (actions<0)&wrong_rank}
    by = {}
    for name,m in masks.items():
        by[name] = dict(n=int(m.sum()))
        if not m.any():
            continue
        med = lambda x: float(np.median(x[m]))
        by[name].update(median_q=med(qy), q_below_001=int((qy[m]<.01).sum()),
                        median_rank_gold_logit_grad=med(qy*(1-qy)),
                        median_select_gold_logit_grad=med(a*(1-a)*b.mean(1)),
                        median_select_hardest_logit_grad=med(a*b[:,0]*(1-b[:,0])/k),
                        median_bce_gold_logit_grad=med(1-p),
                        median_bce_hardest_logit_grad=med(h/k))
    return dict(scope='Historical source TRAIN diagnostic; threshold fitted and described on same rows; not deployment risk.',
                policy=job['policy'], job_sha256=digest, top_k=k, fit_cut=t,
                score_entries_clipped_for_logit=int((V!=S).sum()), rows_with_at_least_one_wrong_above=int((h>t).sum()),
                rows_with_more_than_k_wrong_above=int(((N>t).sum(1)>k).sum()),
                probability_margin_already_met=int((p-h>=cfg['margin']).sum()), strata=by)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',type=Path,required=True)
    parser.add_argument('--design',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=report(args.panel,args.design,args.reference)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
