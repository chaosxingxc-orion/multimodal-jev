"""Pair an audited legacy prediction file with an audited block endpoint; CPU only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from multimodal_jev.paired_event_decisions import compare as paired_compare
from multimodal_jev.evaluation_blocks import checked_plan, read_block
from tools.reports.audit_stage1_negative_sampling import load_panel


def read(path, digest=None):
    raw = path.read_bytes()
    if digest and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f'content mismatch: {path}')
    return json.loads(raw)


def compare(args):
    ds = args.panel
    old = read(args.history / 'top1-rescore.json')
    prior = read(args.history / 'predictions.json', old['predictions_sha256'])
    official = read(args.metrics)
    new = official['datasets'][ds]['arms'][args.arm]
    seal = old['seal_sha256']
    if (official['seals'][ds] != seal or not old['top1_metrics_independently_recomputed']
            or old['dataset'] != ds or prior['policy_id'] != old['policy_id']):
        raise ValueError('incompatible endpoint evidence')
    files = read(args.seal / 'MANIFEST.json', seal)['files']
    panel, target = f'inference/{ds}/panel.json', f'scoring/{ds}/targets.json'
    labels = read(args.seal / panel, files[panel])['candidate_ids']
    truth = read(args.seal / target, old['targets_sha256'])
    if files[target] != old['targets_sha256']:
        raise ValueError('target identity differs')
    plan = checked_plan(args.blocks, read(args.blocks / 'plan.json')['plan']['namespace'])
    if (plan['sha256'] != read(args.plan_receipt)['plan_sha256']
            or plan['plan']['inputs'][ds]['seal_sha256'] != seal
            or plan['plan']['policies'][args.arm] != new['policy_id']):
        raise ValueError('plan not bound to audited endpoint')
    jobs = [b for b in plan['plan']['blocks'] if (b['dataset'], b['arm']) == (ds, args.arm)]
    with ThreadPoolExecutor(args.io_workers) as pool:
        rows = [r for block in pool.map(lambda b: read_block(args.blocks, plan, b), jobs)
                for r in block['prob']['records']]
    ids = [t['id'] for t in truth]
    y = np.array([labels.index(t['gold']) for t in truth])
    locale = np.array([t['group'] for t in truth])
    report = dict(panel=ds, seal_sha256=seal, plan_sha256=plan['sha256'],
                  history_predictions_sha256=old['predictions_sha256'], population=len(y), arms={})
    paired = []
    scores = []
    for name, records, metrics in [('historical', prior['records'], old), ('current', rows, new)]:
        lookup = {r['id']:r['prob'] for r in records}
        if set(lookup) != set(ids) or len(records) != len(lookup) or len(lookup) != len(ids):
            raise ValueError('identity, uniqueness or coverage mismatch')
        p = np.array([lookup[k] for k in ids])
        if p.shape != (len(ids),len(labels)) or not np.all((0 <= p) & (p <= 1)):
            raise ValueError('invalid scores')
        win = p.argmax(1); ok = win == y
        g = p[np.arange(len(y)), y]; h = np.where(np.arange(len(labels)) == y[:,None], -np.inf, p).max(1)
        ranks = 1+(p>g[:,None]).sum(1)
        f1 = 2*np.bincount(y[ok],minlength=len(labels))/(np.bincount(y)+np.bincount(win,minlength=len(labels)))
        if not np.allclose([f1.mean(),ok.mean()], [metrics['top1_macro_f1'],metrics['top1_accuracy']], rtol=0, atol=1e-10):
            raise ValueError('does not reproduce independent scores')
        report['arms'][name] = dict(policy_id=metrics['policy_id'], accuracy=ok.mean(), macro_f1=f1.mean(),
            gold_mean=g.mean(), strongest_wrong_mean=h.mean(), margin_mean=(g-h).mean(),
            top1_mean=p.max(1).mean(), missed_gold_best_rank=dict(sorted(Counter(map(int,ranks[~ok])).items())),
            per_class_f1=dict(zip(labels,f1)))
        paired.append((win,ok,g,h,ranks))
        scores.append({uid:dict(zip(labels, lookup[uid], strict=True)) for uid in ids})
    (_,a,ag,ah,_),(w,b,bg,bh,rank) = paired
    lost=a & ~b; fixed=~a & b
    report['paired']=dict(both_correct=int(sum(a & b)),both_wrong=int(sum(~a & ~b)),
        lost=int(lost.sum()),fixed=int(fixed.sum()),lost_gold_not_down=int(sum(lost & (bg>=ag))),
        lost_wrong_up=int(sum(lost & (bh>ah))),lost_wrong_up_gold_not_down=int(sum(lost & (bh>ah) & (bg>=ag))),
        lost_gold_best_rank=dict(sorted(Counter(map(int,rank[lost])).items())),
        new_errors=[[*k,v] for k,v in Counter((labels[i],labels[j]) for i,j in zip(y[lost],w[lost])).most_common()],
        locale_net_correct={l:int(sum(fixed & (locale==l))-sum(lost & (locale==l))) for l in sorted(set(locale))})
    report['cluster_comparison'] = paired_compare(labels, truth, *scores, cluster='group',
        interval=dict(method='paired_cluster_percentile_bootstrap', **read(args.study)['bootstrap']))
    return report


def source_summary(train_score, train_endpoint, ceiling):
    audit, sha, _, _, rows, y, p=load_panel(train_score,train_endpoint)
    gap=read(train_endpoint/'training.json')['instruction_objective']['speech']['probability_margin']
    g=p[np.arange(len(y)),y].copy(); p[np.arange(len(y)),y]=-np.inf; h=p.max(1)
    synthetic=np.array([r['synthetic'] for r in rows.values()])
    result=dict(policy_id=audit['policy_id'],audit_sha256=sha, margin=gap, negative_ceiling=ceiling, strata={})
    for name,mask in [('all',np.ones(len(y),dtype=bool)),('human',~synthetic),('synthetic',synthetic)]:
        result['strata'][name]=dict(n=int(mask.sum()),
            ceiling_exceeded=int(sum(mask & (h>ceiling))), margin_satisfied=int(sum(mask & (g-h>=gap))),
            negative_ceiling_violated_despite_margin_satisfied=int(sum(mask & (h>ceiling) & (g-h>=gap))))
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('history','metrics','plan-receipt','blocks','seal','train-score','train-endpoint','study','output'):
        ap.add_argument('--'+key,required=True,type=Path)
    ap.add_argument('--panel',required=True); ap.add_argument('--arm',required=True)
    ap.add_argument('--io-workers',type=int,required=True)
    args=ap.parse_args()
    result=compare(args)
    result['source_train'] = source_summary(args.train_score,args.train_endpoint,
                                          read(args.study)['negative_ceiling']['probability'])
    if result['source_train']['policy_id'] != result['arms']['current']['policy_id']:
        raise ValueError('source scores from different endpoint')
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['source']:
        from multimodal_jev.local_checkpoint import commit_json
        score, endpoint, study, output = map(Path, sys.argv[2:])
        term = read(study)['negative_ceiling']
        if read(endpoint/'training.json')['instruction_objective']['negative_ceiling'] != term:
            raise ValueError('source diagnosis requires the registered objective')
        commit_json(output, source_summary(score, endpoint, term['probability']))
    else:
        main()
