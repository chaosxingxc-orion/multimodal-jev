"""Recount all endpoint reversals; no test-driven card editing or model calls."""
import argparse
from collections import Counter, defaultdict
from functools import partial
import json
from pathlib import Path

import numpy as np

from multimodal_jev import evaluation_blocks as blocks
from multimodal_jev.context_execution import map_io
from multimodal_jev.evaluation_holdout import selected
from multimodal_jev.local_config import load_config
from tools.reports.score_equal_coverage import pinned


def read_endpoints(cfg, spec):
    root, seal = Path(spec['blocks']), Path(spec['seal'])
    receipt = pinned(spec['receipt'], spec['receipt_sha'])
    name = spec['dataset']
    m = blocks.checked_plan(root, blocks.read(root/'plan.json')['plan']['namespace'])
    if m['sha256'] != receipt['replica_audit']['plan_sha256'] or m['plan']['policies'] != cfg['policies']:
        raise ValueError('unexpected plan or policy')
    binding = m['plan']['inputs'][name]
    if binding['seal_sha256'] != receipt['seals'][name]:
        raise ValueError('unexpected gold')
    manifest = pinned(seal/'MANIFEST.json', binding['seal_sha256'])
    def read(rel):
        return pinned(seal/rel, manifest['files'][rel])
    targets = read(f'scoring/{name}/targets.json')
    roster = read(f'inference/{name}/rows.json')
    if [(t['id'],t['audio_sha256']) for t in targets] != [(r['id'],r['audio_sha256']) for r in roster]:
        raise ValueError('inference roster differs from gold')
    if 'test_roster_sha256' in binding:
        targets = selected(targets, dict(path=spec['roster'], sha256=binding['test_roster_sha256']), key=lambda t:t['id'])
    if f'inference/{name}/panel.json' in manifest['files']:
        menus = [read(f'inference/{name}/panel.json')]
    else:
        bank = read(f'inference/{name}/panels.json')
        keep = {t['id'] for t in targets}
        menus = [bank[r['panel']] for r in roster if r['id'] in keep]
    labels = [q['id'] for q in menus[0]['questions']]
    if not all([q['id'] for q in menu['questions']] == labels for menu in menus):
        raise ValueError('inconsistent column order')
    ids = [t['id'] for t in targets]
    y = np.array([labels.index(t['gold']) for t in targets])
    n, k = len(ids), len(labels)
    ix = np.arange(n)
    official = receipt['datasets'][name]
    mats = []
    for arm in cfg['arms']:
        subset = [b for b in m['plan']['blocks'] if (b['dataset'], b['arm']) == (name, arm)]
        contents,_ = map_io(partial(blocks.read_block,root,m),subset,workers=cfg['io_workers'])
        rows = [r for obj in contents for r in obj['prob']['records']]
        prob = {r['id']:r['prob'] for r in rows}
        if len(rows)!=len(prob) or set(prob)!=set(ids) or len(set(ids))!=n:
            raise ValueError('incomplete population')
        p = np.array([prob[u] for u in ids])
        proof = official['arms'][arm]
        if (p.shape != (n,k) or proof['policy_id'] != cfg['policies'][arm] or proof['queries'] != n or
                not np.allclose([(p.argmax(1)==y).mean(),p.max(1).mean(),((p-(np.arange(k)==y[:,None]))**2).mean()],
                                [proof[s] for s in ('top1_accuracy','mean_top1_probability','candidate_brier')],atol=1e-12,rtol=0)):
            raise ValueError('scores differ from audited metrics')
        mats.append(p)
    return m, targets, labels, y, mats, official


def panel(cfg, spec):
    m, targets, labels, y, mats, official = read_endpoints(cfg, spec)
    n, k = len(y), len(labels)
    ix = np.arange(n)
    a,b=mats
    win=np.stack([p.argmax(1) for p in mats])
    hits=win==y
    pg=np.stack([p[ix,y] for p in mats])
    pw=np.stack([np.where(np.arange(k)==y[:,None],-1,p).max(1) for p in mats])
    rank=np.stack([1+((p>g[:,None])|((p==g[:,None])&(np.arange(k)<y[:,None]))).sum(1) for p,g in zip(mats,pg)])
    peers=None
    if 'cards' in spec:
        cards=pinned(spec['cards'],spec['cards_sha'])
        peers={key:{r['peer'] for r in data['boundaries']} for key,data in cards.items()}
    masks={'kept':hits[0]&hits[1], 'fixed':~hits[0]&hits[1], 'lost':hits[0]&~hits[1], 'both_wrong':~hits[0]&~hits[1]}
    if any(int(masks[s].sum())!=official['paired'][cfg['arms'][0]][key] for s,key in [('fixed','fixed'),('lost','regressed')]):
        raise ValueError('paired counts differ')
    def describe(mask):
        i=ix[mask]
        if not len(i):return {'n':0}
        def avg(v):return v[:,i].mean(1).tolist()
        pairs=Counter((labels[y[j]],labels[win[1,j]]) for j in i if not hits[1,j])
        # Attribute reversals against the exact rival which won AFTER the update.
        rival=win[1,i]
        reverse=~hits[1,i]
        dgold=(b[i,y[i]]-a[i,y[i]])[reverse]
        drival=(b[i,rival]-a[i,rival])[reverse]
        return dict(n=len(i),gold_mean=avg(pg),strongest_wrong_mean=avg(pw),mean_margin=avg(pg-pw),
                    top1_mean=avg(np.stack([p.max(1) for p in mats])),
                    gold_rank_hist=[np.bincount(r[i],minlength=k+1)[1:].tolist() for r in rank],
                    old_margin_median=float(np.median((pg-pw)[0,i])),ties_gold_wrong=[int((r[i]==0).sum()) for r in pg-pw],
                    initial_margin_over_010=int(((pg-pw)[0,i]>.1).sum()),
                    winner_changed=int((win[0,i]!=win[1,i]).sum()),
                    end_errors_motion=dict(gold_down_rival_not_up=int(((dgold<0)&(drival<=0)).sum()),
                       rival_up_gold_not_down=int(((dgold>=0)&(drival>0)).sum()),
                       gold_down_rival_up=int(((dgold<0)&(drival>0)).sum()),
                       other=int(((dgold>=0)&(drival<=0)).sum())),
                    end_confusions=[[*pair,count] for pair,count in sorted(pairs.items(),key=lambda x:(-x[1],x[0]))],
                    declared_outgoing_errors=sum(count for (own,other),count in pairs.items() if other in peers[own]) if peers else None)
    repeat = {}
    if spec.get('same_semantic_group'):
        by_group = defaultdict(list)
        for i, target in enumerate(targets):
            by_group[target['group']].append(i)
        repeated = [indices for indices in by_group.values() if len(indices)>1]
        if any(len(set(y[i]))!=1 for i in repeated):
            raise ValueError('semantic group contains multiple gold labels')
        repeat = dict(repeated_groups=len(repeated), recordings=sum(map(len,repeated)),
                      paired_recordings=sum(len(i)*(len(i)-1)//2 for i in repeated),
                      inconsistent_groups=[sum(len(set(w[i]))>1 for i in repeated) for w in win],
                      disagreeing_pairs=[sum(sum(w[a]!=w[b] for offset,a in enumerate(i) for b in i[offset+1:])
                                             for i in repeated).item() for w in win])
    return dict(n=n,repeat=repeat,plan=m['sha256'],metrics={arm:{key:official['arms'][arm][key] for key in
                ('positive_brier','negative_brier','candidate_brier','top1_accuracy','mean_top1_probability')} for arm in cfg['arms']},
                cases={s:describe(mask) for s,mask in masks.items()})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('config','local','output'):ap.add_argument(key,type=Path)
    args=ap.parse_args()
    cfg,_=load_config(args.config,args.local)
    result={s['dataset']:panel(cfg,s) for s in cfg['panels']}
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
