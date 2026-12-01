"""Independently score the fixed operating point, routing budget and four crossed comparisons."""
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.equal_coverage import evaluate
from tools.reports.counterfactual_readout_trial import partners


def audit(cfg, section=None):
    out=Path(cfg['output'])
    fit=json.loads((out/'fit.json').read_bytes())
    if file_hash(out/'predictions.npz')!=fit['predictions'] or file_hash(out/'weights.pt')!=fit['weights']:
        raise ValueError('fitted predictions or checkpoint changed')
    panel=json.loads((out/'panel.json').read_bytes())
    t=panel['threshold']['threshold']
    hold=panel['hold_offset'] if 'hold_offset' in panel else cfg['train_per_fold']*len(cfg['rounds'])
    candidate=cfg.get('candidate','counterfactual')
    with np.load(out/'panel.npz',allow_pickle=False) as f:
        y,ids,groups,ref=[f[k][hold:] for k in ('gold','ids','groups','baseline')]
        equiv=[f[f'confirm_{k}'] for k in (0,1)]
    if section is not None:
        part = slice(*section)
        equiv=[m[(m[:,0]>=part.start)&(m[:,1]>=part.start)&(m[:,0]<part.stop)&(m[:,1]<part.stop)]-[part.start,part.start,0] for m in equiv]
        y,ids,groups,ref=[v[part] for v in (y,ids,groups,ref)]
    n=len(y)
    ix=np.arange(n)
    base_hit=ref.argmax(1)==y
    neg=y[:,None]!=np.arange(ref.shape[1])
    rival=np.where(neg,ref,-1).argmax(1)
    i,j=partners(ref,y,groups,cfg,cfg['confirmation_seed'],True).numpy().T
    a,b=y[i],y[j]
    def metrics(p):
        if p.shape!=ref.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
            raise ValueError('invalid predictions')
        hit=p.argmax(1)==y
        accepted=np.lexsort((ids,-p.max(1)))[:n*cfg['statistics']['percent']//100]
        mask=p.astype(float)>=t
        aa,bb,ab,ba=p[i,a],p[j,b],p[i,b],p[j,a]
        gaps=np.stack([aa-ab,bb-ba,aa-ba,bb-ab],axis=1)
        eq=[(float(np.mean(abs(p[u,c]-p[v,c]))) if len(u) else None) for u,v,c in (m.T for m in equiv)]
        if cfg.get('run_mode')=='business':
            # Report macro-F1 on classes with gold support in this exact population.
            labels=np.unique(y); pred=p.argmax(1)
            f1=np.mean([2*np.sum((y==j)&(pred==j))/(np.sum(y==j)+np.sum(pred==j)) for j in labels])
            extra=dict(macro_f1=float(f1),scored_labels=len(labels),mean_top1_probability=float(p.max(1).mean()))
        else:
            extra={}
        if 'confidence_observation' in cfg:
            threshold=cfg['confidence_observation']
            strongest=np.where(neg,p,-1).max(1)
            confident=p.max(1)>=threshold
            confident_and_separated=(p[ix,y]>=threshold)&(p[ix,y]-strongest>=cfg['probability_margin'])
            extra.update(confident_count=int(confident.sum()), confident_errors=int((confident&~hit).sum()),
                         confident_and_separated=int(confident_and_separated.sum()),
                         gold_rival_gap_p10=float(np.quantile(p[ix,y]-strongest,.1)),
                         low_four_gap_count=int((gaps.min(1)<cfg['probability_margin']).sum()))
        return dict(**extra,queries=n,correct=int(hit.sum()),errors=int((~hit[accepted]).sum()),accepted=len(accepted),
                    fixed=int((~base_hit&hit).sum()),lost=int((base_hit&~hit).sum()),
                    gold_brier=float(np.mean((1-p[ix,y])**2)),wrong_brier=float(np.mean(p[neg]**2)),
                    true_accept=int(mask[ix,y].sum()),hard_false=int(mask[ix,rival].sum()),all_false=int((mask&neg).sum()),
                    rows=int((gaps[:,:2]>0).all(1).sum()),columns=int((gaps[:,2:]>0).all(1).sum()),
                    four=int((gaps>0).all(1).sum()),tie=int((gaps==0).any(1).sum()),
                    worst_p10=float(np.quantile(gaps.min(1),.1)),negative_gap=eq[0],positive_gap=eq[1])
    by_arm={}
    diffs={}
    with np.load(out/'predictions.npz',allow_pickle=False) as raw:
        f={k:raw[k] if section is None else raw[k][part] for k in raw.files}
        if not np.array_equal(ref,f['baseline']):
            raise ValueError('wrong baseline')
        by_arm['baseline']=[metrics(ref)]
        for arm in cfg['arms']:
            by_arm[arm]=[metrics(f[f'{arm}_{r}']) for r in cfg['rounds']]
        for arm in ['baseline',*cfg['arms']]:
            if arm==candidate:
                continue
            diffs[arm]=[]
            for r in cfg['rounds']:
                left=ref if arm=='baseline' else f[f'{arm}_{r}']
                right=f[f'{candidate}_{r}']
                v=evaluate(ids,groups,np.stack([m.max(1) for m in (left,right)]),
                           np.stack([m.argmax(1)!=y for m in (left,right)]),**cfg['statistics'])
                diffs[arm].append(v['differences'])
    gates={arm:all(v['system']['ci'][1]<0 for v in diffs[arm]) for arm in cfg['risk_controls']}
    avg=lambda arm,k:np.mean([v[k] for v in by_arm[arm]])
    guards={}
    for arm in cfg['guard_controls']:
        guards[arm]={k:bool(avg(candidate,k)>=avg(arm,k)) for k in ('correct','true_accept')}
        guards[arm].update({k:bool(avg(candidate,k)<=avg(arm,k)) for k in (('gold_brier','hard_false','positive_gap') if len(equiv[1]) else ('gold_brier','hard_false'))})
        guards[arm]['four']=bool(avg(candidate,'four')>avg(arm,'four'))
    import hashlib
    summaries={}
    with np.load(out/'predictions.npz',allow_pickle=False) as raw:
        f={k:raw[k] if section is None else raw[k][part] for k in raw.files}
        for arm,metrics_list in by_arm.items():
            matrices=[ref] if arm=='baseline' else [f[f'{arm}_{r}'] for r in cfg['rounds']]
            summaries[arm]=dict(queries=n,policy_id=hashlib.sha256(b''.join(m.tobytes() for m in matrices)).hexdigest(),
                      accuracy=float(np.mean([v['correct']/n for v in metrics_list])),
                      accepted_accuracy=float(np.mean([1-v['errors']/v['accepted'] for v in metrics_list])))
    report=dict(arms=summaries,audited=True,pass_pilot=all(gates.values()) and all(all(d.values()) for d in guards.values()),
                n=n,groups=len(np.unique(groups)),risk_gates=gates,guards=guards,results=by_arm,
                comparisons=diffs,predictions=fit['predictions'],threshold=t)
    if section is None and cfg.get('run_mode') in ('active','business'):
        split=cfg['real_confirm']
        report['strata']={k:audit(cfg,bounds) for k,bounds in [('real',(0,split)),('unseen_synthetic',(split,n))]}
        report['pass_pilot']=report['pass_pilot'] and all(v['pass_pilot'] for v in report['strata'].values())
    return report
