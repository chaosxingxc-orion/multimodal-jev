"""Audit the probability-supervision review criteria on immutable confirmation predictions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from multimodal_jev.equal_coverage import evaluate
from multimodal_jev.local_config import load_config
from tools.reports.counterfactual_readout_trial import digest, load_inputs, partners
from tools.reports.extend_business_reward_pilot import operating_point


def proposal_audit(p, y, groups, cfg, seed, hard):
    """Reconstruct marginal proposal weights of the partners actually drawn."""
    pairs = partners(p, y, groups, cfg, seed, hard).numpy()
    mix = cfg['hard_fraction'] if hard else 0.
    power = cfg['sampling_power']
    records = []
    reuse = np.bincount(pairs[:, 1], minlength=len(y))
    for i, j in pairs:
        eligible = np.flatnonzero((groups != groups[i]) & (y != y[i]))
        labels, counts = np.unique(y[eligible], return_counts=True)
        c = y[j]
        class_index = np.searchsorted(labels, c)
        class_weights = p[i, labels].astype(float)**power
        h_class = class_weights[class_index] / class_weights.sum()
        candidates = eligible[y[eligible] == c]
        w = p[candidates, y[i]].astype(float)**power
        h_partner = w[np.searchsorted(candidates, j)] / w.sum()
        q_class = mix*h_class + (1-mix)*counts[class_index]/len(eligible)
        q_pair = mix*h_class*h_partner + (1-mix)/len(eligible)
        records.append((i, j, c, q_class, q_pair/q_class, q_pair, reuse[j]))
    arr = np.asarray(records, dtype='<f8')
    if not np.isfinite(arr).all() or not ((arr[:, 3:6] > 0) & (arr[:, 3:6] <= 1+1e-12)).all():
        raise ValueError('invalid partner proposal')
    return dict(anchor_inclusion=1, anchor_mass=1/len(y), draws=len(y),
                unique_partners=int((reuse>0).sum()), max_partner_reuse=int(reuse.max()),
                class_range=[arr[:,3].min(),arr[:,3].max()],
                partner_given_class_range=[arr[:,4].min(),arr[:,4].max()],
                partner_given_anchor_range=[arr[:,5].min(),arr[:,5].max()],
                records_sha256=sha256(arr.tobytes()).hexdigest())


def recount(cfg, budget):
    p, _, _, y, ids, groups, pops, _ = load_inputs(cfg)
    with np.load(cfg['panels'], allow_pickle=False) as panels:
        cal = panels['calibrate']
    confirm = pops[0]
    if set(groups[cal]) & set(groups[np.concatenate(pops)]):
        raise ValueError('calibration group overlap')
    threshold = operating_point(p.numpy(), y.numpy(), cal, budget)
    ref = p[confirm].numpy()
    gold = y[confirm].numpy()
    rows = np.arange(len(gold))
    i, j = partners(ref, gold, groups[confirm], cfg, cfg['confirmation_seed'], True).numpy().T
    a, b = gold[i], gold[j]
    hard = ref.copy()
    hard[rows,gold] = -1
    rival = hard.argmax(1)
    low = ref[rows,gold] < .1
    base_hit = ref.argmax(1) == gold
    out = Path(cfg['output'])
    fit = json.loads((out/'fit.json').read_bytes())
    if digest(out/'confirmation.npz') != fit['predictions']:
        raise ValueError('changed frozen confirmation output')

    def count(mat):
        hit = mat.argmax(1)==gold
        t = threshold['threshold']
        aa,ab,ba,bb = mat[i,a],mat[i,b],mat[j,a],mat[j,b]
        gaps = np.stack([aa-ab,bb-ba,aa-ba,bb-ab],axis=1)
        margin = gaps.min(1)
        accepted = np.lexsort((ids[confirm],-mat.max(1)))[:len(rows)*cfg['statistics']['percent']//100]
        return dict(n=len(rows),fixed=int((~base_hit & hit).sum()), lost=int((base_hit & ~hit).sum()),
                    net=int(hit.sum()-base_hit.sum()), accepted=len(accepted),errors=int((~hit[accepted]).sum()),
                    true_risk=float(np.mean((1-mat[rows,gold])**2)),hard_false_accept=int((mat[rows,rival].astype(float)>=t).sum()),
                    true_accept=int((mat[rows,gold].astype(float)>=t).sum()),
                    low_gold_n=int(low.sum()),low_gold_mean=float(mat[rows[low],gold[low]].mean()) if low.any() else None,
                    rows_pass=int((gaps[:,:2]>0).all(1).sum()),columns_pass=int((gaps[:,2:]>0).all(1).sum()),
                    joint_pass=int((margin>0).sum()),boundary_ties=int((margin==0).sum()),
                    any_comparison_tied=int((gaps==0).any(1).sum()),
                    min_gap_quantiles=np.quantile(margin,[0,.1,.5]).tolist())
    with np.load(out/'confirmation.npz',allow_pickle=False) as raw:
        if not np.array_equal(raw['baseline'],ref):
            raise ValueError('wrong baseline')
        data={'baseline':[count(ref)]}
        for arm in cfg['arms']:
            data[arm]=[count(raw[f'{arm}_{r}']) for r in cfg['rounds']]
        comparisons={}
        for left,right in [('baseline','member'),('member','choice'),('uniform_cf','counterfactual'),
                           ('independent','counterfactual'),('member','counterfactual')]:
            comparisons[f'{right}-vs-{left}']=[]
            for r in cfg['rounds']:
                mats=[raw[k if k=='baseline' else f'{k}_{r}'] for k in (left,right)]
                res=evaluate(ids[confirm],groups[confirm],np.stack([m.max(1) for m in mats]),
                             np.stack([m.argmax(1)!=gold for m in mats]),**cfg['statistics'])
                comparisons[f'{right}-vs-{left}'].append(res['differences']['system'])
    official=json.loads((out/'audit.json').read_bytes())
    for arm, rounds in data.items():
        for row,prior in zip(rounds,[official['baseline']] if arm=='baseline' else official['rounds'][arm],strict=True):
            if row['errors']!=prior['errors'] or row['joint_pass']!=round(prior['cross']*len(rows)):
                raise ValueError('recount differs from completed audit')
    sampling = {'confirmation': proposal_audit(ref,gold,groups[confirm],cfg,cfg['confirmation_seed'],True)}
    for r,idx in zip(cfg['rounds'],pops[1:],strict=True):
        for mode, hard_mode in [('uniform',False),('targeted',True)]:
            sampling[f'{mode}_{r}'] = proposal_audit(p[idx].numpy(),y[idx].numpy(),groups[idx],
                                                     cfg,cfg['seed']+r,hard_mode)
    return dict(sampling=sampling,predictions_sha256=fit['predictions'],threshold=threshold,calibration_n=len(cal),budget=budget,
                pairs=len(i),unique_pairs=len(set(zip(i.tolist(),j.tolist()))),rounds=data,comparisons=comparisons)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('config','local','output'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--negative-budget',type=float,required=True)
    args=parser.parse_args()
    cfg,_=load_config(args.config,args.local)
    args.output.write_text(json.dumps(recount(cfg,args.negative_budget),indent=2,allow_nan=False)+'\n')
