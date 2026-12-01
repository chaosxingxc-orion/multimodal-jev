"""Describe all baseline Top-1 misses of a completed one-fold screen."""
import argparse
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash


def summarize(folder, receipt):
    proof = json.loads(receipt.read_bytes())['result']
    sha, = [e['sha256'] for e in proof['evidence'] if e['file']=='audit.json']
    if proof['status']!='audited' or file_hash(folder/'audit.json')!=sha:
        raise ValueError('incorrect endpoint audit')
    audit=json.loads((folder/'audit.json').read_bytes())
    if file_hash(folder/'predictions.npz')!=audit['predictions']:
        raise ValueError('predictions differ from audited endpoint')
    meta=json.loads((folder/'panel.json').read_bytes())
    h=meta['hold_offset']
    with np.load(folder/'panel.npz',allow_pickle=False) as panel:
        all_gold, reference=panel['gold'], panel['baseline']
        fold,=[k for k in panel.files if k.startswith('hard_')]
        anchors=panel[fold][:,0]
        if np.any((anchors < 0) | (anchors >= h)):
            raise ValueError('confirmation recording among training anchors')
        y,base=all_gold[h:],reference[h:]
    wrong=base.argmax(1)!=y
    ids=np.arange(len(y))[wrong]
    def rank(matrix):
        v=matrix[wrong]; g=y[wrong]
        actual=v[np.arange(len(g)),g,None]
        return 1+np.sum((v>actual)|((v==actual)&(np.arange(v.shape[1])<g[:,None])),axis=1)
    before=rank(base)
    pairs=set(zip(all_gold[anchors], reference[anchors].argmax(1)))
    seen=np.array([(gold, rival) in pairs for gold,rival in zip(y[wrong],base[wrong].argmax(1))])
    def readout(p):
        v=p[wrong].astype(np.float64)
        return v[np.arange(len(v)),y[wrong]],np.where(np.arange(v.shape[1])!=y[wrong,None],v,-1).max(1)
    t0,b0=readout(base)
    gap=t0-b0
    output={}
    with np.load(folder/'predictions.npz',allow_pickle=False) as raw:
        if not np.array_equal(raw['baseline'],base) or not len(ids):
            raise ValueError('wrong baseline or empty error population')
        # The historical reference can be a shared control in every comparison.
        arms = set(audit['results']) - {'baseline'}
        declared = {r[k] for r in audit['exploration'] for k in ('candidate','control')} - {'baseline'}
        if arms != declared:
            raise ValueError('incomplete arm manifest')
        for arm in sorted(arms):
            key,=[s for s in raw if s.rsplit('_',1)[0]==arm]
            p=raw[key]
            t,b=readout(p); delta=t-b-gap
            hit=p.argmax(1)[wrong]==y[wrong]
            corrected=int(hit.sum())
            if audit['results'][arm][0]['fixed']!=corrected:
                raise ValueError('wrong baseline error subset')
            # A common additive logit shift preserves ordering, but can shrink
            # or widen probability margins. Log-odds differences remove it.
            # Never clip a saturated output and treat it as measured evidence.
            valid=(np.minimum.reduce([t,b,t0,b0])>0)&(np.maximum.reduce([t,b,t0,b0])<1)
            def logit(x):
                return np.log(x[valid])-np.log1p(-x[valid])
            ld=(logit(t)-logit(b))-(logit(t0)-logit(b0))
            up=t>t0
            rival_up=b>b0
            after=rank(p)
            if not np.array_equal(hit,after==1):
                raise ValueError('rank tie rule disagrees with prediction')
            output[arm]=dict(corrected=corrected, truth_up=int(up.sum()),
                    truth_down=int(np.sum(t<t0)), gap_up=int(np.sum(delta>0)),
                    median_truth_delta=float(np.median(t-t0)), median_rival_delta=float(np.median(b-b0)),
                    median_gap_delta=float(np.median(delta)),
                    both_up=int((up & rival_up).sum()), truth_up_no_rank_gain=int((up & (after>=before)).sum()),
                    rank_better_seen_pair=int(((after<before)&seen).sum()),
                    rank_better_unseen_pair=int(((after<before)&~seen).sum()),
                    rank_better=int((after<before).sum()),rank_same=int((after==before).sum()),
                    rank_worse=int((after>before).sum()), finite_log_odds_pairs=int(valid.sum()),
                    separation_log_odds_up=int((ld>0).sum()),
                    median_separation_log_odds_delta=float(np.median(ld)) if len(ld) else None)
    return dict(population=len(y),baseline_misses=len(ids),baseline_median_gap=float(np.median(gap)),
                baseline_error_rank_histogram={str(k):int((before==k).sum()) for k in np.unique(before)},
                training_anchors=len(anchors),misses_with_pair_in_anchors=int(seen.sum()),
                endpoint_audit_sha256=sha,arms=output)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','receipt','output'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    result=summarize(args.folder,args.receipt)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
