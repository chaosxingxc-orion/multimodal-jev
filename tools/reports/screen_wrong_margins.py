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
        y,base=panel['gold'][h:],panel['baseline'][h:]
    wrong=base.argmax(1)!=y
    ids=np.arange(len(y))[wrong]
    def readout(p):
        v=p[wrong].astype(np.float64)
        return v[np.arange(len(v)),y[wrong]],np.where(np.arange(v.shape[1])!=y[wrong,None],v,-1).max(1)
    t0,b0=readout(base)
    gap=t0-b0
    output={}
    with np.load(folder/'predictions.npz',allow_pickle=False) as raw:
        if not np.array_equal(raw['baseline'],base) or not len(ids):
            raise ValueError('wrong baseline or empty error population')
        for pair in audit['exploration']:
            for arm in [pair['control'],pair['candidate']]:
                key,=[s for s in raw if s.rsplit('_',1)[0]==arm]
                p=raw[key]
                t,b=readout(p); delta=t-b-gap
                corrected=int(np.sum(p.argmax(1)[wrong]==y[wrong]))
                if audit['results'][arm][0]['fixed']!=corrected:
                    raise ValueError('wrong baseline error subset')
                output[arm]=dict(corrected=corrected, truth_up=int(np.sum(t>t0)),
                        truth_down=int(np.sum(t<t0)), gap_up=int(np.sum(delta>0)),
                        median_truth_delta=float(np.median(t-t0)), median_rival_delta=float(np.median(b-b0)),
                        median_gap_delta=float(np.median(delta)))
    return dict(population=len(y),baseline_misses=len(ids),baseline_median_gap=float(np.median(gap)),
                endpoint_audit_sha256=sha,arms=output)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','receipt','output'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    result=summarize(args.folder,args.receipt)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
