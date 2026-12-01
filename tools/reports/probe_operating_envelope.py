"""Can rethresholding recover the reference member operating point on a fixed panel?"""
import argparse
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash


def envelope(y, base, pred, theta):
    # For >= threshold, preserving at least K true accepts gives an upper
    # bound on threshold: the Kth highest gold score. This minimizes false
    # accepts among ALL scalar thresholds with that coverage, ties included.
    ix=np.arange(len(y))
    neg=np.arange(pred.shape[1])!=y[:,None]
    rivals=np.where(neg,base,-1).argmax(1)
    k=int((base[ix,y].astype(np.float64)>=theta).sum())
    if k==0:
        raise ValueError('no Stage1 true accepts')
    limit=np.sort(pred[ix,y])[-k]
    return dict(required_true=k,observed_true=int((pred[ix,y]>=limit).sum()),
                min_fixed_rival=int((pred[ix,rivals]>=limit).sum()),
                min_current_rival=int(np.sum(np.where(neg,pred,-1).max(1)>=limit)),
                min_all_negative=int(((pred>=limit)&neg).sum()))


def run(root, proof):
    a=json.loads((root/'audit.json').read_bytes())
    r=json.loads(proof.read_bytes())['result']
    if (r['status']!='audited' or not any(e['file']=='audit.json' and e['sha256']==file_hash(root/'audit.json')
                                          for e in r['evidence']) or file_hash(root/'predictions.npz')!=a['predictions']):
        raise ValueError('invalid endpoint receipt')
    h=json.loads((root/'panel.json').read_bytes())['hold_offset']
    with np.load(root/'panel.npz',allow_pickle=False) as p:
        y=p['gold'][h:]; base=p['baseline'][h:]
    with np.load(root/'predictions.npz',allow_pickle=False) as f:
        if not np.array_equal(base,f['baseline']):
            raise ValueError('different reference')
        panels={}
        for arm,(m,) in a['results'].items():
            if arm=='baseline':
                pred=base
            else:
                key,=[k for k in f if k.rpartition('_')[0]==arm]
                pred=f[key]
            result=envelope(y,base,pred,a['threshold'])
            if result['required_true']!=a['results']['baseline'][0]['true_accept']:
                raise ValueError('true coverage differs')
            panels[arm]=dict(original_fixed_rival=m['hard_false'],**result)
    return dict(audit_sha256=file_hash(root/'audit.json'),queries=len(y),arms=panels,
                scope='descriptive oracle lower bound; not a fitted or deployable threshold')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','receipt','output'):
        cli.add_argument(name,type=Path)
    args=cli.parse_args()
    args.output.write_text(json.dumps(run(args.folder,args.receipt),indent=2)+'\n')
