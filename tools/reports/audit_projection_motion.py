"""Decompose native-head displacement into constant, per-card, per-audio and residual terms."""
import argparse
import json
from pathlib import Path

import numpy as np
from multimodal_jev.baseline import file_hash


def motion(root):
    fit=json.loads((root/'fit.json').read_bytes())
    if file_hash(root/'predictions.npz')!=fit['predictions']:
        raise ValueError('unbound output')
    with np.load(root/'predictions.npz',allow_pickle=False) as f, np.load(root/'panel.npz',allow_pickle=False) as panel:
        ref=f['baseline']
        n=len(ref)
        gold=panel['gold'][-n:]
        if not np.array_equal(panel['baseline'][-n:],ref):
            raise ValueError('confirmation order changed')
        rivals=np.where(gold[:,None]==np.arange(ref.shape[1]),-1,ref).argmax(1)
        ii=np.arange(n)
        def logit(x):
            x=x.astype('d')
            return np.log(x)-np.log1p(-x)
        baseline=logit(ref)
        result={}
        for k in f.files:
            if k=='baseline':continue
            delta=logit(f[k])-baseline
            mean=delta.mean()
            row=delta.mean(1,keepdims=True)-mean
            col=delta.mean(0,keepdims=True)-mean
            rem=delta-mean-row-col
            m2=np.mean(delta**2)
            parts=np.array([mean**2,np.mean(row**2),np.mean(col**2),np.mean(rem**2)])
            np.testing.assert_allclose(parts.sum(),m2,atol=1e-12,rtol=0)
            yt,yr=delta[ii,gold],delta[ii,rivals]
            result[k]=dict(logit_offset=mean,energy_fraction=parts.__truediv__(m2).tolist(),
                           true_rival_both_down=int(((yt<0)&(yr<0)).sum()),
                           median_true_shift=float(np.median(yt)),median_rival_shift=float(np.median(yr)),
                           median_absolute_gap_change=float(np.median(np.abs(yt-yr))))
    return dict(predictions=fit['predictions'],order=['global','audio','card','interaction'],motion=result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('output',type=Path)
    a=cli.parse_args()
    a.output.write_text(json.dumps(motion(a.root),indent=2,allow_nan=False)+'\n')
