"""Summarize both substitution orders of a two-factor, frozen-policy diagnostic."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from multimodal_jev.baseline import file_hash


def decompose(values):
    old, head, lora, both = (values[k] for k in ('00', '01', '10', '11'))
    cross = both - lora - head + old
    return dict(lora=lora-old+cross/2, head=head-old+cross/2, interaction=cross, total=both-old)


def review(panel, output):
    p=json.loads(panel.read_bytes()); result=json.loads(output.read_bytes())
    if (result['panel']!=file_hash(panel) or result['source']!=p['source_policy'] or result['endpoint']!=p['end_policy']
            or len(result['values'])!=len(p['examples']) or result['arithmetic']!='float32' or result['device']!='cpu'):
        raise ValueError('endpoint or panel mismatch')
    vals={k:np.asarray([v[k] for v in result['values']],dtype=float) for k in ('00','01','10','11')}
    if not all(v.shape==(len(p['examples']),len(p['examples'][0]['cards'])) and np.isfinite(v).all() for v in vals.values()):
        raise ValueError('invalid factorial output')
    before,after=(np.array([r[k] for r in p['examples']]) for k in ('ref','end'))
    groups={}
    for cohort in ('all',*sorted({r['stratum'] for r in p['examples']})):
        mask=np.array([cohort=='all' or r['stratum']==cohort for r in p['examples']])
        functions=dict(common=lambda z:z.mean(1), gold=lambda z:z[:,0],
                       gap=lambda z:z[:,0]-z[:,1:].max(1))
        groups[cohort]={}
        for metric,fn in functions.items():
            effects=decompose({k:fn(v[mask]) for k,v in vals.items()})
            if not np.allclose(effects['lora']+effects['head'],effects['total'],atol=1e-10):
                raise ValueError('incomplete decomposition')
            groups[cohort][metric]={k:float(a.mean()) for k,a in effects.items()}
        groups[cohort]['rows']=int(mask.sum())
    return dict(endpoint=result['endpoint'],panel=result['panel'],result_sha256=file_hash(output),
                seconds=result['seconds'],old_max_probability_diff=float(abs(expit(vals['00'])-before).max()),
                end_max_probability_diff=float(abs(expit(vals['11'])-after).max()),
                groups=groups, scope='endpoint only, CPU FP32, partial card menu; Shapley split over two orderings')


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('panel',type=Path);a.add_argument('values',type=Path)
    v=a.parse_args();print(json.dumps(review(v.panel,v.values),indent=2,allow_nan=False))
