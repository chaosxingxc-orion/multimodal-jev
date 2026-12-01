"""Measure independent local update directions on TRAIN folds; never open confirmation features."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from multimodal_jev.baseline import file_hash
from tools.reports.counterfactual_readout_trial import partners
from multimodal_jev.counterfactual_boundary import pair_cost


def audit(cfg,root):
    dtype=torch.float64
    torch.set_num_threads(cfg['threads'])
    b=cfg['train_per_fold']
    n=b*len(cfg['rounds'])
    proof={row['block']:row for row in json.loads((root/'features.json').read_bytes())['blocks']}
    blocks=[]
    for i in range(0,n,cfg['recordings_per_block']):
        j=i//cfg['recordings_per_block']
        p=root/'training-features'/f'features-{j}.pt'
        if proof[j]['start']!=i or i+proof[j]['rows']>n or file_hash(p)!=proof[j]['sha256']:
            raise ValueError('unbound TRAIN feature')
        blocks.append(torch.load(p,weights_only=True))
    feat=torch.cat(blocks).to(dtype)
    with np.load(root/'panel.npz',allow_pickle=False) as p:
        base=p['baseline'][:n]; gold=torch.from_numpy(p['gold'][:n]); groups=p['groups'][:n]
    rs=[]; ix=torch.arange(b)
    for r in cfg['rounds']:
        sl=slice(b*r,b*(r+1))
        f=feat[sl]; z=torch.tensor(base[sl],dtype=dtype).logit(); y=gold[sl]
        rivals=z.masked_fill(F.one_hot(y,z.shape[1]).bool(),-torch.inf).argmax(1)
        diff=f[ix,y]-f[ix,rivals]
        gap=z[ix,y]-z[ix,rivals]
        mean=f.mean((0,1))
        pairs=partners(base[sl],y.numpy(),groups[sl],cfg,cfg['seed']+r,True)
        w=torch.zeros(f.shape[2],dtype=dtype,requires_grad=True)
        cost=pair_cost(z+f@w,y,pairs,'conditional',cfg['edge_temperature'])
        grad,=torch.autograd.grad(cost,w)
        unit=mean/mean.norm()
        raw=-grad
        constrained=raw-unit*torch.dot(unit,raw)
        wrong=gap<0
        if not wrong.any():
            raise ValueError('no strict training error available')
        # Gradient of log P(correct | exactly one acceptance) on current strict reversals.
        repaired=(torch.sigmoid(-gap[wrong])[:,None]*diff[wrong]).mean(0)
        repaired-=unit*torch.dot(unit,repaired)
        rs.append((diff,gap,mean,raw,constrained,repaired))
    res=[]
    for r,(d,g,m,raw,proj,repair) in enumerate(rs):
        other=[]
        for s,(d2,g2,m2,*_) in enumerate(rs):
            if s==r: continue
            shifts=[]
            for v in [raw,proj,repair]:
                delta=d2@(v/v.norm())
                wrong=g2<0
                shifts.append(dict(avg_common_shift=float(m2@(v/v.norm())),strict_wrong=int(wrong.sum()),
                                   strict_wrong_helped=int((delta[wrong]>0).sum()),
                                   avg_strict_wrong_margin_direction=float(delta[wrong].mean()),
                                   avg_initially_correct_margin_direction=float(delta[g2>0].mean())))
            other.append(dict(fold=s,raw=shifts[0],orthogonal=shifts[1],active_repair=shifts[2]))
        res.append(dict(fold=r,removed_gradient_energy=1-float(proj.norm().square()/raw.norm().square()),
                        retained_fraction=float(proj.norm()/raw.norm()),validations=other))
    return dict(population=n,source='native 214 TRAIN folds only',folds=res)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('config','root','output'):cli.add_argument(name,type=Path)
    a=cli.parse_args()
    a.output.write_text(json.dumps(audit(json.loads(a.config.read_bytes()),a.root),indent=2,allow_nan=False)+'\n')
