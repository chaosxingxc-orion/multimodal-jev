"""One Bernoulli mirror step in free output coordinates on frozen source TRAIN data."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import io

import numpy as np
from scipy.special import expit, logit
import torch

from tools.reports.audit_choice_select_credit import read


def paired_risk(p, labels, tol):
    sign = 2 * labels - 1
    signed = np.where(labels == 1, p, 1-p)
    gap = signed[:, 0] - signed[:, 1]
    error = 1 - signed.mean(axis=1) + np.maximum(abs(gap)-tol, 0)/2
    # At an exact kink use the inactive hinge subgradient, shared between ends.
    active = (abs(gap) > tol) * np.sign(gap)
    weights = np.stack([1-active, 1+active], axis=1)
    return error**2, error[:, None]*weights*sign


def run(pkg, cfg):
    receipt = json.loads(read(pkg/'actor/ops/tpo-collected.json'))
    assert receipt['passed']
    pin = receipt['binding']['target_sha']
    root = pkg/'targets'
    manifest = json.loads(read(root/'MANIFEST.json', pin))
    def data(name):
        return read(root/name, manifest['files'][name])
    rows = json.loads(data('rows.json'))
    p = torch.load(io.BytesIO(data('reference.pt')), weights_only=True, map_location='cpu').double().numpy()
    n,k=p.shape
    ordered=sorted(rows, key=lambda name: rows[name]['index'])
    assert [rows[name]['index'] for name in ordered]==list(range(n))
    gold=np.array([rows[u]['gold'] for u in ordered])
    y=np.eye(k)[gold]
    pair_specs=defaultdict(set)
    extra={}
    def node(uid,col,ref,value):
        if uid in rows:
            idx=rows[uid]['index']
            assert p[idx,col]==ref and y[idx,col]==value
            return idx*k+col
        key=(uid,col)
        if key not in extra:
            extra[key]=(n*k+len(extra),ref,value)
        idx,old,label=extra[key]
        assert old==ref and label==value
        return idx
    for uid, links in json.loads(data('select-pairs.json'))['anchors'].items():
        for link in links:
            for s, ref, peer in zip(link['supervision'],link['anchor_reference'],link['reference'],strict=True):
                if s['relation']=='member_only':
                    continue
                i=node(uid,s['column'],ref,s['member'])
                j=node(link['id'],s['column'],peer,s['partner_member'])
                name=link['cell'] if s['relation']=='boundary' else f"{link['cell']}/{s['member']}"
                pair_specs[name].add(tuple(sorted((i,j))))
    population=np.r_[p.ravel(),[v[1] for v in extra.values()]]
    label=np.r_[y.ravel(),[v[2] for v in extra.values()]]
    assert (population>0).all() and (population<1).all()
    assert set(cfg['pair_mass'])==set(pair_specs) and np.isclose(sum(cfg['pair_mass'].values()),1.)
    assert np.isclose(cfg['select_member_share']+cfg['select_pair_share'],1)
    # Multiply both the derivative and the Bernoulli KL measure by n.
    a=np.zeros_like(population)
    rho=np.zeros_like(population)
    wc=cfg['choice_weight']
    ws=cfg['select_weight']*cfg['select_member_share']
    a[:n*k]=(wc*(y/p-1/p.sum(axis=1,keepdims=True))+2*ws*(y-p)/k).ravel()
    rho[:n*k]=wc+ws/k
    geometry={}
    for name, edges in pair_specs.items():
        ids=np.array(sorted(edges))
        probs,truth=population[ids],label[ids]
        tol=(cfg['boundary_tolerance'] if name.startswith('boundary') else
             float(np.quantile(abs(probs[:,0]-probs[:,1]),cfg['equivalence_reference_quantile'],method='inverted_cdf')))
        risk,credit=paired_risk(probs,truth,tol)
        weight=n*cfg['select_weight']*cfg['select_pair_share']*cfg['pair_mass'][name]/len(ids)
        np.add.at(a,ids,weight*credit)
        # Each pair carries the sum of two local Bernoulli KLs.
        np.add.at(rho,ids,weight)
        geometry[name]=(ids,tol,risk)
    assert (rho>0).all()
    delta=a/rho/cfg['kl_strength']
    bound=cfg['max_logit_step']
    q=expit(logit(population)+np.clip(delta,-bound,bound))
    signed=(2*label-1)*(q-population)
    assert signed.min()>=-1e-12
    def stats(v):
        mat=v[:n*k].reshape(n,k);idx=np.arange(n)
        return dict(non_strict=int((mat[idx,gold]<=np.where(y,-1,mat).max(axis=1)).sum()),
                    mean_choice_log_score=float(np.log(mat[idx,gold]/mat.sum(axis=1)).mean()),
                    mean_member_brier=float(((mat-y)**2).mean()))
    cells={}
    for name,(ids,tol,old) in geometry.items():
        new=paired_risk(q[ids],label[ids],tol)[0]
        assert (new<=old+1e-12).all()
        gap=lambda v:np.abs(v[ids[:,0]]-v[ids[:,1]])
        cells[name]=dict(unique_card_pairs=len(ids),tolerance=tol,mean_risk_before=float(old.mean()),mean_risk_after=float(new.mean()))
        if not name.startswith('boundary'):
            cells[name].update(p90_before=float(np.quantile(gap(population),.9,method='inverted_cdf')),
                p90_after=float(np.quantile(gap(q),.9,method='inverted_cdf')),
                wider=int((gap(q)>gap(population)+1e-12).sum()))
    test=np.array([[.91,.51],[.40,.36],[.32,.75],[.36,.50]])
    truth=np.array([[1,1],[1,1],[0,0],[1,0]])
    tol=.1
    derivative=paired_risk(test,truth,tol)[1]
    h=1e-6
    diff=np.stack([-(paired_risk(test+h*d,truth,tol)[0]-paired_risk(test-h*d,truth,tol)[0])/(2*h)
                   for d in np.eye(2)],axis=1)
    err=float(np.max(abs(derivative-diff)))
    assert err<1e-8
    return dict(target_manifest_sha256=pin,rows=n,width=k,extra_card_audio_nodes=len(extra),
                mean_metrics_before=stats(population),mean_metrics_after=stats(q),cells=cells,
                finite_difference_max_error=err,clipped_nodes=int((abs(delta)>bound).sum()),nodes=len(q),
                wrong_direction_nodes=int((signed < -1e-12).sum()),max_logit_step=float(np.max(abs(logit(q)-logit(population)))))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('package','config','output'):
        ap.add_argument(key,type=Path)
    args=ap.parse_args()
    result=run(args.package,json.loads(args.config.read_text()))
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
