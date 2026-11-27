"""Fit a shared last-layer direction on CPU fit inputs only; verify original and held-out quartets."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from multimodal_jev.decision_interaction import interaction_target
from tools.reports.decision_source_evidence import checked,read


def audit(panel, output, margin, eps):
    p=read(panel); receipt=read(output/'receipt.json');checked(panel,receipt['panel'])
    feats=torch.load(checked(output/'features.pt',receipt['file']),weights_only=True,map_location='cpu')
    items=p['examples']
    if len(feats)!=len(items) or len(items)!=receipt['rows']:raise ValueError('incomplete head inputs')
    phi=np.stack([r['features'].numpy() for r in feats]).astype(np.float64)
    z=np.stack([r['logits'].numpy() for r in feats]).astype(np.float64)
    original=np.array([r['ref'] for r in items]).reshape(z.shape)
    if z.shape!=(len(items),4) or phi.shape[:2]!=z.shape:raise ValueError('quartet geometry')
    expected=np.max(np.abs(expit(z)-original))
    if abs(expected-receipt['npu_max_abs'])>1e-6:raise ValueError('CPU comparison not reproducible')
    x,y,t=interaction_target(z[:,:2],z[:,2:],np.zeros(len(z),dtype=int),np.ones(len(z),dtype=int),margin,eps)
    desired=np.concatenate([x,y],axis=1)-z
    train=np.array([v['phase']=='fit' for v in items]);valid=np.array([v['phase']=='holdout' for v in items])
    if not np.all(train^valid) or not train.any() or not valid.any():raise ValueError('need both partitions')
    F=phi[train].reshape(-1,phi.shape[-1]);d=desired[train].reshape(-1)
    # Minimum Euclidean-norm fit to the required corner shifts, without changing
    # the scalar bias. No search over regularizers or held-out labels.
    delta,_,rank,_=np.linalg.lstsq(F,d,rcond=None)
    candidate=z+np.einsum('nci,i->nc',phi,delta)
    # Contrastive direction per quartet: the double difference cancels the
    # common audio and common card displacement in the linear projection.
    J=phi[:,0]+phi[:,3]-phi[:,1]-phi[:,2]
    signed_corners=np.array([1.,-1.,-1.,1.])
    def directions(mask):
        A=J[mask]
        effect=A@delta
        return dict(increases=int((effect>eps).sum()),decreases=int((effect < -eps).sum()),mean=float(effect.mean()),
                    common_logit_drift=float((phi[mask]@delta).mean()))
    # What can the ordinary projection loss teach the shared head at step 0?
    # Negative gradient of sum KL(t||sigmoid(z)), no optimizer, step or rollout.
    kl_direction=F.T@(expit(np.concatenate([x,y],axis=1)[train].ravel())-expit(z[train].ravel()))
    kl_norm=np.linalg.norm(kl_direction)
    if not np.isfinite(kl_norm) or kl_norm==0:raise ValueError('degenerate KL direction')
    kl_direction/=kl_norm
    # A direct interaction reward's gradient is the sum of signed four-corner
    # rows. Normalize its norm only for directional diagnostics, not as a fitted step.
    jdir=J[train].mean(axis=0);jdir/=np.linalg.norm(jdir)
    seen={tuple(sorted(v['cards'])) for v in items if v['phase']=='fit'}
    familiar=np.array([tuple(sorted(v['cards'])) in seen for v in items])
    out={}
    for name,mask in [('fit',train),('holdout',valid),('holdout_seen_class_pair',valid&familiar),('holdout_new_class_pair',valid&~familiar)]:
        if not mask.any():continue
        out[name]=dict(fitted_direction=directions(mask),interaction_first_order=dict(positive=int(((J[mask]@jdir)>eps).sum()),negative=int(((J[mask]@jdir)<-eps).sum()),mean=float((J[mask]@jdir).mean())),kl_first_order=dict(
            positive_interaction=int(((J[mask]@kl_direction)>eps).sum()),
            negative_interaction=int(((J[mask]@kl_direction)<-eps).sum()),
            correct_signed_corners=int((((phi[mask]@kl_direction)*signed_corners)>eps).sum()),
            shared_shift=float((phi[mask]@kl_direction).mean()),
            mean_interaction=float((J[mask]@kl_direction).mean())))
        for label,raw in [('npu_reference',original),('cpu_reference',expit(z)),('cpu_direction',expit(candidate))]:
            gaps=np.stack([raw[:,0]-raw[:,1],raw[:,3]-raw[:,2]],axis=1)[mask]
            across=np.stack([raw[:,0]-raw[:,2],raw[:,3]-raw[:,1]],axis=1)[mask]
            sub=raw[mask]
            out[name][label]=dict(quartets=len(gaps),strict_correct_recordings=int((gaps>eps).sum()),
                both_strict=int((gaps.min(1)>eps).sum()), both_prob_margin=int((gaps.min(1)>=margin-eps).sum()),
                both_same_card_strict=int((across.min(1)>eps).sum()), mean_pair_gap=float(gaps.mean()),
                positive_brier=float(((1-sub[:,[0,3]])**2).mean()),negative_brier=float((sub[:,[1,2]]**2).mean()))
    return dict(panel_sha=receipt['panel'],runtime=receipt,fit_constraint_rank=int(rank),fit_scalar_outputs=len(F),
                fit_max_abs_logit_residual=float(np.abs(F@delta-d).max()),weight_delta_l2=float(np.linalg.norm(delta)),
                actual_pair_targets_only=True,linearized_cpu_head=True,full_menu_evaluated=False,panels=out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('panel',type=Path);ap.add_argument('output',type=Path);ap.add_argument('reward',type=Path);a=ap.parse_args()
    cfg=read(a.reward)['reward'];print(json.dumps(audit(a.panel,a.output,cfg['margin'],cfg['roundoff']),indent=2,allow_nan=False))
