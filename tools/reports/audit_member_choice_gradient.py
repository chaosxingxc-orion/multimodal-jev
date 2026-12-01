"""Local output-coordinate gradients on the pinned source TRAIN reference. No parameter update."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from tools.reports.score_equal_coverage import pinned


def measure(root, manifest_sha):
    meta = pinned(root/'MANIFEST.json', manifest_sha)
    rows = pinned(root/'rows.json', meta['files']['rows.json'])
    raw = (root/'reference.pt').read_bytes()
    if sha256(raw).hexdigest() != meta['files']['reference.pt']:
        raise ValueError('source reference differs')
    p = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True).double()
    ordered = sorted(rows.values(), key=lambda row:row['index'])
    n, k = p.shape
    if [r['index'] for r in ordered] != list(range(n)) or not torch.all((p>0)&(p<1)):
        raise ValueError('incomplete frozen reference')
    gold = torch.tensor([r['gold'] for r in ordered])
    i = torch.arange(n)
    truth = F.one_hot(gold,k)
    # Compare component gradients with unit coefficient and unit recording mass.
    rz = torch.logit(p).requires_grad_(True)
    logp = F.logsigmoid(rz)
    choice = (logp.logsumexp(1)-logp[i,gold]).sum()
    member = F.binary_cross_entropy_with_logits(rz,truth.double(),reduction='sum')/k
    gc, = torch.autograd.grad(choice,rz)
    gm, = torch.autograd.grad(member,rz)
    gc_formula = (p/p.sum(1,keepdim=True)-truth)*(1-p)
    gm_formula = (p-truth)/k
    discrepancy=max((gc_formula-gc).abs().max().item(),(gm_formula-gm).abs().max().item())
    if discrepancy>1e-12:
        raise ValueError('closed form gradient differs')
    # Isolate the member-only mirror term (beta=step_limit=1); pair credit is excluded.
    q = torch.sigmoid(torch.logit(p)+torch.clamp(-2*(p-truth),-1,1))
    old = (p-q)/k
    old_correct = p.argmax(1)==gold
    wrong = p.masked_fill(truth.bool(),-1).argmax(1)
    out = {}
    for label,mask in [('all',i>=0),('wrong',~old_correct),('gold_below_010',p[i,gold]<.1)]:
        j=i[mask]
        entry=dict(n=len(j))
        if len(j):
            for key,grad in [('member_mirror',old),('member_log_score',gm),('choice_log_share',gc)]:
                entry[key]=dict(median_abs_gold=float(grad[j,gold[j]].abs().median()),
                                median_abs_competitor=float(grad[j,wrong[j]].abs().median()))
        out[label]=entry
    # Exercise the implemented objective at the true Bernoulli posterior, with no pairs.
    # Repeated labels realize eta=1/4 exactly. Two output cards share no parameters.
    from multimodal_jev.select_mirror import objective
    z0 = torch.logit(torch.tensor([.25,.75])).requires_grad_(True)
    target = torch.tensor([0,1,1,1])
    items = [dict(gold=int(y), select_pairs=[]) for y in target]
    cfg = dict(member_share=.5, pair_shares=dict(positive=.7,negative=.15,boundary=.15),
               beta=1, step_limit=1, minimum_edges=4)
    v,_ = objective(z0.expand(4,-1),items,2,cfg)
    impl = torch.autograd.grad(v.mean(),z0)[0] / (.5/2)
    if not torch.allclose(impl,torch.tensor([.005026536,-.005026536]),atol=2e-7,rtol=0):
        raise ValueError('member-only counterexample differs from implementation')
    return dict(at_true_posterior=dict(eta=[.25,.75],gradient_per_unit_mass=impl.tolist()),
                manifest_sha256=manifest_sha,width=k,rows=n,formula_max_error=discrepancy,strata=out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('manifest_sha')
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(measure(args.root,args.manifest_sha),indent=2)+'\n')
