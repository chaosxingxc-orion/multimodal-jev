"""CPU audit of a minimum-change multiclass logit-margin reward on frozen TRAIN targets."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def repair(logits, gold, margin):
    """Euclidean projection onto gold >= each other logit + margin."""
    g = gold[:, None]
    wrong = logits.scatter(1, g, -torch.inf)
    # h = projected gold - margin; sort to solve the active-set equation exactly.
    sorted_wrong = wrong.sort(dim=1, descending=True).values[:, :-1]
    k = torch.arange(1, logits.shape[1], dtype=logits.dtype)
    h0 = logits.gather(1, g) - margin
    h = torch.maximum(h0, ((h0 + sorted_wrong.cumsum(1))/(1+k)).amax(1, keepdim=True))
    multipliers = (wrong-h).clamp_min(0)
    out = (logits-multipliers).scatter(1, g, logits.gather(1,g)+multipliers.sum(1,keepdim=True))
    return out, multipliers


def kl(t, p):
    return t*(t.log()-p.log()) + (1-t)*(torch.log1p(-t)-torch.log1p(-p))


def certificate(target, gold, reference):
    # Actual projection uses FP32 targets/sigmoid; compute the theoretical distances in FP64.
    t = target.float().sigmoid().double()
    if not ((t>0)&(t<1)).all():
        raise ValueError("saturated training target: logit uniqueness certificate fails")
    g = gold[:,None]
    w = t.scatter(1,g,-torch.inf)
    u, idx = w.max(1)
    v = t.gather(1,g)[:,0]
    if not (v>u).all():
        raise ValueError("serialized target lost strict rank")
    midpoint = (v+u)/2
    floor = (kl(v,midpoint)+kl(u,midpoint))/t.shape[1]
    # Construct the closest wrong-or-tied actor: ties gold and strongest rival.
    tied = t.scatter(1,g,midpoint[:,None]).scatter(1,idx[:,None],midpoint[:,None])
    tight_residual = float((kl(t,tied).mean(1)-floor).abs().max())
    loss = kl(t,reference).mean(1)
    certified = loss<floor
    wrong = reference.gather(1,g)[:,0] <= reference.scatter(1,g,-torch.inf).amax(1)
    if not (floor>0).all() or (certified & wrong).any() or tight_residual>1e-12:
        raise ValueError("rank loss certificate failed")
    return dict(minimum=float(floor.min()),median=float(floor.median()),maximum=float(floor.max()),
                target_probability_gap_min=float((v-u).min()),reference_certified=int(certified.sum()),
                reference_wrong_or_tied_certified=int((wrong & certified).sum()),tie_witness_residual=tight_residual)


def audit(root, pin, fraction):
    def checked(name, sha):
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"frozen input mismatch: {name}")
        return path
    manifest = json.loads(checked("MANIFEST.json",pin).read_bytes())
    files = manifest["files"]
    def tensor(name):
        return torch.load(checked(name,files[name]), map_location="cpu", weights_only=True).double()
    records = sorted(json.loads(checked("rows.json",files["rows.json"]).read_bytes()).values(),
                     key=lambda r:r["index"])
    if [r["index"] for r in records] != list(range(len(records))):
        raise ValueError("noncontiguous TRAIN rows")
    ref = tensor("reference.pt")
    targets = tensor("targets.pt")
    if targets.shape != (1,*ref.shape) or ref.size(0)!=len(records) or not ((ref>0)&(ref<1)).all():
        raise ValueError("unexpected reference or target geometry")
    z = ref.logit()
    base = targets[0]
    g = torch.tensor([r['gold'] for r in records])
    def gap(x):
        return x.gather(1,g[:,None])[:,0]-x.scatter(1,g[:,None],-torch.inf).amax(1)
    strata = [r['stratum'] for r in records]
    replay = torch.tensor([s=='replay' for s in strata])
    margin = float(torch.quantile(gap(z)[replay],fraction))
    if not margin>0:
        raise ValueError("no positive reference margin; do not run")
    target, lam = repair(base,g,margin)
    delta = target-base
    active = lam.amax(1)>0
    wrong_delta = delta.scatter(1,g[:,None],0)
    gdelta = delta.gather(1,g[:,None])[:,0]
    m = gap(target)
    # Feasibility, complementary slackness, stationarity and common-shift equivariance.
    slack = (target.gather(1,g[:,None])-target-margin).scatter(1,g[:,None],0)
    shifted,_ = repair(base+2,g,margin)
    checks = {
        'shortfall':float((margin-m).clamp_min(0).max()),
        'complementarity':float((lam*slack).abs().max()),
        'stationarity_gold':float((gdelta-lam.sum(1)).abs().max()),
        'stationarity_wrong':float((wrong_delta+lam).abs().max()),
        'logit_sum_drift':float(delta.sum(1).abs().max()),
        'common_shift_equivariance':float((shifted-target-2).abs().max())}
    if max(checks.values())>1e-10 or not (m>0).all() or not torch.equal(active, gap(base)<margin):
        raise ValueError(checks)
    counts={}
    for s in sorted(set(strata)):
        mask=torch.tensor([name==s for name in strata])
        counts[s]=dict(rows=int(mask.sum()),active=int((mask&active).sum()))
    return dict(manifest_sha256=pin, view_sha256=manifest['view_sha256'], classes=z.shape[1],
                rank_certificate=certificate(target,g,ref),rows=len(g),replay_quantile=fraction,raw_logit_margin=margin,source_reference_wrong=int((gap(z)<0).sum()),
                base_target_wrong_or_tie=int((gap(base)<=0).sum()),aligned_target_wrong_or_tie=int((m<=0).sum()),
                corrected_margin=int(active.sum()),unchanged=int((~active).sum()),strata=counts,
                median_active_gold_increment=float(gdelta[active].median()) if active.any() else None,
                median_active_gold_probability_increment=(float((target.sigmoid()-base.sigmoid()).gather(1,g[:,None])[:,0][active].median()) if active.any() else None),
                several_wrong_cards_decreased=int(((lam>0).sum(1)>1).sum()),
                largest_extra_gold_shift=float(gdelta.max()),extra_gold_shift_p95=float(torch.quantile(gdelta,.95)),
                worst_residual=checks)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('targets',type=Path)
    p.add_argument('manifest_sha256')
    p.add_argument('replay_quantile',type=float)
    args=p.parse_args()
    print(json.dumps(audit(args.targets,args.manifest_sha256,args.replay_quantile), indent=2,allow_nan=False))
