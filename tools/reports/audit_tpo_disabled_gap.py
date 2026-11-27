"""Replay a dual-space TPO objective on its frozen TRAIN targets, using only CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import torch


def audit(root, expected_manifest):
    def verified(name, digest):
        path = root / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"content differs: {name}")
        return path

    manifest = json.loads(verified("MANIFEST.json", expected_manifest).read_bytes())
    files = manifest["files"]

    def tensor(name):
        return torch.load(verified(name, files[name]), map_location="cpu", weights_only=True)

    rows = sorted(json.loads(verified("rows.json", files["rows.json"]).read_bytes()).values(),
                  key=lambda row: row["index"])
    if [r["index"] for r in rows] != list(range(len(rows))):
        raise ValueError("incomplete roster")
    gold = torch.tensor([r["gold"] for r in rows])
    ref = tensor("reference.pt").double()
    raw, calibrated = (tensor(name) for name in ("targets.pt", "probability-targets.pt"))
    if raw.shape != (1, *ref.shape) or calibrated.shape != raw.shape:
        raise ValueError("expected one target per card and TRAIN row")
    cfg = manifest["frozen_probability"]
    reward = manifest["bidirectional_contrast"]["reward"]
    if (manifest["probability_gap"]["gate"] != "strict_target_top1" or
            cfg["reference_logit_dtype"] != "bfloat16" or not ((ref > 0) & (ref < 1)).all()):
        raise ValueError("incompatible reference or actor objective")
    z = ref.logit().to(torch.bfloat16).double()
    if (z.sigmoid()-ref).abs().max() > torch.finfo(torch.float32).eps:
        raise ValueError("reference logit reconstruction differs")
    a, b = cfg["a"], cfg["b"]
    w, v = cfg["rank_weight"], cfg["probability_weight"]

    def gap(matrix):
        wrong = matrix.scatter(1, gold[:, None], -torch.inf)
        return matrix.gather(1, gold[:, None])[:, 0] - wrong.amax(1)

    # Match the target sigmoid precision used by the deployed actor.
    t = raw[0].float().sigmoid().double()
    u = calibrated[0].float().sigmoid().double()
    off = gap(u) <= 0
    errors = gap(z) < 0
    rank_error = torch.tensor([r["stratum"] == "rank_error" for r in rows])
    if not torch.equal(errors, rank_error):
        raise ValueError("rank error stratum differs from reference")
    cap = reward["brier"] * reward["max_displacement"]
    blocked = -a * gap(z) >= 2 * cap
    if (blocked & ~off).any():
        raise ValueError("projection exceeded its mathematical bound")

    # For gated-off rows the entire actor objective is coordinate-separable.
    # Each scalar derivative is strictly increasing. Its zero is bracketed by
    # the isolated optima of the two KLs. Gate-on rows are outside this claim.
    tr, tu = t[off], u[off]
    if not (((tr > 0) & (tr < 1) & (tu > 0) & (tu < 1)).all()):
        raise ValueError("non-interior target; finite optimum not guaranteed")
    def derivative(x):
        return w * (x.sigmoid()-tr) + a*v*((a*x+b).sigmoid()-tu)
    l1, l2 = tr.logit(), (tu.logit()-b)/a
    lo, hi = torch.minimum(l1,l2), torch.maximum(l1,l2)
    for _ in range(55):
        mid = (lo+hi)/2
        larger = derivative(mid) > 0
        lo, hi = torch.where(larger,lo,mid), torch.where(larger,mid,hi)
    opt = (lo + hi)/2
    residual = float(derivative(opt).abs().max())
    if residual > 1e-10:
        raise ValueError("solver residual too large")
    yg = gold[off, None]
    opt_gap = opt.gather(1, yg)[:,0] - opt.scatter(1, yg, -torch.inf).amax(1)
    d = derivative(z[off])
    rivals = z[off].scatter(1, yg, -torch.inf).argmax(1, keepdim=True)
    initial_ascent = (d.gather(1, rivals)-d.gather(1, yg))[:,0]
    return dict(manifest_sha256=expected_manifest, train_rows=len(rows), classes=ref.shape[1],
                reference_wrong=int(errors.sum()), disabled=int(off.sum()),
                disabled_reference_wrong=int((off & errors).sum()),
                impossible_strict_flip_from_shift_bound=int(blocked.sum()),
                disabled_despite_gap_inside_bound=int((off & ~blocked).sum()),
                disabled_rank_target_strict=int((gap(t)[off]>0).sum()),
                disabled_initial_update_increases_gold_rival_gap=int((initial_ascent>0).sum()),
                disabled_combined_kl_free_optimum_wrong=int((opt_gap<0).sum()),
                disabled_combined_kl_free_optimum_tied=int((opt_gap==0).sum()),
                disabled_combined_kl_free_optimum_right=int((opt_gap>0).sum()),
                disabled_rank_target_strict_but_free_optimum_wrong=int(((gap(t)[off]>0)&(opt_gap<0)).sum()),
                derivative_max_abs=residual, a=a, b=b, max_target_shift=cap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", type=Path)
    parser.add_argument("manifest_sha256")
    args = parser.parse_args()
    print(json.dumps(audit(args.targets, args.manifest_sha256), indent=2, allow_nan=False))
