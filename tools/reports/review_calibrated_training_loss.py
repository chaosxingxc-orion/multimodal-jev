"""Compare a pre-update calibrated TPO loss to its frozen parent on the very same recordings."""
import argparse
import hashlib
import json
import math
from statistics import median
from pathlib import Path

import torch

from multimodal_jev.context_tpo_probability_gap import probability_gap, verify_gap_update
from multimodal_jev.context_tpo_rewards import projection
from multimodal_jev.frozen_probability import reference_logits, transform


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"identity mismatch: {path.name}")
    return path


def read(path):
    return json.loads(path.read_bytes())


def audit(root, logs):
    entry = root / "package/entry"
    receipt_path = root / "ops/tpo-collected.json"
    receipt = read(receipt_path)
    if not (receipt["passed"] is True and receipt["arm"] == "tpo" and receipt["window"] == "formal"):
        raise ValueError("missing collected formal endpoint")
    bind = receipt["binding"]
    schedule = read(checked(entry / "optimizer-buckets.json", bind["optimizer_sha"]))
    data = entry / "targets"
    manifest = read(checked(data / "MANIFEST.json", bind["target_sha"]))
    if schedule["target_sha"] != bind["target_sha"] or schedule["epochs"] != 1:
        raise ValueError("expected one pass over fixed targets")

    def source(name):
        return checked(data / name, manifest["files"][name])

    def tensor(name):
        return torch.load(source(name), weights_only=True, map_location="cpu")

    rows = read(source("rows.json"))
    ordered = sorted(rows.values(), key=lambda r: r["index"])
    scale = manifest["frozen_probability"]
    scores = reference_logits(tensor("reference.pt"), scale).float()
    targets, = tensor("targets.pt").unbind(0)
    calibrated, = tensor("probability-targets.pt").unbind(0)
    if (scores.shape != targets.shape or scores.shape != calibrated.shape
            or scores.shape != (len(rows), len(manifest["candidate_ids"]))
            or [r["index"] for r in ordered] != list(range(len(rows)))):
        raise ValueError("scores and target roster differ")
    gold = torch.tensor([r["gold"] for r in ordered])
    rival = scores.scatter(1, gold[:, None], -torch.inf).argmax(1)
    qlogit = transform(scores, scale)
    hinge, _, _ = probability_gap(qlogit, calibrated, gold, rival, torch.ones_like(gold, dtype=torch.bool),
                                  manifest["probability_gap"])
    base = {"rank_kl": projection(scores, targets), "calibrated_kl": projection(qlogit, calibrated),
            "probability_gap": hinge}
    base["tpo_loss"] = (scale["rank_weight"] * base["rank_kl"]
                        + scale["probability_weight"] * base["calibrated_kl"] + hinge)
    batch = schedule["updates"]
    counts = [b["real"] for b in batch]
    paths = sorted(logs.glob("update-*.json"))
    if len(batch) != receipt["updates"] or len(paths) != len(batch):
        raise ValueError("incomplete run")
    seen = set()
    records = []
    digest = hashlib.sha256()
    for step, (b, path) in enumerate(zip(batch, paths, strict=True), 1):
        if path.name != f"update-{step:04d}.json":
            raise ValueError("missing step")
        digest.update(bytes.fromhex(sha(path)))
        u = read(path)
        verify_gap_update(u, step, counts)
        if (u["optimizer_sha"] != bind["optimizer_sha"] or b["index"] != step-1 or u["epoch"] != b["epoch"] or b["epoch"] != 0
                or any(u["bucket"][k] != b[k] for k in u["bucket"])
                or any(s["weight"] != int(not s["padding"]) for s in b["slots"])):
            raise ValueError("update binding, weights, or order differs")
        ids = [s["id"] for s in b["slots"] if not s["padding"]]
        if len(ids) != len(set(ids)) or seen.intersection(ids) or len(ids) != u["real"]:
            raise ValueError("invalid exposure")
        seen.update(ids)
        ix = [rows[k]["index"] for k in ids]
        prior = {k: float(val[ix].double().mean()) for k, val in base.items()}
        actual = {k: u["metrics"]["jev/" + k] for k in base}
        if not math.isclose(actual["tpo_loss"], scale["rank_weight"] * actual["rank_kl"]
                            + scale["probability_weight"] * actual["calibrated_kl"] + actual["probability_gap"],
                            rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("formal component losses do not add up")
        records.append((len(ids), prior, actual))
    if seen != rows.keys() or len(seen) != receipt["real_exposures"]:
        raise ValueError("exposure mismatch")
    _, start, live = records[0]
    parity = max(abs(start[k] - live[k]) for k in base)
    if parity > 1e-6:
        raise ValueError(f"first batch has different scale or policy ({parity})")
    stats = {}
    for k in base:
        stats[k] = {name: sum(v[idx][k]*v[0] for v in records)/len(seen)
                    for idx, name in [(1, "frozen_parent"), (2, "actor_pre_update")]}
    # A high early loss can dominate an exposure-weighted mean. Give separate
    # evidence about the typical batch and the final part of the same pass.
    pairs = [(v[1]["tpo_loss"], v[2]["tpo_loss"]) for v in records[1:]]
    if not pairs or any(p <= 0 for p, _ in pairs):
        raise ValueError("cannot normalize a batch by its parent loss")
    tail = records[len(records)*3//4:]
    diagnostic = dict(comparison="step 2 onward; batch counts are not recording counts",
                      batches=len(pairs), lower_than_parent=sum(t<p for p,t in pairs),
                      median_ratio_to_parent=median(t/p for p,t in pairs),
                      last_quarter_from_step=len(records)-len(tail)+1,
                      last_quarter_recordings=sum(v[0] for v in tail),
                      last_quarter={key:sum(v[0]*v[ix]["tpo_loss"] for v in tail)/sum(v[0] for v in tail)
                                    for ix,key in ((1,"frozen_parent"),(2,"actor_pre_update"))})
    return dict(parent=manifest["source_policy"], endpoint=receipt["endpoint"], updates=len(records),
                recordings=len(seen), optimizer_sha256=bind["optimizer_sha"], target_sha256=bind["target_sha"],
                receipt_sha256=sha(receipt_path), ordered_update_sha256_list_hash=digest.hexdigest(),
                first_update_max_abs=parity, exposure_weighted_mean=stats, batch_diagnostic=diagnostic,
                scope="Loss on each batch before its update versus the parent on that same batch; not final model loss.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("update_dir", type=Path)
    p.add_argument("--cpu-threads", type=int, required=True)
    args = p.parse_args()
    torch.set_num_threads(args.cpu_threads)
    print(json.dumps(audit(args.archive, args.update_dir), indent=2, allow_nan=False))
