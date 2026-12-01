"""Compare native candidate rankings from two or more sealed evaluation runs (CPU only)."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def read(path, digest=None):
    raw = path.read_bytes()
    if digest and sha256(raw).hexdigest() != digest:
        raise ValueError(f"hash mismatch: {path}")
    return json.loads(raw)


def arm_data(root, dataset, arm):
    spec = read(root / "entry/score.json")["macros"]["NATIVE_SEAL_CONTAINER_CONFIG"]
    seal = spec["endpoints"][dataset]["cache"]["seal"]
    base = Path(seal["root"])
    files = read(base / "MANIFEST.json", seal["sha256"])["files"]
    def sealed(rel):
        return read(base / rel, files[rel])
    ids = sealed(f"inference/{dataset}/panel.json")["candidate_ids"]
    truth = sealed(f"scoring/{dataset}/targets.json")
    metrics = read(root / "metrics.json")["datasets"][dataset]["arms"][arm]
    lookup = {}
    def accept(obj):
        if obj["policy_id"] != metrics["policy_id"]:
            raise ValueError("policy mismatch")
        for row in obj["records"]:
            if row["id"] in lookup:
                raise ValueError("duplicate recording")
            lookup[row["id"]] = row["prob"]
    if "queue" in spec:
        blocks = root / "sample-blocks"
        plan = read(blocks / "plan.json")
        jobs = [b for b in plan["plan"]["blocks"] if (b["dataset"], b["arm"]) == (dataset, arm)]
        def fetch(b):
            block = read(blocks / (b["key"] + ".json"))
            obj = block["products"]["prob"]
            if (block["plan_sha256"] != plan["sha256"] or block["block"] != b["key"]
                    or [r["id"] for r in obj["records"]] != b["ids"]):
                raise ValueError("block identity mismatch")
            return obj
        with ThreadPoolExecutor(max_workers=4) as pool:
            for obj in pool.map(fetch, jobs):
                accept(obj)
    else:
        for shard in spec["shards"][dataset]:
            accept(read(root / Path(shard).name / (arm + ".json")))
    keys = [t["id"] for t in truth]
    if len(keys) != len(set(keys)) or set(keys) != set(lookup) or len(keys) != metrics["queries"]:
        raise ValueError("population mismatch")
    probs = np.asarray([lookup[k] for k in keys])
    if probs.shape != (len(keys), len(ids)) or not np.all((0 <= probs) & (probs <= 1)):
        raise ValueError("invalid candidate scores")
    return ids, truth, metrics, probs, seal["sha256"]


def member_auc(scores, positive):
    """Probability a positive recording outranks a negative for the same card, ties half."""
    negatives = np.sort(scores[~positive])
    positives = scores[positive]
    lower = negatives.searchsorted(positives, side="left")
    upper = negatives.searchsorted(positives, side="right")
    return float((lower + upper).mean() / (2 * len(negatives)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    p.add_argument("--endpoint", nargs=3, metavar=("NAME", "RUN", "ARM"), action="append", required=True)
    args = p.parse_args()
    report = {"dataset": args.dataset, "arms": {}, "comparisons": {}}
    endpoints = {}
    roster = None
    for name, run, arm in args.endpoint:
        ids, truth, metrics, prob, seal = arm_data(Path(run), args.dataset, arm)
        if roster is not None and roster != (ids, truth, seal):
            raise ValueError("unpaired rosters, labels or seals")
        roster = ids, truth, seal
        y = np.array([ids.index(t["gold"]) for t in truth])
        locale = np.array([t["group"] for t in truth])
        win = prob.argmax(1)
        ok = win == y
        gold = prob[np.arange(len(y)), y]
        mask = np.arange(len(ids)) != y[:, None]
        hard = np.where(mask, prob, -np.inf).max(1)
        f1 = [float(2 * np.sum(ok & (y == j)) / (np.sum(y == j) + np.sum(win == j))) for j in range(len(ids))]
        if not np.allclose([ok.mean(), np.mean(f1), (gold-hard).mean()], [metrics[k] for k in
                           ("top1_accuracy", "top1_macro_f1", "mean_gold_minus_strongest_wrong")], atol=1e-9, rtol=0):
            raise ValueError("official score mismatch")
        if name in endpoints:
            raise ValueError("duplicate endpoint")
        endpoints[name] = (ok, win, gold, hard, f1)
        report["seal"] = seal
        report["arms"][name] = dict(policy_id=metrics["policy_id"], run=Path(run).name, arm=arm, n=len(y),
            accuracy=ok.mean(), macro_f1=np.mean(f1), mean_gold=gold.mean(), mean_negative=prob[mask].mean(),
            mean_hardest_wrong=hard.mean(), mean_margin=(gold-hard).mean(), classes={
                k:dict(n=int(sum(y==j)), predicted=int(sum(win==j)), correct=int(sum(ok & (y==j))), f1=f1[j],
                       within_card_auc=member_auc(prob[:, j], y == j))
                for j,k in enumerate(ids)})
    for i, (name, (a, aw, ag, ah, af)) in enumerate(endpoints.items()):
        for dest in list(endpoints)[i+1:]:
            b, bw, bg, bh, bf = endpoints[dest]
            lost = a & ~b
            fixed = ~a & b
            counts = Counter((ids[u], ids[v]) for u,v in zip(y[lost], bw[lost]))
            report["comparisons"][f"{name}->{dest}"] = dict(lost=int(lost.sum()), fixed=int(fixed.sum()),
                lost_gold_down=int(sum(lost & (bg<ag))), lost_highest_wrong_up=int(sum(lost & (bh>ah))),
                lost_wrong_up_gold_not_down=int(sum(lost & (bh>ah) & (bg>=ag))),
                top_new_errors=[[g,w,n] for (g,w), n in counts.most_common(8)],
                class_f1_delta={k:bf[j]-af[j] for j,k in enumerate(ids)},
                locale_net_correct={g:int(fixed[locale==g].sum()-lost[locale==g].sum()) for g in sorted(set(locale))})
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
