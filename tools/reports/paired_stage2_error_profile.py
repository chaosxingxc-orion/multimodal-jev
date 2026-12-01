"""Compare two Stage2 endpoints against their common parent on sealed fixed panels (CPU)."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor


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
    panel = f"inference/{dataset}/panel.json"
    if panel in files:
        ids = sealed(panel)["candidate_ids"]
    else:
        panels = sealed(f"inference/{dataset}/panels.json")
        layouts = {tuple(q["id"] for q in v["questions"]) for v in panels.values()}
        if len(layouts) != 1:
            raise ValueError("variable candidate order is unsupported")
        ids = list(layouts.pop())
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
        def key(value):
            return sha256(json.dumps([value], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        if key(plan["plan"]) != plan["sha256"]:
            raise ValueError("plan content mismatch")
        jobs = [b for b in plan["plan"]["blocks"] if (b["dataset"], b["arm"]) == (dataset, arm)]
        def fetch(b):
            block = read(blocks / (b["key"] + ".json"))
            obj = block["products"]["prob"]
            if (block["sha256"] != key(block["products"]) or block["plan_sha256"] != plan["sha256"] or block["block"] != b["key"]
                    or [r["id"] for r in obj["records"]] != b["ids"]):
                raise ValueError("block identity mismatch")
            return obj
        with ThreadPoolExecutor(max_workers=spec["io_workers"]) as pool:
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



def summarize(ds, runs, a, b):
    arms = {}
    roster = None
    for key, root, arm in runs:
        labels, truth, metrics, p, seal = arm_data(root, ds, arm)
        identity = (labels, truth, seal)
        if roster is not None and identity != roster:
            raise ValueError("unpaired evaluation populations")
        roster = identity
        y = np.array([labels.index(t["gold"]) for t in truth])
        row = np.arange(len(y))
        win = p.argmax(1)
        ok = win == y
        g = p[row, y]
        h = np.where(np.arange(p.shape[1]) == y[:, None], -np.inf, p).max(1)
        rank = (p > g[:, None]).sum(1) + ((p == g[:, None]) & (np.arange(p.shape[1]) < y[:, None])).sum(1) + 1
        calibrated = 1/(1+np.exp(-np.clip(a*(np.log(p.clip(1e-15,1))-np.log((1-p).clip(1e-15,1)))+b,-700,700)))
        indicator = np.arange(p.shape[1]) == y[:, None]
        f1 = np.array([2*np.sum(ok & (y==j))/(np.sum(y==j)+np.sum(win==j)) for j in range(len(labels))])
        checks = [(ok.mean(),metrics["top1_accuracy"]), ((g-h).mean(),metrics["mean_gold_minus_strongest_wrong"]), (((p-indicator)**2).mean(),metrics["candidate_brier"])]
        if "top1_macro_f1" in metrics:
            checks.append((f1.mean(),metrics["top1_macro_f1"]))
        if not all(np.isclose(x,z,atol=1e-9,rtol=0) for x,z in checks):
            raise ValueError((ds, key, checks))
        high = calibrated > .9
        arms[key] = (win,ok,g,h,rank,dict(policy=metrics['policy_id'],n=len(y),correct=int(ok.sum()),wrong=int((~ok).sum()),wrong_rank2=int(sum((~ok)&(rank==2))),wrong_rank3=int(sum((~ok)&(rank==3))),wrong_rank4plus=int(sum((~ok)&(rank>=4))),wrong_tied_top=int(sum((~ok)&(g==h))),raw_top1_mean=float(p.max(axis=1).mean()),raw_margin=float((g-h).mean()),raw_brier=float(((p-indicator)**2).mean()),postmap_brier=float(((calibrated-indicator)**2).mean()),postmap_positive_brier=float(((1-calibrated[indicator])**2).mean()),postmap_negative_brier=float((calibrated[~indicator]**2).mean()),postmap_high_pairs=int(high.sum()),postmap_high_true=int((high&indicator).sum()),classes={label:dict(n=int(sum(y==j)),pred=int(sum(win==j)),hits=int(sum(ok&(y==j))),auc=(float(member_auc(p[:,j],y==j)) if 0 < sum(y==j) < len(y) else None)) for j,label in enumerate(labels)}))
    s,u,v=list(arms.values())
    out=dict(arms={k:item[-1] for k,item in arms.items()},comparisons={}, both_wrong=int(sum(~u[1]&~v[1])), all_wrong=int(sum(~u[1]&~v[1]&~s[1])),parent_errors_fixed_by_both=int(sum(~s[1]&u[1]&v[1])),parent_correct_lost_by_both=int(sum(s[1]&~u[1]&~v[1])))
    for k,l in [('S','A'),('S','B'),('A','B')]:
        x,z=arms[k],arms[l]
        lost=x[1]&~z[1]; fixed=~x[1]&z[1]
        out['comparisons'][k+l]=dict(fixed=int(sum(fixed)),lost=int(sum(lost)),lost_gold_down=int(sum(lost&(z[2]<x[2]))),lost_wrong_up=int(sum(lost&(z[3]>x[3]))),lost_wrong_up_gold_not_down=int(sum(lost&(z[3]>x[3])&(z[2]>=x[2]))),lost_tie=int(sum(lost&(z[2]==z[3]))),top_lost_pairs=Counter(labels[i]+' -> '+labels[j] for i,j in zip(y[lost],z[0][lost])).most_common(6))
    if ds.startswith("SLURP"):
        groups = defaultdict(list)
        for i,t in enumerate(truth):
            groups[t["group"], t["gold"]].append(i)
        for name, mask in (("all_three_wrong", ~s[1]&~u[1]&~v[1]), ("A_regressed", s[1]&~u[1]), ("B_regressed", s[1]&~v[1])):
            counts = Counter()
            correct = u[1] if name=="A_regressed" else v[1] if name=="B_regressed" else u[1]|v[1]|s[1]
            for i in np.flatnonzero(mask):
                t = truth[i]
                peers = [j for j in groups[t["group"], t["gold"]] if truth[j]["audio_sha256"] != t["audio_sha256"]]
                counts["correct_peer" if correct[peers].any() else "all_peers_wrong" if peers else "no_peer"] += 1
            out.setdefault("peers", {})[name] = dict(counts)
    return out


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original',type=Path)
    parser.add_argument('cal',type=Path)
    parser.add_argument('config',type=Path)
    parser.add_argument('datasets',nargs='+')
    args=parser.parse_args()
    q=json.loads(args.config.read_text())['frozen_probability']
    runs=[('S',args.original,'stage1'),('A',args.original,'tpo'),('B',args.cal,'tpo')]
    print(json.dumps({ds:summarize(ds,runs,q['a'],q['b']) for ds in args.datasets},indent=2,allow_nan=False))
