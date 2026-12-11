"""Score scalar probabilities for chained SLURP queries on actual or teacher prefixes."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean

from resources import records
from slurp_decision_chain import append_decision, blind, target


def replay(row, chain, predict, mode="rollout", *, sample_action=None):
    if mode not in {"rollout", "teacher"}:
        raise ValueError("Unknown replay mode")
    if sample_action is not None and (mode != "rollout" or row.get("split") != "train"):
        raise ValueError("Action sampling is only available for TRAIN rollouts")
    history, steps = [], []
    for q, teacher in zip(chain["queries"], chain["teacher_labels"], strict=True):
        y = target(row["reference"], q, history)
        if mode == "teacher" and y != teacher:
            raise ValueError("Inconsistent teacher label")
        packet = dict(audio=row["audio"], history=[dict(h) for h in history], query=q)
        p = predict(packet)
        if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Expected one finite probability between 0 and 1")
        decision = int(p >= 0.5) if sample_action is None else sample_action(p)
        if type(decision) not in (int, bool) or decision not in (0, 1):
            raise ValueError("A sampled decision must be binary")
        steps.append(dict(kind=q["kind"], y=y, p=p, decision=decision))
        append_decision(history, q, teacher if mode == "teacher" else decision)
    return steps


def chain_reward(steps):
    return int(all(s["decision"] == s["y"] for s in steps)) if steps else 0


def evaluate(rows, get_predictor, mode="rollout"):
    """get_predictor(chain_id) returns score(packet). IDs are for log routing only."""
    stages = defaultdict(Counter)
    positions = defaultdict(Counter)
    by_variant, by_intent = defaultdict(list), defaultdict(list)
    by_request, positive_delivery, negative_rejection = [], [], []
    total_chains = 0
    def tally(counter, s):
        y, p = s["y"], s["p"]
        counter[f"n{y}"] += 1
        counter[f"p{y}"] += p
        counter[f"correct{y}"] += int(s["decision"] == y)
        counter["squared_error"] += (p-y)**2
    for row in rows:
        request = []
        for chain in row["chains"]:
            steps = replay(row, chain, get_predictor(chain["id"]), mode)
            total_chains += 1
            for i, s in enumerate(steps, 1):
                tally(stages[s["kind"]], s)
                if s["kind"] == "slot":
                    tally(positions[f"Q{i}"], s)
            last = steps[-1]
            exact = chain_reward(steps)
            request.append(exact)
            by_variant[chain["variant"]].append(exact)
            if chain["teacher_labels"][-1]:
                positive_delivery.append(int(last["y"] == 1 and last["decision"] == 1))
            else:
                negative_rejection.append(int(last["decision"] == 0))
        by_request.append(mean(request))
        by_intent[row["reference"]["intent"]].append(by_request[-1])
    if not by_request:
        raise ValueError("Empty population")
    def metrics(counter):
        out = {"positives": counter["n1"], "negatives": counter["n0"]}
        for y in (1, 0):
            n = counter[f"n{y}"]
            out[f"mean_p_given_{y}"] = counter[f"p{y}"]/n if n else None
            out[f"accuracy_given_{y}"] = counter[f"correct{y}"]/n if n else None
        out["brier"] = counter["squared_error"] / (counter["n0"] + counter["n1"])
        return out
    return dict(mode=mode, requests=len(by_request), chains=total_chains, chain_exact=mean(by_request),
                macro_intent_chain_exact=mean(mean(xs) for xs in by_intent.values()),
                positive_delivery=mean(positive_delivery), negative_rejection=mean(negative_rejection),
                stages={k: metrics(v) for k, v in stages.items()},
                slot_positions={k: metrics(v) for k, v in positions.items()},
                variant_exact={k: mean(v) for k, v in by_variant.items()})


def score_file(manifest, predictions, mode):
    logged = {}
    for pred in records(predictions):
        if pred["id"] in logged or pred["mode"] != mode:
            raise ValueError("Duplicate ID or wrong scoring mode")
        logged[pred["id"]] = pred["steps"]
    def predictor(chain_id):
        if chain_id not in logged:
            raise ValueError("Missing prediction for " + chain_id)
        trace = logged.pop(chain_id)
        def score(packet):
            i = len(packet["history"])
            prefix = [h["decision"] for h in packet["history"]]
            if i >= len(trace) or trace[i]["prefix"] != prefix:
                raise ValueError("Wrong recorded prefix or incomplete trace: " + chain_id)
            if packet["query"]["kind"] == "final" and i + 1 != len(trace):
                raise ValueError("Unexpected extra predictions: " + chain_id)
            return trace[i]["p"]
        return score
    result = evaluate(records(manifest), predictor, mode)
    if logged:
        raise ValueError("Predictions outside the frozen split")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    b = sub.add_parser("blind")
    b.add_argument("manifest", type=Path)
    b.add_argument("out", type=Path)
    s = sub.add_parser("score")
    s.add_argument("manifest", type=Path)
    s.add_argument("predictions", type=Path)
    s.add_argument("--mode", choices=["rollout", "teacher"], default="rollout")
    args = p.parse_args()
    if args.action == "blind":
        if args.out.exists() or args.out.suffix != ".gz":
            p.error("Use a new .jsonl.gz output path")
        blind(records(args.manifest), args.out)
    else:
        print(json.dumps(score_file(args.manifest, args.predictions, args.mode), indent=2))
