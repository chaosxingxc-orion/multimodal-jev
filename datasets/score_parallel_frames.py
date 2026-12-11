"""Independent parallel membership and a final frame judge that may override either branch."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from harness import REFERENCE_THRESHOLD, evidence_for_menu
from resources import compact, records
from slurp_parallel_frames import BRANCHES, CONDITIONS, blind, controlled_inputs


def validate_scores(menu, scores):
    if not menu and scores == {}:
        return {}
    return evidence_for_menu([x["id"] for x in menu], scores, "membership")


def branch_scores(public, score_atom):
    """Both branches depend only on the audio and the single supplied atom."""
    result = {}
    for kind in BRANCHES:
        pool = public["branches"][kind]
        raw = {x["id"]: score_atom(dict(audio=public["audio"], kind=kind, candidate=x["candidate"]))
               for x in pool}
        result[kind] = validate_scores(pool, raw)
    return result


def upstream_state(public, scores):
    if set(scores) != set(BRANCHES):
        raise ValueError("Expected scores from both parallel branches")
    state = {}
    for kind in BRANCHES:
        pool = public["branches"][kind]
        probs = validate_scores(pool, scores[kind])
        state[kind] = sorted([dict(candidate=x["candidate"], p=probs[x["id"]],
                                   accepted=probs[x["id"]] >= REFERENCE_THRESHOLD) for x in pool],
                             key=lambda item: compact(item["candidate"]))
    return state


def final_packet(public, state, item):
    return dict(audio=public["audio"], upstream=state, candidate=item["frame"])


def training_items(row, condition="assigned"):
    """Stream the same eleven IDs with a chosen proof context. No reference labels in packets."""
    if row["split"] != "train" or condition == "absent_binding":
        raise ValueError("Use a TRAIN condition that preserves the fixed eleven frames")
    public, scores = supplied(row, condition)
    state = upstream_state(public, scores)
    labels = {x["id"]: x["label"] for x in row["frames"]}
    for item in public["frames"]:
        yield item["id"], final_packet(public, state, item), labels[item["id"]]


def supplied(row, condition):
    if condition == "assigned":
        return blind(row), row["upstream_case"]["branches"]
    return controlled_inputs(row, condition)


def delivery_reward(accepted_ids, correct_id):
    return int(set(accepted_ids) == {correct_id})


def summarize_row(row, public, state, final):
    probs = validate_scores(public["frames"], final)
    accepted = {k for k, p in probs.items() if p >= REFERENCE_THRESHOLD}
    right, = [x["id"] for x in row["frames"] if x["label"]]
    lookup = {x["id"]: x for x in row["frames"]}
    ref = row["reference"]
    active_intents = {x["candidate"] for x in state["intent"] if x["accepted"]}
    active_slots = {tuple(x["candidate"]) for x in state["slot"] if x["accepted"]}
    wrong_i = active_intents != {ref["intent"]}
    wrong_s = active_slots != {tuple(x) for x in ref["slots"]}
    local = {}
    for kind in BRANCHES:
        reference = {x["id"]: x["label"] for x in row["branches"][kind]}
        by_value = {compact(x["candidate"]): x["id"] for x in public["branches"][kind]}
        tally = Counter()
        for item in state[kind]:
            y = reference[by_value[compact(item["candidate"])]]
            tally[f"n{y}"] += 1
            tally[f"accepted{y}"] += int(item["accepted"])
            tally["sq_error"] += (item["p"]-y)**2
        local[kind] = tally
    wrongs = defaultdict(list)
    endorsed_errors = []
    for k, p in probs.items():
        if k != right:
            item = lookup[k]
            wrongs[item["kind"]].append(p)
            f = item["frame"]
            if f["intent"] in active_intents and {tuple(s) for s in f["slots"]} == active_slots:
                endorsed_errors.append(p)
    return dict(intent=ref["intent"], exact=delivery_reward(accepted, right), reachable=right in probs,
                hit=right in accepted, empty=not accepted, dirty=wrong_i or wrong_s,
                wrong_intent=wrong_i, wrong_slots=wrong_s, positive_p=probs.get(right), wrongs=wrongs,
                endorsed_errors=endorsed_errors, local=local)


def aggregate(results):
    if not results:
        raise ValueError("Empty evaluation set")
    def avg(values):
        return mean(values) if values else None
    by_intent, per_kind = defaultdict(list), defaultdict(list)
    positive = []
    for r in results:
        by_intent[r["intent"]].append(r["exact"])
        if r["reachable"]:
            positive.append(r["positive_p"])
        for k, ps in r["wrongs"].items():
            per_kind[k].extend(ps)
    dirty = [r for r in results if r["dirty"]]
    clean = [r for r in results if not r["dirty"]]
    negative = [p for ps in per_kind.values() for p in ps]
    endorsed = [p for r in results for p in r["endorsed_errors"]]
    groups = {}
    for name, flags in {"intent_only": (True, False), "slots_only": (False, True),
                        "both": (True, True)}.items():
        selected = [r for r in dirty if (r["wrong_intent"], r["wrong_slots"]) == flags]
        groups[name] = dict(requests=len(selected), recovered=avg([r["exact"] for r in selected]))
    branches = {}
    for kind in BRANCHES:
        tally = Counter()
        for r in results:
            tally.update(r["local"][kind])
        n0, n1 = tally["n0"], tally["n1"]
        branches[kind] = dict(positives=n1, negatives=n0, recall=tally["accepted1"]/n1 if n1 else None,
                              false_accept_rate=tally["accepted0"]/n0 if n0 else None,
                              brier=tally["sq_error"]/(n0+n1) if n0+n1 else None)
    return dict(requests=len(results), reachable=sum(r["reachable"] for r in results),
                select_exact=mean(r["exact"] for r in results),
                macro_intent_exact=mean(mean(v) for v in by_intent.values()),
                positive_recall=mean(r["hit"] for r in results),
                none_selected=mean(r["empty"] for r in results),
                erroneous_upstream=len(dirty), correct_upstream=len(clean),
                recovered_given_error=avg([r["exact"] for r in dirty]),
                damaged_given_clean=avg([not r["exact"] for r in clean]),
                branches=branches, upstream_error_groups=groups, endorsed_wrong_frames=len(endorsed),
                endorsed_wrong_rejection=avg([p < REFERENCE_THRESHOLD for p in endorsed]),
                mean_positive_p=avg(positive), mean_negative_p=avg(negative),
                negative_accept_rate=avg([p >= REFERENCE_THRESHOLD for p in negative]),
                brier=avg([(1-p)**2 for p in positive] + [p**2 for p in negative]),
                negative_by_kind={k: dict(count=len(ps), mean_p=mean(ps),
                                    accept_rate=mean(p >= REFERENCE_THRESHOLD for p in ps))
                                  for k, ps in per_kind.items()})


def evaluate(rows, score_atom, score_frame, condition="predicted"):
    results = []
    for row in rows:
        if condition == "predicted":
            public = blind(row)
            scores = branch_scores(public, score_atom)
        else:
            public, scores = supplied(row, condition)
        state = upstream_state(public, scores)
        final = {x["id"]: score_frame(final_packet(public, state, x)) for x in public["frames"]}
        results.append(summarize_row(row, public, state, final))
    return aggregate(results)


def score_file(rows, logs, condition):
    index = {}
    for pred in logs:
        if pred["id"] in index or pred["condition"] != condition:
            raise ValueError("Duplicate prediction or wrong evaluation condition")
        index[pred["id"]] = pred
    results = []
    for row in rows:
        pred = index.pop(row["id"])
        if condition == "predicted":
            public, scores = blind(row), pred["branches"]
        else:
            public, scores = supplied(row, condition)
            if pred["branches"] != scores:
                raise ValueError("Logged upstream probabilities differ from the controlled condition")
        results.append(summarize_row(row, public, upstream_state(public, scores), pred["final"]))
    if index:
        raise ValueError("Predictions outside the reference population")
    return aggregate(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--condition", choices=("predicted", "assigned", *CONDITIONS), default="predicted")
    args = parser.parse_args()
    print(json.dumps(score_file(records(args.manifest), records(args.predictions), args.condition), indent=2))
