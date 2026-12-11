"""Independent parallel membership and a final frame judge that may override either branch."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from harness import REFERENCE_THRESHOLD, evidence_for_menu
from resources import compact, records
from slurp_parallel_frames import BRANCHES, CONDITIONS, blind, controlled_inputs, supports_condition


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
    """Yield each offered TRAIN candidate, its blind packet and its membership label."""
    if row["split"] != "train":
        raise ValueError("Training items require an official TRAIN recording")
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


def decision_reward(accepted_ids, offered_ids, correct_id):
    offered = set(offered_ids)
    chosen = set(accepted_ids)
    if not chosen <= offered:
        raise ValueError("The decision must select from the offered candidates")
    return int(chosen == ({correct_id} & offered))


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
                decision_exact=decision_reward(accepted, probs, right),
                hit=right in accepted, empty=not accepted, dirty=wrong_i or wrong_s,
                wrong_intent=wrong_i, wrong_slots=wrong_s, positive_p=probs.get(right), wrongs=wrongs,
                endorsed_errors=endorsed_errors, local=local)


def aggregate(results, population=None):
    population = len(results) if population is None else population
    if not results:
        if not population:
            raise ValueError("Empty evaluation set")
        return dict(population=population, requests=0, applicable=0, decision_set_exact=None,
                    decision_macro_intent_exact=None, select_exact=None, delivery_exact=None,
                    reachable=0, delivery_given_available=None, unavailable_requests=0,
                    requests_with_foils=0, decision_exact_with_foils=None,
                    correct_abstention_given_unavailable=None)
    def avg(values):
        return mean(values) if values else None
    by_intent, per_kind = defaultdict(list), defaultdict(list)
    positive = []
    for r in results:
        by_intent[r["intent"]].append(r)
        if r["reachable"]:
            positive.append(r["positive_p"])
        for k, ps in r["wrongs"].items():
            per_kind[k].extend(ps)
    dirty = [r for r in results if r["dirty"]]
    clean = [r for r in results if not r["dirty"]]
    unavailable = [r for r in results if not r["reachable"]]
    foils_present = [r for r in results if any(r["wrongs"].values())]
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
    return dict(population=population, applicable=len(results), requests=len(results),
                reachable=sum(r["reachable"] for r in results), unavailable_requests=len(unavailable),
                decision_set_exact=mean(r["decision_exact"] for r in results),
                decision_macro_intent_exact=mean(mean(r["decision_exact"] for r in group)
                                                 for group in by_intent.values()),
                delivery_exact=mean(r["exact"] for r in results),
                delivery_given_available=avg([r["exact"] for r in results if r["reachable"]]),
                correct_abstention_given_unavailable=avg([r["empty"] for r in unavailable]),
                requests_with_foils=len(foils_present),
                decision_exact_with_foils=avg([r["decision_exact"] for r in foils_present]),
                select_exact=mean(r["exact"] for r in results),
                macro_intent_exact=mean(mean(r["exact"] for r in group) for group in by_intent.values()),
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
                                    accept_rate=mean(p >= REFERENCE_THRESHOLD for p in ps),
                                    reject_rate=mean(p < REFERENCE_THRESHOLD for p in ps))
                                  for k, ps in per_kind.items()})


def evaluate(rows, score_atom, score_frame, condition="predicted"):
    results = []
    population = 0
    for row in rows:
        population += 1
        if not supports_condition(row, condition):
            continue
        if condition == "predicted":
            public = blind(row)
            scores = branch_scores(public, score_atom)
        else:
            public, scores = supplied(row, condition)
        state = upstream_state(public, scores)
        final = {x["id"]: score_frame(final_packet(public, state, x)) for x in public["frames"]}
        results.append(summarize_row(row, public, state, final))
    return aggregate(results, population)


def index_predictions(logs, condition):
    index = {}
    for pred in logs:
        if pred["id"] in index or pred["condition"] != condition:
            raise ValueError("Duplicate prediction or wrong evaluation condition")
        index[pred["id"]] = pred
    return index


def logged_result(row, index, condition):
    if row["id"] not in index:
        raise ValueError("Missing prediction for " + row["id"])
    pred = index.pop(row["id"])
    if condition == "predicted":
        public, scores = blind(row), pred["branches"]
    else:
        public, scores = supplied(row, condition)
        if pred["branches"] != scores:
            raise ValueError("Logged upstream probabilities differ from the controlled condition")
    return summarize_row(row, public, upstream_state(public, scores), pred["final"])


def score_file(rows, logs, condition):
    index = index_predictions(logs, condition)
    results = []
    population = 0
    for row in rows:
        population += 1
        if not supports_condition(row, condition):
            continue
        results.append(logged_result(row, index, condition))
    if index:
        raise ValueError("Predictions outside the reference population")
    return aggregate(results, population)


def score_omission_pairs(rows, full_logs, masked_logs):
    full = index_predictions(full_logs, "missed_binding")
    masked = index_predictions(masked_logs, "absent_binding")
    population = 0
    outcomes = Counter()
    for row in rows:
        population += 1
        if not supports_condition(row, "absent_binding"):
            continue
        if "paired_omission_id" not in row:
            raise ValueError("This release does not identify a shared omission across conditions")
        retained = logged_result(row, full, "missed_binding")["decision_exact"]
        withdrawn = logged_result(row, masked, "absent_binding")["decision_exact"]
        outcomes[retained, withdrawn] += 1
    if full or masked:
        raise ValueError("Predictions outside the paired omission population")
    n = sum(outcomes.values())
    return dict(population=population, paired_requests=n, both_correct=outcomes[1, 1],
                retained_only_correct=outcomes[1, 0], withdrawn_only_correct=outcomes[0, 1],
                neither_correct=outcomes[0, 0], paired_decision_exact=outcomes[1, 1]/n if n else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--condition", choices=("predicted", "assigned", *CONDITIONS), default="predicted")
    parser.add_argument("--paired-absent", type=Path, help="Pair missed_binding predictions with absent_binding logs")
    args = parser.parse_args()
    if args.paired_absent:
        if args.condition != "missed_binding":
            parser.error("--paired-absent requires --condition missed_binding")
        result = score_omission_pairs(records(args.manifest), records(args.predictions), records(args.paired_absent))
    else:
        result = score_file(records(args.manifest), records(args.predictions), args.condition)
    print(json.dumps(result, indent=2))
