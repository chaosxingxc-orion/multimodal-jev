"""Parallel branch sampling, candidate-wise probabilities and end-to-end Select scoring."""
import argparse
import json
import math
from pathlib import Path
import random
from collections import defaultdict
from statistics import mean

from harness import evidence_for_menu, select
from resources import compact, records
from slurp_parallel import norm


def candidate(intent, entity_type, value):
    return compact([intent, entity_type, norm(value)])


def gold(row):
    return {candidate(row["intent"], t, v) for t, v in row["bindings"]}


def merge(draws):
    """Cross three lists within each draw, then take the union over draws."""
    menus = {}
    for draw in draws:
        for intent in draw["intents"]:
            for t in draw["types"]:
                for v in draw["values"]:
                    key = candidate(intent, t, v)
                    menus[key] = json.loads(key)
    return dict(sorted(menus.items()))


def sample(branches, seed, draws=4, limits=(2, 3, 3)):
    """Weighted sampling without replacement inside a draw, with replacement across draws."""
    if type(draws) is not int or draws < 1 or len(limits) != 3 or any(type(k) is not int or k < 1 for k in limits):
        raise ValueError("Expected positive draw count and three positive branch budgets")
    groups = ("intents", "types", "values")
    if set(branches) != set(groups):
        raise ValueError("Expected intent, type and value proposal distributions")
    checked = {}
    for k in groups:
        weights = branches[k]
        if not isinstance(weights, dict) or any(not isinstance(x, str) or not x.strip() for x in weights):
            raise ValueError("Expected named hypotheses for " + k)
        checked[k] = evidence_for_menu(sorted(weights), weights, "membership") if weights else {}
    rng = random.Random(seed)
    batches = []
    for _ in range(draws):
        batch = {}
        for name, limit in zip(groups, limits):
            ranked = sorted((-math.log1p(-rng.random()) / p, x) for x, p in checked[name].items() if p > 0)
            batch[name] = [x for _, x in ranked[:limit]]
        batches.append(batch)
    return batches


def targets(row, draws):
    """TRAIN/analysis only. Supply comes from the caller and may omit every true item."""
    menu = merge(draws)
    valid = gold(row)
    types = {t for t, _ in row["bindings"]}
    values = {v for _, v in row["bindings"]}
    return {k: dict(label=int(k in valid), swapped=i == row["intent"] and t in types
                    and v in values and k not in valid) for k, (i, t, v) in menu.items()}


def judge(row, draws, probabilities):
    menu = merge(draws)
    if not menu and probabilities != {}:
        raise ValueError("Scores supplied for an empty menu")
    probs = evidence_for_menu(menu, probabilities, "membership") if menu else {}
    chosen = set(select(probs))
    valid = gold(row)
    labels = targets(row, draws)
    invalid = [k for k in probs if k not in valid]
    swapped = [k for k in invalid if labels[k]["swapped"]]
    return dict(id=row["id"], intent=row["intent"], offered=len(menu), required=len(valid),
                offered_correct=len(valid & menu.keys()), adopted=len(chosen), correct=len(chosen & valid),
                complete=valid <= menu.keys(), exact=chosen == valid, local_exact=chosen == valid & menu.keys(),
                brier=sum((p - labels[k]["label"]) ** 2 for k, p in probs.items()),
                wrong_count=len(invalid), wrong_prob=sum(probs[k] for k in invalid),
                wrong_accepted=sum(k in chosen for k in invalid), swapped_count=len(swapped),
                swapped_prob=sum(probs[k] for k in swapped), swapped_accepted=sum(k in chosen for k in swapped))


def summarize(results):
    if not results:
        raise ValueError("Empty evaluation population")
    def total(field):
        return sum(r[field] for r in results)

    def ratio(n, d):
        return n / d if d else None

    grouped = defaultdict(list)
    for row in results:
        grouped[row["intent"]].append(row["exact"])
    per_intent = {i: mean(grouped[i]) for i in sorted(grouped)}
    return dict(requests=len(results), menu_items=total("offered"), exact=mean(r["exact"] for r in results),
                macro_intent_exact=mean(per_intent.values()), per_intent_exact=per_intent,
                complete_supply=mean(r["complete"] for r in results), complete_requests=total("complete"),
                exact_given_complete=ratio(total("exact"), total("complete")),
                proposal_recall=ratio(total("offered_correct"), total("required")),
                final_micro_f1=ratio(2 * total("correct"), total("required") + total("adopted")),
                candidate_brier=ratio(total("brier"), total("offered")),
                wrong_items=total("wrong_count"), wrong_mean_p=ratio(total("wrong_prob"), total("wrong_count")),
                wrong_accept_rate=ratio(total("wrong_accepted"), total("wrong_count")),
                swapped_items=total("swapped_count"), swapped_mean_p=ratio(total("swapped_prob"), total("swapped_count")),
                swapped_accept_rate=ratio(total("swapped_accepted"), total("swapped_count")))


def evaluate(rows, infer_intents, infer_entities, score_final, seed=0):
    """Live staged mode. No reference data is passed to model callbacks."""
    results = []
    for row in rows:
        audio = row["audio"]
        intents = infer_intents(audio)
        types, values = infer_entities(audio)
        key = compact([seed, audio["member"]])
        draws = sample(dict(intents=intents, types=types, values=values), key)
        menu = merge(draws)
        probs = score_final(dict(audio=audio, draws=draws, candidates=menu)) if menu else {}
        results.append(judge(row, draws, probs))
    return summarize(results)


def score_file(rows, predictions, seed):
    """Score one-shot or logged staged output with the same harness and budget."""
    results = []
    for row in rows:
        p = predictions.pop(row["id"])
        draws = sample(p["branches"], compact([seed, row["audio"]["member"]]))
        # A one-pass policy may pre-score more combinations than the harness retains.
        menu = merge(draws)
        results.append(judge(row, draws, {k: p["probabilities"][k] for k in menu}))
    if predictions:
        raise ValueError("Predictions outside the chosen split")
    return summarize(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    outputs = {}
    for pred in records(args.predictions):
        if pred["id"] in outputs:
            raise ValueError("Duplicate request in predictions")
        outputs[pred["id"]] = pred
    print(json.dumps(score_file(records(args.manifest), outputs, args.seed), indent=2))
