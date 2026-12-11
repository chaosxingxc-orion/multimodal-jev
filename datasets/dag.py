"""Export DAG training targets or run the separately labeled gold-parent diagnostic."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from evaluate import read_predictions
from harness import evidence_for_menu, select
from resources import compact, load, records
from tracks import VERSION


ORACLE = "gold-parent"


def training_rows(root):
    for row in records(root / VERSION / "dag-train.jsonl.gz"):
        parent, = row["positive"]
        yield dict(id=row["id"], audio=row["audio"], context=row["context"], family=row["family"],
                   root=dict(menu=row["menu"], target=parent),
                   children=dict(menu_parent=parent, positive=row["branch_gold"]))


def oracle_inputs(root):
    branches = load(root / "branches.json")
    for row in records(root / VERSION / "dag-test.jsonl.gz"):
        parent, = row["positive"]
        yield dict(id=row["id"], diagnostic=ORACLE, parent=parent, audio=row["audio"], context=row["context"],
                   question="Which subordinate intents are expressed within this parent task?",
                   criteria=branches[parent])


def oracle_score(root, predictions):
    groups = defaultdict(Counter)
    branches = load(root / "branches.json")
    for row in records(root / VERSION / "dag-test.jsonl.gz"):
        parent, = row["positive"]
        ident = row["id"]
        if ident not in predictions:
            raise ValueError(f"Missing oracle prediction: {ident}")
        item = predictions.pop(ident)
        if item.get("diagnostic") != ORACLE or item.get("parent") != parent:
            raise ValueError(f"Expected a gold-parent submission for {ident}")
        ev = evidence_for_menu(branches[parent], item["probabilities"], "membership")
        gold = set(row["branch_gold"])
        error = sum((p - int(k in gold))**2 for k, p in ev.items())
        for group in ("overall", "nonempty" if gold else "empty", "parent/" + parent):
            groups[group].update(n=1, correct=int(set(select(ev)) == gold), pairs=len(ev), squared_error=error)
    if predictions:
        raise ValueError("Unexpected oracle prediction IDs")
    return {group: dict(n=c["n"], correct=c["correct"], child_exact=c["correct"]/c["n"],
                        candidate_n=c["pairs"], member_brier=c["squared_error"]/c["pairs"])
            for group, c in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "oracle-export", "oracle-score"))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.action == "oracle-score":
        if not args.predictions:
            parser.error("oracle-score requires --predictions")
        result = oracle_score(args.data, read_predictions(args.predictions))
        with args.out.open("x", encoding="utf8") as out:
            json.dump(dict(protocol=VERSION, diagnostic=ORACLE, results=result), out, ensure_ascii=False, indent=2)
    else:
        rows = training_rows(args.data) if args.action == "train" else oracle_inputs(args.data)
        with args.out.open("x", encoding="utf8") as out:
            for row in rows:
                print(compact(row), file=out)
