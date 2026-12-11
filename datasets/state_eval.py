"""Score blind multi-round decisions using the harness's actual selected observations."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

from decision_rules_v3 import FACTS, PUBLIC_POLICY, RULES, localized, menu, target_path
from evaluate import read_predictions
from harness import evidence_for_menu, select
from resources import compact


def key(*fields):
    return hashlib.sha256(compact(fields).encode()).hexdigest()[:24]


def packet(row, history):
    stage = len(history)
    lang = row["language"]
    return dict(id=key("state-v3", row["id"], history), audio=row["audio"], history=history,
                policy=localized(PUBLIC_POLICY, lang), criteria=menu(stage, lang),
                question=localized("Which checks should be made?|应当进行哪些检查？" if stage == 0
                                   else "Which actions should be taken now?|此刻应采取哪些行动？", lang))


def advance(row, world, history, chosen):
    stage = len(history)
    if stage == 2 or (stage == 1 and "calculate_commute" not in chosen):
        return None
    observed = {}
    earlier_checks = history[0]["selected"] if history else []
    for k in sorted(set(chosen) & FACTS.keys()):
        if k == "calculate_commute" and "search_apartments" not in earlier_checks:
            value = "No apartment search was requested.|此前未选择查找公寓。"
        else:
            variable = RULES[row["policy"]][1]
            value = FACTS[k][1 + (world if k == variable else 0)]
        observed[k] = localized(value, row["language"])
    return history + [dict(selected=sorted(chosen), observations=observed)]


def iterate(rows, predictions):
    inputs, used, traces, errors = [dict() for _ in range(3)], [set() for _ in range(3)], {}, defaultdict(list)
    for r in rows:
        for world in range(2):
            history, trace = [], []
            gold = target_path(r["policy"], world)
            while history is not None:
                stage = len(history)
                q = packet(r, history)
                ident = q["id"]
                inputs[stage][ident] = q
                if stage >= len(predictions):
                    break
                submission = predictions[stage].get(ident)
                if submission is None or set(submission) != {"id","probabilities"}:
                    raise ValueError(f"Missing or malformed submission at stage {stage+1}: {ident}")
                used[stage].add(ident)
                scores = evidence_for_menu(q["criteria"], submission["probabilities"], "membership")
                chosen = set(select(scores))
                if stage < len(gold) and trace == list(map(set,gold[:stage])):
                    errors[stage].append(mean((p - (k in gold[stage]))**2 for k,p in scores.items()))
                trace.append(chosen)
                history = advance(r, world, history, chosen)
            traces[r["id"],world] = trace
    for i, p in enumerate(predictions):
        if set(p) != used[i]:
            raise ValueError(f"Stale or extra stage {i+1} submissions")
    return inputs, traces, errors


def score(rows, predictions):
    from state_data import norm
    inputs, traces, errors = iterate(rows, predictions)
    if any(i >= len(predictions) and items for i,items in enumerate(inputs)):
        raise ValueError("An open decision still requires predictions")
    groups = defaultdict(list)
    text_scores = defaultdict(list)
    for r in rows:
        flags, firsts = [], []
        for world in range(2):
            gold = list(map(set,target_path(r["policy"],world)))
            trace = traces[r["id"],world]
            flags.append(trace == gold)
            firsts.append(trace[0] == gold[0])
        for name in ("overall", "language/"+r["language"], "policy/"+r["policy"], "source/"+r["source"],
                     "evidence/"+r["evidence"], "language_policy/"+r["language"]+"/"+r["policy"]):
            groups[name].append((all(flags),mean(flags),all(firsts)))
        text_scores[norm(r.get("text", r["id"]))].append(all(flags))
    report = {k:dict(requests=len(v), both_correct_n=sum(x[0] for x in v),
                     both_worlds_exact=mean(x[0] for x in v), path_exact=mean(x[1] for x in v),
                     first_exact=mean(x[2] for x in v)) for k,v in groups.items()}
    return dict(version="continuous-v3", results=report,
                macro_policy_both_exact=mean(v["both_worlds_exact"] for k,v in report.items() if k.startswith("policy/")),
                text_groups=len(text_scores),macro_text_both_exact=mean(mean(v) for v in text_scores.values()),
                prefix_member_brier={str(i+1):dict(world_decisions=len(v),brier=mean(v)) for i,v in errors.items()})


def supervision(r):
    inputs = {}
    for world in range(2):
        history = []
        for target in target_path(r["policy"],world):
            q = packet(r, history)
            node = dict(q, positive=sorted(target))
            if q["id"] in inputs and inputs[q["id"]] != node:
                raise ValueError("Identical visible state has conflicting gold")
            inputs[q["id"]] = node
            history = advance(r, world, history, target)
        if history is not None:
            raise ValueError("Gold path has an unclosed action")
    return list(inputs.values())


if __name__ == "__main__":
    from state_data import verified_rows
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export","score","train"])
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--predictions",nargs="*",type=Path,default=[])
    parser.add_argument("--out",required=True,type=Path)
    a = parser.parse_args()
    rows = verified_rows(a.data, "train" if a.action == "train" else "test")
    p = [read_predictions(path) for path in a.predictions]
    if len(p)>3 or (a.action=="export" and len(p)>2) or (a.action=="train" and p):
        parser.error("Expected zero to two prior rounds for export, up to three for scoring")
    if a.action == "train":
        result = (dict(id=r["id"],audio=r["audio"],nodes=supervision(r)) for r in rows)
    elif a.action == "export":
        batch = iterate(rows,p)[0][len(p)]
        result = (batch[k] for k in sorted(batch))
    else:
        result = score(rows,p)
    with a.out.open("x",encoding="utf8") as f:
        if isinstance(result,dict):
            json.dump(result,f,ensure_ascii=False,indent=2)
        else:
            for item in result:
                print(compact(item),file=f)
