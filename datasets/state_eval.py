"""Score blind multi-round decisions using the harness's actual selected observations."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean

import decision_rules_v3 as core
from decision_rules_v3 import localized
from evaluate import read_predictions
from harness import evidence_for_menu, select
from resources import compact


def key(*fields):
    return hashlib.sha256(compact(fields).encode()).hexdigest()[:24]


def packet(row, history, rules=core):
    stage = len(history)
    lang = row["language"]
    return dict(id=key(getattr(rules,"VERSION","state-v3"), row["id"], history), audio=row["audio"], history=history,
                policy=localized(rules.PUBLIC_POLICY, lang), criteria=rules.menu(stage, lang),
                question=localized("Which checks should be made?|应当进行哪些检查？" if stage == 0
                                   else "Which actions should be taken now?|此刻应采取哪些行动？", lang))


def advance(row, world, history, chosen, rules=core):
    stage = len(history)
    if stage == 2 or (stage == 1 and "calculate_commute" not in chosen):
        return None
    observed = {}
    earlier_checks = history[0]["selected"] if history else []
    for k in sorted(set(chosen) & rules.FACTS.keys()):
        if k == "calculate_commute" and "search_apartments" not in earlier_checks:
            value = "No apartment search was requested.|此前未选择查找公寓。"
        else:
            variable = rules.RULES[row["policy"]][1]
            value = rules.FACTS[k][1 + (world if k == variable else 0)]
        observed[k] = localized(value, row["language"])
    return history + [dict(selected=sorted(chosen), observations=observed)]


def iterate(rows, predictions, rules=core):
    inputs, used, traces, errors = [dict() for _ in range(3)], [set() for _ in range(3)], {}, defaultdict(list)
    for r in rows:
        for world in range(2):
            history, trace = [], []
            gold = rules.target_path(r["policy"], world)
            while history is not None:
                stage = len(history)
                q = packet(r, history, rules)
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
                history = advance(r, world, history, chosen, rules)
            traces[r["id"],world] = trace
    for i, p in enumerate(predictions):
        if set(p) != used[i]:
            raise ValueError(f"Stale or extra stage {i+1} submissions")
    return inputs, traces, errors


def score(rows, predictions, rules=core, units=None):
    from state_data import norm
    inputs, traces, errors = iterate(rows, predictions, rules)
    if any(i >= len(predictions) and items for i,items in enumerate(inputs)):
        raise ValueError("An open decision still requires predictions")
    groups = defaultdict(list)
    text_scores = defaultdict(list)
    for r in rows:
        flags, firsts = [], []
        for world in range(2):
            gold = list(map(set,rules.target_path(r["policy"],world)))
            trace = traces[r["id"],world]
            flags.append(trace == gold)
            firsts.append(trace[0] == gold[0])
        for name in ("overall", "language/"+r["language"], "policy/"+r["policy"], "source/"+r["source"],
                     "evidence/"+r["evidence"], "language_policy/"+r["language"]+"/"+r["policy"]):
            groups[name].append((all(flags),mean(flags),all(firsts)))
        text_scores[r["language"],norm(r.get("text", r["id"]))].append(all(flags))
        if units is not None:
            units.append(dict(id=r["id"],correct=int(all(flags))))
    report = {k:dict(requests=len(v), both_correct_n=sum(x[0] for x in v),
                     both_worlds_exact=mean(x[0] for x in v), path_exact=mean(x[1] for x in v),
                     first_exact=mean(x[2] for x in v)) for k,v in groups.items()}
    return dict(version=getattr(rules,"VERSION","continuous-v3"), results=report,
                macro_policy_both_exact=mean(v["both_worlds_exact"] for k,v in report.items() if k.startswith("policy/")),
                text_groups=len(text_scores),macro_text_both_exact=mean(mean(v) for v in text_scores.values()),
                prefix_member_brier={str(i+1):dict(world_decisions=len(v),brier=mean(v)) for i,v in errors.items()})


def supervision(r,rules=core):
    inputs = {}
    for world in range(2):
        history = []
        for target in rules.target_path(r["policy"],world):
            q = packet(r, history,rules)
            node = dict(q, positive=sorted(target))
            if q["id"] in inputs and inputs[q["id"]] != node:
                raise ValueError("Identical visible state has conflicting gold")
            inputs[q["id"]] = node
            history = advance(r, world, history, target,rules)
        if history is not None:
            raise ValueError("Gold path has an unclosed action")
    return list(inputs.values())


if __name__ == "__main__":
    from state_data import verified_rows
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["export","score","train"])
    parser.add_argument("--data",required=True,type=Path)
    parser.add_argument("--population",choices=["action-only","core","scale","scale-text"],default="action-only")
    parser.add_argument("--predictions",nargs="*",type=Path,default=[])
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--units",type=Path,help="Optional per-recording paired-world correctness JSONL for model comparison")
    a = parser.parse_args()
    if a.units and (a.action!="score" or a.units==a.out or a.units.exists()):
        parser.error("--units requires score and a separate new output file")
    if a.population=="action-only":
        from action_only import evaluate
        evaluate(a)
        raise SystemExit(0)
    split="train" if a.action=="train" else "test"
    rules=core
    if a.population=="core":
        rows=verified_rows(a.data,split)
    else:
        import decision_rules_scale as rules
        from scale_data import read, representatives
        rows=read(a.data,split)
        if a.population=="scale-text":
            rows=representatives(rows)
    p = [read_predictions(path) for path in a.predictions]
    if len(p)>3 or (a.action=="export" and len(p)>2) or (a.action=="train" and p):
        parser.error("Expected zero to two prior rounds for export, up to three for scoring")
    if a.action == "train":
        result = (dict(id=r["id"],audio=r["audio"],nodes=supervision(r,rules)) for r in rows)
    elif a.action == "export":
        batch = iterate(rows,p,rules)[0][len(p)]
        result = (batch[k] for k in sorted(batch))
    else:
        units=[] if a.units else None
        result = dict(score(rows,p,rules,units),population=a.population)
    with a.out.open("x",encoding="utf8") as f:
        if isinstance(result,dict):
            json.dump(result,f,ensure_ascii=False,indent=2)
        else:
            for item in result:
                print(compact(item),file=f)
    if a.units:
        with a.units.open("x",encoding="utf8") as f:
            for row in units:
                print(compact(row),file=f)
