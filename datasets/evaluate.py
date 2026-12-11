"""Export blind inputs, replay the fixed agent harness and score a complete test view."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import harness
import unified
from resources import compact, load, records
from tracks import CORE_VIEWS, VERSION, test_path

EXTERNAL = unified.EXTERNAL
VIEWS = (*unified.VIEWS, "slurp-menu", "stop-branch")
QUESTIONS = {"slurp": "Which scenario/action is the primary intent?",
             "stop": "Which intent is at the root of the semantic parse?",
             "a2t": "Which functions are required by the user's request?",
             "speechfc": "Which supplied functions are required by the user's request?",
             "entity": "发言中提及哪些实体类型？"}


def unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("Repeated key: "+k)
        obj[k] = v
    return obj


def read_view(root, view, track=None):
    if track == unified.VERSION:
        yield from unified.read_view(root, view, QUESTIONS)
        return
    primary = test_path(root, track, view) if track is not None else None
    if view in EXTERNAL:
        for r in records(root/(view+".jsonl.gz")):
            yield r, r["choices"], r["question"], {}
    else:
        menus = load(root/"menus.json")
        task = view.split("-")[0]
        path = primary or root / ("stop-branch.jsonl.gz" if view=="stop-branch" else "test.jsonl.gz")
        for r in records(path):
            if r["task"] == task:
                yield r, menus[r["menu"]], QUESTIONS[task], r["context"]


def score(root, view, predictions, kind, track=None):
    if track == unified.VERSION:
        if kind != "membership":
            raise ValueError("Unified evaluation requires candidate membership probabilities")
        submissions = predictions.values() if isinstance(predictions, dict) else predictions
        return unified.score(read_view(root, view, track), submissions, view, unified.train_speakers(root, view))
    closed = view.endswith("-choice") or view in EXTERNAL
    branching = view=="stop-branch"
    if not closed and not branching and kind != "membership":
        raise ValueError("Select and menu replay require membership probabilities")
    restricted = set(load(root/"restricted.json"))
    branches = load(root/"branches.json") if branching else {}
    train_file = root/"train.jsonl.gz"
    known_speakers = defaultdict(set)
    if train_file.exists() and view not in EXTERNAL:
        for row in records(train_file):
            if row["speaker"]:
                known_speakers[row["task"]].add(row["speaker"])
    slices = defaultdict(Counter)
    repair_groups = defaultdict(lambda: defaultdict(list))
    voices = defaultdict(list)
    entity_types = defaultdict(Counter)
    for r, menu, _, _ in read_view(root, view, track):
        ident = r["id"]
        if ident not in predictions:
            raise ValueError("Missing prediction: "+ident)
        record = predictions.pop(ident)
        ev = harness.evidence_for_menu(menu, record["probabilities"], kind)
        if branching:
            parent = harness.choose(ev)
            if record.get("branch_root") != parent:
                raise ValueError("Child menu must follow the predicted parent")
            child_menu = branches.get(parent,{})
            probs = record.get("branch_probabilities")
            if not child_menu and probs != {}:
                raise ValueError("No child menu on this branch")
            kids = harness.select(harness.evidence_for_menu(child_menu,probs,"membership")) if child_menu else []
            parent_ok = parent in r["positive"]
            child_ok = set(kids)==set(r["branch_gold"])
            result = Counter(n=1,correct=int(parent_ok and child_ok),parent_ok=int(parent_ok))
            if track == "dag":
                result["no_child_menu"] = int(not child_menu)
            result["root_squared_error"] = sum((p-int(k in r["positive"]))**2 for k,p in ev.items())
            result["root_denominator"] = 1 if kind=="menu" else len(ev)
            if parent_ok:
                result["child_squared_error"] = sum((p-int(k in r["branch_gold"]))**2 for k,p in probs.items())
                result["child_pairs"] = len(probs)
        elif closed:
            chosen = harness.choose(ev)
            gold = r.get("gold")
            if view in EXTERNAL:
                correct = {k for k,v in menu.items() if v==gold}
            else:
                correct = set(r["positive"])
            result = Counter(n=1, correct=int(chosen in correct))
            if kind=="menu":
                by_text = defaultdict(float)
                for k,p in ev.items():
                    by_text[menu[k]] += p
                correct_text = {menu[k] for k in correct}
                result["sum_brier"] = sum((p-int(k in correct_text))**2 for k,p in by_text.items())
            elif track in ("single-step", "flat-v2"):
                result["sum_brier"] = sum((p-int(k in correct))**2 for k,p in ev.items())
                result["pairs"] = len(ev)
            if view=="repair_choice":
                repair_groups[r["menu_id"]][gold].append(result["correct"])
                voices[r["query_idx"]].append(result["correct"])
        else:
            accepted = set(harness.select(ev))
            truth = set(r["positive"])
            result = Counter(n=1, correct=int(accepted==truth), pairs=len(ev), positive=len(truth),
                             tp=len(accepted & truth), fp=len(accepted-truth), fn=len(truth-accepted),
                             empty=int(not truth), empty_fp=int(not truth and bool(accepted)))
            result["sum_brier"] = sum((p-int(k in truth))**2 for k,p in ev.items())
            if view=="entity-select":
                for k,p in ev.items():
                    entity_types[k].update(n=1,support=int(k in truth),predicted=int(k in accepted),
                                           tp=int(k in truth and k in accepted),error=(p-int(k in truth))**2)
            if view=="slurp-menu":
                kept = set(harness.select({k:p for k,p in ev.items() if k in restricted}))
                after = truth & restricted
                result["full_exact"] = int(accepted==truth)
                result["correct"] = int(accepted==truth and kept==after)
                result.update(removed=int(not after), reduced_false_accept=int(not after and bool(kept)),
                              reduced_exact=int(kept==after))
        tags = ["overall", "task/"+r.get("task",view), "language/"+r.get("language","unverified")]
        if view not in EXTERNAL:
            tags.append("truth_cardinality/"+str(len(r["branch_gold"] if branching else r["positive"])))
            if track == "dag":
                tags.append("child_truth/" + ("nonempty" if r["branch_gold"] else "empty"))
            if r.get("source"):
                tags.append("source/"+r["source"])
            speaker = r.get("speaker")
            if not speaker:
                status = "unknown"
            elif not known_speakers[r["task"]]:
                status = "no_known_train_speakers"
            else:
                status = "seen" if speaker in known_speakers[r["task"]] else "unseen"
            tags.append("speaker_train/"+status)
            if speaker:
                tags.append("speaker/"+speaker)
        for tag in tags:
            slices[tag].update(result)
    if predictions:
        raise ValueError("Unexpected prediction IDs")
    report = {}
    for group,c in slices.items():
        s = {"n":c["n"], "correct":c["correct"]}
        if branching:
            s.update(end_to_end=c["correct"]/c["n"],parent_accuracy=c["parent_ok"]/c["n"],
                     child_exact_given_correct_parent=c["correct"]/c["parent_ok"] if c["parent_ok"] else None)
            s["root_"+("categorical" if kind=="menu" else "member")+"_brier"]=c["root_squared_error"]/c["root_denominator"]
            s["child_member_brier_given_correct_parent"]=c["child_squared_error"]/c["child_pairs"] if c["child_pairs"] else None
            if track == "dag":
                s.update(parent_correct_n=c["parent_ok"], parent_error_n=c["n"]-c["parent_ok"],
                         child_error_after_correct_parent_n=c["parent_ok"]-c["correct"],
                         predicted_empty_menu_n=c["no_child_menu"])
            report[group]=s
            continue
        s["top1" if closed else "paired_set_exact" if view=="slurp-menu" else "set_exact"] = c["correct"]/c["n"]
        if "sum_brier" in c:
            categorical = closed and kind == "menu"
            s["categorical_brier" if categorical else "member_brier"] = c["sum_brier"]/(c["n"] if categorical else c["pairs"])
        if not closed:
            den = 2*c["tp"]+c["fp"]+c["fn"]
            s.update(empty_n=c["empty"], any_accept_given_empty=c["empty_fp"]/c["empty"] if c["empty"] else None,
                     micro_f1=2*c["tp"]/den if den else None)
            if track in ("single-step", "flat-v2"):
                negatives = c["pairs"] - c["positive"]
                s.update(candidate_n=c["pairs"], positive_n=c["positive"], false_accept_n=c["fp"],
                         miss_n=c["fn"], false_positive_rate=c["fp"]/negatives if negatives else None,
                         false_negative_rate=c["fn"]/c["positive"] if c["positive"] else None)
        if view=="slurp-menu":
            s.update(removed_n=c["removed"], full_set_exact=c["full_exact"]/c["n"], reduced_set_exact=c["reduced_exact"]/c["n"],
                     false_accept_when_removed=c["reduced_false_accept"]/c["removed"] if c["removed"] else None)
        report[group]=s
    if repair_groups:
        report["repair"]={"menus":len(repair_groups),"requests":len(voices),
            "equal_menu_and_direction_accuracy":mean(mean(mean(x) for x in g.values()) for g in repair_groups.values()),
            "all_voices_correct":mean(all(x) for x in voices.values())}
    if entity_types:
        per_type={}
        for k,c in entity_types.items():
            den=c["support"]+c["predicted"]
            per_type[k]={"n":c["n"],"support":c["support"],"brier":c["error"]/c["n"],
                         "f1":2*c["tp"]/den if den else None}
        report["entity_types"]=per_type
        report["overall"]["macro_f1"]=mean(v["f1"] for v in per_type.values() if v["support"])
    return report


def prediction_records(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line, object_pairs_hook=unique)


def read_predictions(path):
    pred = {}
    for item in prediction_records(path):
        if item["id"] in pred:
            raise ValueError("Duplicate prediction ID")
        pred[item["id"]] = item
    return pred


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["export","route","score"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--view",choices=VIEWS,required=True)
    p.add_argument("--track", choices=(*CORE_VIEWS, unified.VERSION, "original"), help="Frozen scoring protocol")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--predictions",type=Path)
    p.add_argument("--evidence",choices=["membership","menu"],default="membership")
    a=p.parse_args()
    if a.track=="original":
        if a.view in ("all",unified.CLEAN):
            p.error("This view belongs to the unified protocol")
        a.track=None
    elif a.track is None and a.view in unified.VIEWS and (a.evidence=="membership" or a.view in ("all",unified.CLEAN)):
        a.track=unified.VERSION
    if a.track==unified.VERSION:
        if a.view not in unified.VIEWS or a.evidence!="membership" or a.action=="route":
            p.error("Unified single-step evaluation requires a flat view, membership evidence and export or score")
        unified.verify_view(a.data, a.view)
    elif a.track is not None and a.view not in CORE_VIEWS[a.track]:
        p.error(f"{a.view} is not a primary view of {a.track}")
    if a.action=="export":
        with a.out.open("x",encoding="utf8") as f:
            for r,criteria,q,h in read_view(a.data,a.view,a.track):
                print(compact(dict(id=r["id"],audio=r["audio"],question=q,context=h,criteria=criteria)),file=f)
    else:
        if not a.predictions:
            p.error("--predictions required")
        pred=prediction_records(a.predictions) if a.track==unified.VERSION else read_predictions(a.predictions)
        if a.action=="route":
            if a.view!="stop-branch":
                p.error("route is defined for stop-branch")
            branches=load(a.data/"branches.json")
            with a.out.open("x",encoding="utf8") as f:
                for r,menu,_,_ in read_view(a.data,a.view,a.track):
                    ev=harness.evidence_for_menu(menu,pred.pop(r["id"])["probabilities"],a.evidence)
                    parent=harness.choose(ev)
                    print(compact(dict(id=r["id"],audio=r["audio"],branch_root=parent,criteria=branches.get(parent,{}),
                                       question="Which subordinate intents are expressed within this parent task?")),file=f)
                if pred:
                    raise ValueError("Unexpected prediction IDs")
            raise SystemExit(0)
        result=score(a.data,a.view,pred,a.evidence,a.track)
        with a.out.open("x",encoding="utf8") as f:
            protocol = unified.VERSION if a.track==unified.VERSION else "continuous-v2" if a.track=="flat-v2" else VERSION
            meta = dict(track=a.track, protocol=protocol) if a.track else {}
            output = result if a.track==unified.VERSION else dict(results=result)
            json.dump(dict(**meta,view=a.view,evidence=a.evidence,threshold=harness.REFERENCE_THRESHOLD,**output),
                      f,indent=2,ensure_ascii=False)
