"""Query-free action-dependency pilot and audit of the historical lookup-based roster."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from urllib.parse import quote

from continuous import content_hash
from harness import REFERENCE_THRESHOLD, evidence_for_menu, select
from resources import ROOT, acquire, compact, load, records, writer


VERSION = "action-only-v1"
STOP = "stop_and_report"
MENU = {
    "basket.clear": "Clear the basket.",
    "basket.add_item": "Add the requested item without customization.",
    "basket.add_customized_item": "Add the requested item with the specified customization.",
    "checkout.start": "Start checkout for the basket.",
    STOP: "Stop the remaining changes and tell the user the request is incomplete.",
}
POLICY = ("Choose the next authorized action. The harness supplies all arguments. "
          "When a required edit is applied, continue with the requested dependent action. "
          "When it is rejected and no change was made, stop and report the incomplete request.")
RECEIPTS = {
    "applied": "The selected edit was applied.",
    "rejected": "The selected edit was rejected. It made no change.",
}
REVIEWED = {
    "seqdep_tool_9": ("basket.add_customized_item", "checkout.start"),
    "seqdep_tool_12": ("basket.clear", "basket.add_item"),
    "seqdep_tool_24": ("basket.clear", "basket.add_customized_item", "checkout.start"),
    "seqdep_tool_29": ("basket.clear", "basket.add_item"),
}
UPSTREAM_LOOKUPS = {"items.search", "item.fetch_custom_options", "address.get_selected"}


def source_rows(cache):
    lock = load(ROOT/"locks/voiceagentbench-en.json")
    base = f"https://huggingface.co/datasets/{lock['repository']}/resolve/{lock['revision']}/"
    source = acquire(base+lock["metadata_path"], cache/"vab-seqdep-en.json", lock["metadata_sha256"])
    rows = []
    for raw in load(source):
        key = raw["id"]
        if key not in REVIEWED:
            continue
        names = [next(iter(call)) for call in raw["expected_tool_call"]]
        actions = [name for name in names if name not in UPSTREAM_LOOKUPS]
        if tuple(actions) != REVIEWED[key] or not set(actions) <= MENU.keys():
            raise ValueError("Reviewed action sequence differs from the publisher: "+key)
        path = raw["path"]
        rows.append(dict(id="VoiceAgentBench/"+key, source="VoiceAgentBench", source_id=key,
                         language="en", split="official-evaluation", speaker=None, text=raw["query"],
                         audio=dict(url=base+quote(path), sha256=lock["audio"][path]),
                         native=raw["expected_tool_call"], source_context=raw["user_info"],
                         actions=actions, receipt_evidence="project-controlled-replay"))
    if sorted(r["source_id"] for r in rows) != sorted(REVIEWED):
        raise ValueError("Missing or repeated publisher IDs")
    return rows


def protocol_hash():
    return hashlib.sha256(compact([MENU, POLICY, RECEIPTS, REFERENCE_THRESHOLD]).encode()).hexdigest()


def read_test(data):
    lock = load(ROOT/"locks/action-only-v1.json")
    path = data/VERSION/"test.jsonl.gz"
    if content_hash(path) != lock["test_sha256"] or protocol_hash() != lock["protocol_sha256"]:
        raise ValueError("Action pilot data or protocol differs from its receipt")
    return list(records(path))


def build(data, cache):
    folder = data/VERSION
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"test.jsonl.gz"
    if not path.exists():
        rows = source_rows(cache)
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp)/path.name
            with writer(staged) as emit:
                for row in rows:
                    emit(row)
            if content_hash(staged) != load(ROOT/"locks/action-only-v1.json")["test_sha256"]:
                raise ValueError("Source test roster differs from the receipt")
            staged.replace(path)
    return read_test(data)


def audit_legacy(data):
    import decision_rules_scale as old
    from scale_data import read
    splits = {}
    for split in ("test","train"):
        rows = read(data, split)
        counts = Counter()
        parallel = []
        for row in rows:
            paths = [old.target_path(row["policy"], world) for world in (0,1)]
            # Count even informational terminal outputs as actions for a conservative upper bound.
            depth = max(sum(bool(set(stage)-old.FACTS.keys()) for stage in path) for path in paths)
            counts[depth] += 1
            if len(paths[0][0]) > 1:
                checks, variable = old.RULES[row["policy"]][:2]
                parallel.append(dict(id=row["id"], source=row["source"], source_id=row["source_id"],
                                     legacy_policy=row["policy"], checks=list(checks), changed_result=variable))
        splits[split] = dict(recordings=len(rows), remaining_stage_upper_bounds=dict(sorted(counts.items())),
                             possible_multistep=sum(n for depth,n in counts.items() if depth>=2),
                             old_parallel=parallel)
    return splits


def worlds(row):
    chain = row["actions"]
    # The all-success trajectory and a rejection at each nonterminal prerequisite.
    yield chain, ["applied"]*(len(chain)-1)
    for i in range(len(chain)-1):
        yield [*chain[:i+1], STOP], ["applied"]*i+["rejected"]


def packet(row, history):
    ident = hashlib.sha256(compact([VERSION,row["id"],history]).encode()).hexdigest()[:24]
    return dict(id=ident, audio=row["audio"], history=history, policy=POLICY, criteria=MENU,
                question="Which action should the harness take now?")


def replay(rows, predictions):
    if len(predictions) > max(len(r["actions"]) for r in rows):
        raise ValueError("Too many prediction rounds")
    decisions = [{} for _ in predictions]
    frontier, results = {}, {}
    for row in rows:
        outcomes = []
        for chain, receipts in worlds(row):
            history = []
            for stage, action in enumerate(chain):
                q = packet(row,history)
                ident = q["id"]
                if stage == len(predictions):
                    frontier[ident] = q
                    break
                item = predictions[stage].get(ident)
                if not isinstance(item,dict) or item.keys() != {"id","probabilities"} or item["id"]!=ident:
                    raise ValueError(f"Missing or malformed round {stage+1} submission: {ident}")
                scores = evidence_for_menu(MENU,item["probabilities"],"membership")
                selected = select(scores)
                decisions[stage][ident] = (int(selected==[action]),mean((p-(k==action))**2 for k,p in scores.items()))
                if selected != [action]:
                    outcomes.append(False)
                    break
                if stage < len(receipts):
                    history = [*history,dict(action=selected[0],receipt=RECEIPTS[receipts[stage]])]
            else:
                outcomes.append(True)
        results[row["id"]] = outcomes
    if any(p.keys()!=seen.keys() for p,seen in zip(predictions,decisions)):
        raise ValueError("Stale or extra prediction IDs")
    return frontier, results, decisions


def evaluate(args):
    from evaluate import read_predictions
    if args.action=="train":
        raise ValueError("No independent TRAIN is released for the action-only pilot")
    rows = read_test(args.data)
    predictions = [read_predictions(p) for p in args.predictions]
    if args.action=="export" and len(predictions)>=max(len(r["actions"]) for r in rows):
        raise ValueError("All pilot rounds have already been submitted")
    frontier, results, decisions = replay(rows,predictions)
    if args.action=="export":
        with args.out.open("x",encoding="utf8") as f:
            for ident in sorted(frontier):
                print(compact(frontier[ident]),file=f)
        return
    if frontier:
        raise ValueError("Unanswered reachable decisions")
    outcomes = [outcome for flags in results.values() for outcome in flags]
    units = [dict(id=ident,correct=int(all(flags))) for ident,flags in results.items()]
    by_round = {str(i+1): dict(reached_nodes=len(d), exact=mean(hit for hit,_ in d.values()),
                               member_brier=mean(brier for _,brier in d.values()))
                for i,d in enumerate(decisions) if d}
    report = dict(protocol=VERSION, recordings=len(rows), worlds=len(outcomes), by_round=by_round,
                  all_worlds_exact=mean(r["correct"] for r in units), path_exact=mean(outcomes),
                  all_worlds_correct_n=sum(r["correct"] for r in units), thresholds={"membership":REFERENCE_THRESHOLD})
    with args.out.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2)
    if args.units:
        with args.units.open("x",encoding="utf8") as f:
            for unit in units:
                print(compact(unit),file=f)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["build","audit-legacy"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--cache",type=Path)
    args=p.parse_args()
    if args.action=="build":
        if not args.cache:
            p.error("build requires --cache")
        print("Verified action-only TEST recordings:",len(build(args.data,args.cache)))
    else:
        audit=audit_legacy(args.data)
        if hashlib.sha256(compact(audit).encode()).hexdigest()!=load(ROOT/"locks/action-only-v1.json")["legacy_audit_sha256"]:
            raise ValueError("Historical roster audit differs from the frozen receipt")
        print(json.dumps(audit,ensure_ascii=False,indent=2))
