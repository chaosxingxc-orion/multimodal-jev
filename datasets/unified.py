"""Two harness readouts from one frozen set of candidate membership probabilities."""
from collections import Counter, defaultdict
import gzip
import hashlib
from statistics import mean
from typing import NamedTuple

import harness
from resources import ROOT, load, records


VERSION = "flat-unified-v1"
PRIMARY = {"slurp-choice": "slurp", "stop-choice": "stop", "a2t-select": "a2t",
           "speechfc-select": "speechfc", "entity-select": "entity"}
EXTERNAL = ("mmsu_full_reference", "mmsu_speech_tasks", "repair_choice")
CLEAN = "slurp-clean-choice"
VIEWS = ("all", *PRIMARY, CLEAN, *EXTERNAL)


def verify_view(root, view):
    lock = ROOT.parent/"receipt.json" if ROOT.name == "engine" else ROOT/"locks"/(VERSION+".json")
    receipt = load(lock)
    if receipt["protocol"] != VERSION or receipt["threshold"] != harness.REFERENCE_THRESHOLD:
        raise ValueError("Unexpected single-step scoring protocol")
    if view in EXTERNAL:
        files = [view+".jsonl.gz"]
    else:
        files = ["slurp_clean_test.jsonl.gz" if view == CLEAN else "test.jsonl.gz", "menus.json", "train.jsonl.gz"]
    for name in files:
        opener = gzip.open if name.endswith(".gz") else open
        with opener(root/name, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["content_sha256"][name]:
                raise ValueError("Wrong frozen scoring input: "+name)


def read_view(root, view, questions):
    if view not in VIEWS:
        raise ValueError("Unknown unified single-step view: " + view)
    if view in EXTERNAL:
        for row in records(root / (view + ".jsonl.gz")):
            yield row, row["choices"], row["question"], {}
        return
    menus = load(root / "menus.json")
    path = root / ("slurp_clean_test.jsonl.gz" if view == CLEAN else "test.jsonl.gz")
    task = "slurp" if view == CLEAN else PRIMARY.get(view)
    for row in records(path):
        if task is None or row["task"] == task:
            yield row, menus[row["menu"]], questions[row["task"]], row["context"]


class Reference(NamedTuple):
    menu: dict
    truth: frozenset
    task: str
    language: str
    source: str
    speaker_group: str
    choice: bool


def reference(row, menu, view, speakers):
    if view in EXTERNAL:
        truth = frozenset(k for k, label in menu.items() if label == row["gold"])
        return validate(Reference(menu, truth, view, row.get("language", "unverified"),
                                  view, "unassessed", True))
    task, speaker = row["task"], row.get("speaker")
    if not speaker:
        status = "unknown"
    elif not speakers.get(task):
        status = "no_known_train_speakers"
    else:
        status = "seen" if speaker in speakers[task] else "unseen"
    return validate(Reference(menu, frozenset(row["positive"]), task, row["language"],
                              row["source"], status, task in ("slurp", "stop")))


def validate(ref):
    if not ref.menu or not ref.truth.issubset(ref.menu) or (ref.choice and len(ref.truth) != 1):
        raise ValueError("Official truth and supplied candidate menu do not match the frozen task")
    return ref


def ratio(a, b):
    return a / b if b else None


def metrics(c):
    positives = c["tp"] + c["fn"]
    negatives = c["pairs"] - positives
    result = dict(
        n=c["n"], exact_n=c["exact"], exact=ratio(c["exact"], c["n"]),
        candidate_n=c["pairs"], positive_n=positives, tp=c["tp"], fp=c["fp"], fn=c["fn"],
        micro_precision=ratio(c["tp"], c["tp"] + c["fp"]), micro_recall=ratio(c["tp"], positives),
        micro_f1=ratio(2*c["tp"], 2*c["tp"] + c["fp"] + c["fn"]),
        false_positive_rate=ratio(c["fp"], negatives), false_negative_rate=ratio(c["fn"], positives),
        member_brier=ratio(c["squared_error"], c["pairs"]), empty_gold_n=c["empty_gold"],
        any_accept_given_empty=ratio(c["false_accept_empty"], c["empty_gold"]),
        predicted_empty_n=c["accepted_0"], predicted_single_n=c["accepted_1"],
        predicted_multiple_n=c["accepted_many"])
    return dict(select=result, choice=dict(
        n=c["choice"], correct_n=c["top1"], top1=ratio(c["top1"], c["choice"]),
        select_exact_n=c["choice_exact"], select_exact=ratio(c["choice_exact"], c["choice"]),
        top1_correct_select_wrong_n=c["top1"] - c["choice_exact"]),
        singleton_gold_diagnostic=dict(n=c["singleton"], top1=ratio(c["singleton_top1"], c["singleton"])))


def score(rows, submissions, view, speakers):
    # Keep the small answer key and shared menus in memory. Stream predictions in any order.
    pending = {}
    for row, menu, _, _ in rows:
        ident = row["id"]
        if ident in pending:
            raise ValueError("Repeated reference ID: " + ident)
        pending[ident] = reference(row, menu, view, speakers)
    if not pending:
        raise ValueError("Empty reference population")
    groups = defaultdict(Counter)
    classes = defaultdict(lambda: defaultdict(Counter))
    entities = defaultdict(Counter)
    for submission in submissions:
        if not isinstance(submission, dict) or submission.keys() != {"id", "probabilities"}:
            raise ValueError("Expected only id and probabilities")
        ident = submission["id"]
        ref = pending.pop(ident, None)
        if ref is None:
            raise ValueError(f"Unexpected or repeated prediction ID: {ident}")
        ev = harness.evidence_for_menu(ref.menu, submission["probabilities"], "membership")
        accepted = set(harness.select(ev))
        truth = ref.truth
        exact = int(accepted == truth)
        tp = len(accepted & truth)
        counts = Counter(n=1, pairs=len(ev), exact=exact, tp=tp, fp=len(accepted)-tp, fn=len(truth)-tp,
                         squared_error=sum((p - (k in truth))**2 for k, p in ev.items()),
                         empty_gold=int(not truth), false_accept_empty=int(not truth and bool(accepted)))
        counts["accepted_0" if not accepted else "accepted_1" if len(accepted) == 1 else "accepted_many"] = 1
        if len(truth) == 1:
            predicted = harness.choose(ev)
            hit = int(predicted in truth)
            counts.update(singleton=1, singleton_top1=hit)
            if ref.choice:
                counts.update(choice=1, top1=hit, choice_exact=exact)
                if ref.task in ("slurp", "stop"):
                    by_class = classes[ref.task]
                    gold = next(iter(truth))
                    by_class[gold].update(support=1, tp=hit)
                    by_class[predicted]["predicted"] += 1
        if ref.task == "entity":
            for k, p in ev.items():
                entities[k].update(support=int(k in truth), predicted=int(k in accepted),
                                   tp=int(k in truth and k in accepted), squared_error=(p-(k in truth))**2, n=1)
        for group in ("overall", "task/"+ref.task, "source/"+ref.source, "language/"+ref.language,
                      "origin/"+("choice" if ref.choice else "select"), "speaker_train/"+ref.speaker_group,
                      "truth_cardinality/"+str(len(truth))):
            groups[group].update(counts)
    if pending:
        raise ValueError(f"Missing {len(pending)} predictions, including {next(iter(pending))}")
    result = {name: metrics(counts) for name, counts in sorted(groups.items())}
    for task, by_class in classes.items():
        supported = [2*c["tp"]/(c["support"]+c["predicted"]) for c in by_class.values() if c["support"]]
        result["task/"+task]["choice"].update(macro_f1=mean(supported), supported_classes=len(supported))
    task_scores = [v["select"]["exact"] for k,v in result.items() if k.startswith("task/")]
    report = dict(results=result, macro_task_select_exact=mean(task_scores))
    if entities:
        report["entity_types"] = {
            k: dict(support=c["support"], predicted=c["predicted"], tp=c["tp"],
                    f1=ratio(2*c["tp"], c["support"]+c["predicted"]), member_brier=c["squared_error"]/c["n"])
            for k,c in sorted(entities.items())}
    return report


def train_speakers(root, view):
    speakers = defaultdict(set)
    if view not in EXTERNAL:
        for row in records(root / "train.jsonl.gz"):
            if row.get("speaker"):
                speakers[row["task"]].add(row["speaker"])
    return speakers
