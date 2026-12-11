"""Rebuild the frozen Spoken JEV release from public annotations and selection keys."""
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile
import tempfile
import unicodedata

import pyarrow.parquet as pq

from resources import ROOT, compact, digest, load, locator, records
from branch import intents, menus_from_train

CHOICE_SUITES = {"mmsu_full_reference", "mmsu_speech_tasks", "repair_choice"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf8")


def key(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def normalized(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


@contextmanager
def writer(path):
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as out:
        yield lambda row: out.write(compact(row).encode("utf8") + b"\n")


def readers(cache, name, task):
    path = cache / name
    if task == "stop":
        with tarfile.open(path) as archive:
            result = {}
            for member in archive.getmembers():
                if member.name.endswith(".parse"):
                    stem = member.name[:-6]
                    if not re.fullmatch(r"low_resource_splits/(held_in|held_out_reminder|held_out_weather)_(train|eval|test)", stem):
                        continue
                    label = archive.extractfile(member).read().decode().splitlines()
                    text = archive.extractfile(stem + ".ltr").read().decode().splitlines()
                    result[stem] = list(zip(label, text, strict=True))
            return result
    if task == "cats":
        with tarfile.open(path, "r|*") as archive:
            return {m.name.removeprefix("./"): json.load(archive.extractfile(m)) for m in archive
                    if m.isfile() and m.name.endswith("/train.json")}
    if task == "entity":
        return dict(line.split(maxsplit=1) for line in path.read_text("utf8").splitlines() if line.strip())
    if task == "minds":
        return pq.read_table(path, columns=["intent_class", "transcription", "path"]).to_pylist()
    if task == "a2t":
        return load(path)
    with path.open(encoding="utf8") as f:
        entries = list(map(json.loads, f))
    if task == "slurp":
        return {(r["slurp_id"], rec["file"]): r for r in entries for rec in r["recordings"]}
    return entries


def adapt(shard, item, raw, menus, repair_ids):
    row, index, audio, speaker = item
    task = shard["task"]
    menu = task
    context = {}
    details = {}
    repair = None
    ident = f"{shard['native_file']}#{row}"
    if task == "slurp":
        o = raw[index, audio["member"].split("/")[-1]]
        label, positive, family = o["intent"], [o["scenario"] + "/" + o["action"]], str(o["slurp_id"])
        text = o["sentence"]
    elif task == "stop":
        label, ltr = raw[index[0]][index[1]]
        text = ltr.replace(" ", "").replace("|", " ")
        positive = [re.match(r"^\[IN:([^\s\]]+)", label.strip())[1]]
        family = normalized(text)
    elif task == "minds":
        o = raw[index]
        if audio["path"] != o["path"]:
            raise ValueError("MInDS row mismatch")
        label = o["intent_class"]
        positive = [menus["_minds_labels"][str(label)]]
        family = text = o["transcription"]
    elif task == "entity":
        tagged = raw[index]
        label = {k: int(a in tagged and b in tagged) for k, (a, b) in
                 {"PER": "[]", "LOC": "()", "ORG": "<>"}.items()}
        positive = sorted(k for k in label if label[k])
        text = tagged.translate(str.maketrans("", "", "[]()<>"))
        family = text
        details["source_annotation"] = tagged
    elif task == "cats":
        o = raw[index[0]][index[1]]["utterances"][0]
        label = o["semantic"]
        positive = sorted({triple[1] for triple in label if len(triple) >= 2})
        family = text = o["manual_transcript"]
    elif task == "contact":
        o = raw[index]
        user, reply = o["turns"][:2]
        if not audio["url"].endswith(user["audio"]):
            raise ValueError("Contact audio mismatch")
        label = reply["tool_call"]
        query = label["arguments"]["query"]
        positive = [query if query in menus[menu] else "__OTHER__"]
        family = Path(user["audio"]).stem.split("_")[0]
        text = ""
    elif task == "speechfc":
        o = raw[index]
        label = json.loads(o["ground_truth"])
        defs = {}
        for fn in json.loads(o["function"]):
            spec = fn.get("function", fn)
            defs[spec["name"]] = compact(spec)
        menu = "fc-" + hashlib.sha256(compact(defs).encode()).hexdigest()[:20]
        menus[menu] = defs
        calls = label if isinstance(label, list) else [label]
        positive = sorted({n for call in calls for n in call})
        if o.get("time"):
            context["time"] = o["time"]
        family = text = o["utterance"]
    elif task == "a2t":
        o = raw[index]
        label = {k: o[k] for k in ("expected_tool_call", "extracted_params", "additional_tool_calls") if k in o}
        calls = [label["expected_tool_call"]] + (label.get("additional_tool_calls") or [])
        positive = sorted({c.partition("(")[0].strip() for c in calls})
        family = f"{o['tier']}/{o['query_idx']}"
        text = o["query"]
        if o["tier"] == "tier6_correction" and o["id"] in repair_ids:
            def display(call):
                node = ast.parse(call, mode="eval").body
                args = {arg.arg: ast.literal_eval(arg.value) for arg in node.keywords}
                return json.dumps({"function": node.func.id, "arguments": args}, sort_keys=True, ensure_ascii=False)
            old, new = map(display, (o["original_tool_call"], o["expected_tool_call"]))
            options = tuple(sorted((old, new)))
            repair = dict(id=ident, audio=audio, language="en",
                          question="Which complete call matches the speaker's final request?",
                          choices=dict(zip("AB", options)), gold=new,
                          menu_id=hashlib.sha256(json.dumps(options).encode()).hexdigest()[:20],
                          query_idx=o["query_idx"], speaker=speaker, official_id=o["id"],
                          original_tool_call=o["original_tool_call"], expected_tool_call=o["expected_tool_call"],
                          extracted_params=o["extracted_params"], correction_type=o["correction_type"])
    else:
        raise ValueError(task)
    r = dict(id=ident, language=shard["language"], speaker=speaker, audio=audio, native_label=label,
             context=context, menu=menu, positive=positive, choice=task not in {"entity", "cats"} and len(positive)==1,
             task=task, family=key([task, family]), text_key=key(normalized(text)) if normalized(text) else None,
             source=shard["source"], source_key=index, **details)
    return r, repair


def level(view):
    if view == "stop-branch":
        return 4
    if view == "slurp-menu":
        return 3
    return 2 if view.endswith("-select") else 1


def view_for(task):
    return task + ("-choice" if task in {"slurp", "stop"} else "-select")


def evidence_tag(r):
    if r["task"] == "a2t":
        return r["source"].split("/")[-1].split(".")[0]
    return {"stop": "root_only", "slurp": "primary_intent", "speechfc": "function_set",
            "entity": "entity_presence"}.get(r["task"], r["task"])


def build(cache, out):
    configs = load(ROOT / "locks/splits.json")
    specs = load(ROOT / "locks/sources.json")
    for name, spec in specs.items():
        if digest(cache / name) != spec["sha256"]:
            raise ValueError(f"Source checksum mismatch: {name}")
    menus = load(ROOT / "locks/criteria.json")
    menus["_minds_labels"] = load(ROOT / "locks/minds-labels.json")
    views = load(ROOT / "locks/views.json")
    repairs = []
    groups = Counter()
    sizes = Counter()
    known_audio = set()
    known_text = set()
    known_family = set()
    audit = Counter()
    restricted = sorted(menus["slurp"], key=lambda k: hashlib.sha256(("RC1/"+k).encode()).digest())[:len(menus["slurp"])//2]
    restricted_set = set(restricted)
    (out/"restricted.json").write_text(compact(restricted), encoding="utf8")
    with ExitStack() as stack:
        levels = stack.enter_context(writer(out/"difficulty.jsonl.gz"))
        def classify(view, r, tag, language, family):
            grade = level(view)
            levels(dict(view=view,id=r["id"],level=grade,evidence=tag,language=language,family=family))
            groups[(view, grade)] += 1
        with writer(out/"mmsu_full_reference.jsonl.gz") as full, writer(out/"mmsu_speech_tasks.jsonl.gz") as speech:
            hashes = {v: hashlib.sha256() for v in ("mmsu_full_reference","mmsu_speech_tasks")}
            for name in sorted(s for s in specs if s.startswith("mmsu/")):
                n = 0
                for batch in pq.ParquetFile(cache/name).iter_batches(batch_size=20):
                    for o in batch.to_pylist():
                        audio = dict(shard=specs[name]["url"],row=n,sha256=hashlib.sha256(o["audio"]["bytes"]).hexdigest())
                        options = {k.upper():o["choice_"+k] for k in "abcd" if o["choice_"+k]}
                        r = dict(id=o["id"], question=o["question"], choices=options, gold=o["answer_gt"],
                                 task=o["task_name"], group=o["category"], audio=audio)
                        for view, emit in [("mmsu_full_reference",full),("mmsu_speech_tasks",speech)]:
                            if view=="mmsu_speech_tasks" and r["task"] not in views["MMSU_tasks"]:
                                continue
                            hashes[view].update(canonical(r)+b"\n")
                            classify(view,r,r["task"],"unverified",audio["sha256"])
                            emit(r)
                        known_audio.add(audio["sha256"])
                        n += 1
            if any(h.hexdigest()!=views[v] for v,h in hashes.items()):
                raise ValueError("MMSU roster drift")
        for split in ("test","dev","train"):
            raw = None
            last = None
            with writer(out/(split+".jsonl.gz")) as emit:
                for sh in (s for s in configs if s["split"]==split):
                    if last != sh["source"]:
                        raw = readers(cache,sh["source"],sh["task"])
                        last = sh["source"]
                    h = hashlib.sha256()
                    count = 0
                    for part in sh["parts"]:
                        with gzip.open(ROOT/"locks"/part,"rt",encoding="utf8") as f:
                            picks = json.load(f)
                        for item in picks:
                            r, repair = adapt(sh,item,raw,menus,views["repair_ids"])
                            h.update(canonical([r[k] for k in ("id","language","speaker","audio","native_label",
                                                               "context","menu","positive","choice")])+b"\n")
                            count += 1
                            keys = {locator(r["audio"])}
                            if r["audio"].get("sha256"):
                                keys.add(r["audio"]["sha256"])
                            txt = (r["task"],r["text_key"])
                            if split=="train" and (keys & known_audio or r["family"] in known_family or
                                                    (r["text_key"] and txt in known_text)):
                                audit[r["task"]] += 1
                                continue
                            if split!="train":
                                known_audio.update(keys)
                                known_family.add(r["family"])
                                if r["text_key"]:
                                    known_text.add(txt)
                            if split=="test":
                                view = view_for(r["task"])
                                classify(view,r,evidence_tag(r),r["language"],r["family"])
                                if r["task"]=="slurp":
                                    tag = "retained" if restricted_set.intersection(r["positive"]) else "removed"
                                    classify("slurp-menu",r,tag,r["language"],r["family"])
                            if repair is not None:
                                repairs.append(repair)
                            emit(r)
                            sizes[(split,r["task"],r["language"])] += 1
                    if h.hexdigest()!=sh["gold_sha256"] or count!=sh["n"]:
                        raise ValueError("Frozen annotation/locator differs: "+sh["native_file"])
        repairs.sort(key=lambda r:r["official_id"])
        if hashlib.sha256(b"".join(canonical(r)+b"\n" for r in repairs)).hexdigest()!=views["repair_choice"]:
            raise ValueError("Correction roster drift")
        with writer(out/"repair_choice.jsonl.gz") as emit:
            for r in repairs:
                classify("repair_choice",r,"repair_final_arguments","en",str(r["query_idx"]))
                emit(r)
        branches = menus_from_train(out/"train.jsonl.gz")
        (out/"branches.json").write_text(compact(branches), encoding="utf8")
        branch_population = Counter()
        with writer(out/"stop-branch.jsonl.gz") as emit:
            for r in records(out/"test.jsonl.gz"):
                if r["task"] != "stop":
                    continue
                parent, children = intents(r["native_label"])
                if parent not in branches:
                    branch_population["parent_without_two_train_options"] += 1
                elif not set(children) <= branches[parent].keys():
                    branch_population["child_outside_train_menu"] += 1
                else:
                    branch_population["eligible"] += 1
                    classify("stop-branch",r,"root_to_child","en",r["family"])
                    emit(dict(r,branch_gold=children))
    menus.pop("_minds_labels")
    (out/"menus.json").write_text(compact(menus),encoding="utf8")
    stats=dict(counts={"/".join(k):v for k,v in sizes.items()},
               levels={v:{"level":l,"units":n} for (v,l),n in groups.items()},
               train_exclusions=dict(audit),branch_population=branch_population,
               train_pool_before_filter=sum(s["n"] for s in configs if s["split"]=="train"))
    (out/"counts.json").write_text(json.dumps(stats,indent=2),encoding="utf8")
    return stats


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.out.exists():
        p.error("Choose a new output directory")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        stage=Path(tmp)/"release"
        stage.mkdir()
        build(a.cache, stage)
        stage.rename(a.out)
