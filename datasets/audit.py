"""Check generated IDs, decisions and source separation against the release receipt."""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path

from resources import ROOT, compact, load, locator, records


def inspect(root):
    seen_ids=set()
    held=set()
    menus=load(root/"menus.json")
    speakers=defaultdict(set)
    unknown=Counter()
    counts=Counter()
    files={}
    for split in ("test","dev","train"):
        h=hashlib.sha256()
        for r in records(root/(split+".jsonl.gz")):
            if r["id"] in seen_ids or not set(r["positive"])<=menus[r["menu"]].keys():
                raise ValueError("Repeated ID or out-of-menu truth")
            seen_ids.add(r["id"])
            ref=locator(r["audio"])
            if split=="train" and ref in held:
                raise ValueError("Held-out audio in training")
            if split!="train":
                held.add(ref)
            group=split+"/"+r["task"]
            counts[group]+=1
            if r["speaker"] is None:
                unknown[group]+=1
            else:
                speakers[group].add(r["speaker"])
            h.update(compact(r).encode()+b"\n")
        files[split]=h.hexdigest()
    view_ids=defaultdict(set)
    families=defaultdict(set)
    grades=Counter()
    h=hashlib.sha256()
    for r in records(root/"difficulty.jsonl.gz"):
        v=r["view"]
        if not 1<=r["level"]<=5 or r["id"] in view_ids[v]:
            raise ValueError("Invalid or duplicate graded unit")
        view_ids[v].add(r["id"])
        families[v].add(r["family"])
        grades[(v,r["level"])]+=1
        h.update(compact(r).encode()+b"\n")
    if (view_ids["slurp-menu"]!=view_ids["slurp-choice"] or
        not view_ids["stop-branch"]<=view_ids["stop-choice"] or
        not view_ids["repair_choice"]<=view_ids["a2t-select"] or
        not view_ids["mmsu_speech_tasks"]<=view_ids["mmsu_full_reference"]):
        raise ValueError("Nested views disagree")
    files["difficulty"]=h.hexdigest()
    for file in ("menus","branches","restricted","counts"):
        files[file]=hashlib.sha256(compact(load(root/(file+".json"))).encode()).hexdigest()
    branches=Counter(len(r["branch_gold"]) for r in records(root/"stop-branch.jsonl.gz"))
    return dict(counts=dict(sorted(counts.items())), content_sha256=files,
                views={v:dict(level=l,units=n,families=len(families[v])) for (v,l),n in sorted(grades.items())},
                branch_child_cardinality={str(k):v for k,v in sorted(branches.items())},
                speaker_ids={k:len(speakers[k]) for k in sorted(counts)},
                speaker_missing={k:unknown[k] for k in sorted(counts)},
                train_test_speaker_intersection={t:len(speakers["test/"+t]&speakers["train/"+t])
                                                for t in sorted({k.split("/")[1] for k in counts})})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    a=p.parse_args()
    report=inspect(a.data)
    if report!=load(ROOT/"locks/receipt.json"):
        raise SystemExit("Release differs from the frozen receipt")
    print("Verified",sum(report["counts"].values()),"split records and all graded views.")
