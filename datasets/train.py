"""Emit supervised single-criterion examples from training only."""
import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path

from resources import compact, load, records


def rank(seed, value):
    return hashlib.sha256((str(seed)+"/"+value).encode()).digest()


def sample(rows, seed, cap, overrides):
    groups=defaultdict(lambda: defaultdict(list))
    for r in rows:
        signature=",".join(sorted(r["positive"])) or "__NONE__"
        group="/".join((r["language"],r["task"],signature))
        groups[group][r["speaker"] or "__UNKNOWN__"].append(r)
    unknown=set(overrides)-set(groups)
    if unknown:
        raise ValueError("Unknown quota groups: "+str(sorted(unknown)))
    for group,voices in sorted(groups.items()):
        quota=overrides.get(group,cap)
        queues=deque(deque(sorted(voices[k],key=lambda r:rank(seed,r["id"])))
                     for k in sorted(voices,key=lambda k:rank(seed,k)))
        families=set()
        while queues and len(families)<quota:
            queue=queues.popleft()
            r=queue.popleft()
            if queue:
                queues.append(queue)
            if r["family"] in families:
                continue
            families.add(r["family"])
            yield r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--task",choices=("slurp","stop","entity","cats","minds","contact"))
    p.add_argument("--seed",type=int,default=12)
    p.add_argument("--per-group",type=int,help="Optional cap per language/task/positive signature")
    p.add_argument("--quotas",type=Path,help="Optional JSON overrides for --per-group")
    p.add_argument("--speaker-disjoint",action="store_true",help="Exclude unknown and same-source dev/test speaker IDs")
    a=p.parse_args()
    overrides=load(a.quotas) if a.quotas else {}
    if (a.per_group is not None and a.per_group<1) or (a.quotas and a.per_group is None):
        p.error("Quota overrides require a positive --per-group")
    if not isinstance(overrides,dict) or any(type(x)!=int or x<0 for x in overrides.values()):
        p.error("Quota overrides must be nonnegative integers")
    held=set()
    if a.speaker_disjoint:
        held={(r["task"],r["speaker"]) for split in ("dev","test") for r in records(a.data/(split+".jsonl.gz"))
              if r["speaker"] is not None}
    rows=(r for r in records(a.data/"train.jsonl.gz") if (not a.task or r["task"]==a.task)
          and (not a.speaker_disjoint or (r["speaker"] and (r["task"],r["speaker"]) not in held)))
    if a.per_group is not None:
        rows=sample(rows,a.seed,a.per_group,overrides)
    menus=load(a.data/"menus.json")
    with a.out.open("x",encoding="utf8") as out:
        for r in rows:
            for k,criterion in menus[r["menu"]].items():
                print(compact(dict(id=r["id"],audio=r["audio"],context=r["context"],criterion_id=k,
                                   criterion=criterion,label=int(k in r["positive"]))),file=out)


if __name__=="__main__":
    main()
