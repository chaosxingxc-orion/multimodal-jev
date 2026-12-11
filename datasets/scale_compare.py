"""Paired differences on the fixed roster, clustered by normalized spoken request."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, stdev

from resources import records
from scale_data import read, representatives, text_id


def binary_file(path,expected):
    values={}
    for r in records(path):
        if r["id"] in values or type(r["correct"]) is not int or r["correct"] not in (0,1):
            raise ValueError("Malformed or duplicate correctness outcome")
        values[r["id"]]=r["correct"]
    if values.keys()!=expected:
        raise ValueError("Submissions must cover exactly the same frozen test IDs")
    return values


def summarize(groups):
    deltas=[mean(x) for x in groups.values()]
    n=len(deltas)
    delta=mean(deltas)
    half=1.96*stdev(deltas)/math.sqrt(n) if n>1 else None
    return dict(text_groups=n,recordings=sum(map(len,groups.values())),difference_b_minus_a=delta,
                approximate_95_interval=[max(-1,delta-half),min(1,delta+half)] if half is not None else None,
                b_wins=sum(x>0 for x in deltas),a_wins=sum(x<0 for x in deltas),
                tied=sum(x==0 for x in deltas))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--a",required=True,type=Path)
    p.add_argument("--b",required=True,type=Path)
    p.add_argument("--population",choices=["scale","scale-text"],default="scale")
    p.add_argument("--out",required=True,type=Path)
    cfg=p.parse_args()
    rows=read(cfg.data,"test")
    if cfg.population=="scale-text":
        rows=representatives(rows)
    ids={r["id"] for r in rows}
    a,b=binary_file(cfg.a,ids),binary_file(cfg.b,ids)
    groups=defaultdict(lambda:defaultdict(list))
    for r in rows:
        for tag in ("overall","language/"+r["language"],"policy/"+r["policy"]):
            groups[tag][text_id(r)].append(b[r["id"]]-a[r["id"]])
    with cfg.out.open("x",encoding="utf8") as f:
        json.dump({k:summarize(v) for k,v in groups.items()},f,indent=2)
