"""Freeze an extended evaluation population and rebuild its independent TRAIN."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import decision_rules_scale as rules
import scale_audio2tool
import scale_slurp
import scale_stop
import scale_zh
from continuous import content_hash
from resources import ROOT, compact, load, locator, records, writer
from state_data import norm, tokens, verified_rows as core_rows


VERSION=rules.VERSION
ALIASES={"scale_create_reminder":"create_reminder"}


def text_id(r):
    return (r["language"],norm(r["text"]))


def representatives(rows):
    chosen={}
    for r in rows:
        chosen.setdefault(text_id(r),r)
    return list(chosen.values())


def test_samples(data,cache):
    core=core_rows(data,"test")
    core_ids={r["id"] for r in core}
    by_audio={locator(r["audio"]):r for r in core}
    conflicts=Counter()
    for adapter in (scale_stop,scale_slurp,scale_zh,scale_audio2tool):
        for row in adapter.test_rows(data,cache):
            policy=ALIASES.get(row["policy"],row["policy"])
            if policy not in rules.RULES:
                raise ValueError("Unknown scale rule: "+policy)
            ref=locator(row["audio"])
            if ref in by_audio:
                if by_audio[ref]["policy"]!=policy:
                    raise ValueError("Conflicting goals on the same recording: "+ref)
                continue
            by_audio[ref]=dict(row,policy=policy,evidence="published-service-rule",difficulty=4)
    labels=defaultdict(set)
    for row in by_audio.values():
        labels[text_id(row)].add(row["policy"])
    rows=[]
    for row in by_audio.values():
        if len(labels[text_id(row)])>1 and row["id"] not in core_ids:
            conflicts[row["source"]]+=1
        else:
            rows.append(row)
    if len({r["id"] for r in rows})!=len(rows):
        raise ValueError("Duplicate submission IDs")
    return sorted(rows,key=lambda r:r["id"]),dict(conflicts)


def describe(rows):
    h=hashlib.sha256()
    for r in rows:
        h.update((compact(r)+"\n").encode())
    return dict(recordings=len(rows),texts=len({text_id(r) for r in rows}),
                content_sha256=h.hexdigest(),
                rules_sha256=hashlib.sha256(compact([rules.FACTS,rules.ACTIONS,rules.RULES,rules.PUBLIC_POLICY]).encode()).hexdigest(),
                languages=dict(Counter(r["language"] for r in rows)),
                language_texts=dict(Counter(r["language"] for r in representatives(rows))),
                policy_counts=dict(sorted(Counter(r["policy"] for r in rows).items())),
                sources=dict(sorted(Counter(r["source"] for r in rows).items())))


def lock(split):
    return load(ROOT/"locks"/f"scale-{split}-v1.json")


def split_audit(test,train):
    def channels(rows):
        keys=defaultdict(set)
        for row in rows:
            for channel,*value in tokens(row):
                keys[channel].add(tuple(value))
        return keys
    a,b=channels(test),channels(train)
    overlap={k:len(a[k] & b[k]) for k in sorted(a.keys() | b.keys())}
    if any(overlap.values()):
        raise ValueError(f"TRAIN overlaps the frozen TEST: {overlap}")
    return dict(overlap=overlap,test_unknown_speaker=sum(not r["speaker"] for r in test),
                train_unknown_speaker=sum(not r["speaker"] for r in train))


def read(data,split):
    path=data/VERSION/(split+".jsonl.gz")
    expected=lock(split)
    if content_hash(path)!=expected["content_sha256"]:
        raise ValueError("Scale population differs from lock")
    rows=list(records(path))
    if any(expected[k]!=v for k,v in describe(rows).items()):
        raise ValueError("Scale population breakdown or rules changed")
    return rows


def build(data,cache,split):
    folder=data/VERSION
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/(split+".jsonl.gz")
    test=read(data,"test") if split=="train" else None
    if test is not None and lock("train")["test_sha256"]!=lock("test")["content_sha256"]:
        raise ValueError("Wrong scale TEST for this TRAIN")
    if dest.exists():
        return read(data,split)
    if split=="test":
        rows,_=test_samples(data,cache)
    else:
        from scale_training import train_samples
        rows=train_samples(data,cache,test)
    if describe(rows)["content_sha256"]!=lock(split)["content_sha256"]:
        raise ValueError("Source population has changed")
    with TemporaryDirectory(dir=folder) as tmp:
        path=Path(tmp)/dest.name
        with writer(path) as emit:
            for r in rows:
                emit(r)
        path.replace(dest)
    return read(data,split)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=["test","train","audit"])
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--cache",type=Path,required=True)
    a=p.parse_args()
    if a.split=="audit":
        result=split_audit(read(a.data,"test"),read(a.data,"train"))
        if result!=lock("train")["split_audit"]:
            raise ValueError("Split audit differs from the receipt")
    else:
        result=describe(build(a.data,a.cache,a.split))
    print(json.dumps(result,indent=2))
