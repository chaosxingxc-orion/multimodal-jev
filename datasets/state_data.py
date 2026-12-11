"""Rebuild the sealed TEST first. TRAIN construction requires the exact sealed TEST."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unicodedata
import re

import continuous_fdb
import continuous_test_sources
import continuous_zh_source
import slu_continuous
from continuous import content_hash
from decision_rules_v3 import ACTIONS, FACTS, PUBLIC_POLICY, RULES
from resources import ROOT, compact, load, locator, records, writer
from state_eval import supervision

VERSION = "continuous-v3"


def norm(text):
    return "".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC",text).casefold()))


def template(row):
    t = row["text"].casefold()
    if row.get("template"):
        return norm(row["template"])
    if row["source"] == "SLURP":
        t = re.sub(r"\[\s*([^:]+?)\s*:[^\]]*\]", r" slot\1 ",row["native"]["sentence_annotation"].casefold())
    if row["source"] == "CATSLU":
        for a in sorted((x for x in row["native"] if len(x)==3 and x[1] not in {"操作","对象"}),key=lambda x:-len(x[2])):
            if a[2]:
                t=t.replace(a[2].casefold(),"slot"+a[1])
    return norm(re.sub(r"\d+", "number",t))


def tokens(row):
    # Each channel has its own namespace. Text, templates, locator and byte hash are cross-source.
    yield ("audio",locator(row["audio"]))
    if row["audio"].get("sha256"):
        yield ("sha",row["audio"]["sha256"])
    yield ("text",norm(row["text"]))
    yield ("template",template(row))
    yield ("family",row["source"],str(row["family"]))
    if row["speaker"]:
        yield ("speaker",row["source"].split("/")[0],row["speaker"])


def annotate(r):
    if r["language"] not in {"en","zh"} or not norm(r["text"]) or not r["native"] or r["policy"] not in RULES:
        raise ValueError(f"Incomplete source evidence: {r['id']}")
    evidence = "spoken-condition" if r["source"] == "full-duplex-bench-v3" else "published-service-rule"
    if r.get("evidence"):
        evidence = r["evidence"]
    return dict(r, evidence=evidence, difficulty=5 if r["policy"]=="fdb-commute" else 4)


def test_candidates(data,cache):
    import continuous_magicdata
    yield from slu_continuous.test_rows(data,cache)
    yield from continuous_test_sources.test_rows(data)
    yield from continuous_zh_source.test_rows(cache)
    yield from continuous_magicdata.test_rows(cache)
    yield from continuous_fdb.test_rows(cache)


def ordered(rows):
    result = sorted((annotate(r) for r in rows),key=lambda r:r["id"])
    for field, keys in (("id",[r["id"] for r in result]), ("locator",[locator(r["audio"]) for r in result]),
                        ("family",[(r["source"],r["family"]) for r in result])):
        if len(set(keys)) != len(keys):
            raise ValueError(f"Repeated {field} within split")
    for r in result:
        supervision(r)
    return result


def describe(rows):
    h=hashlib.sha256()
    for r in rows:
        h.update((compact(r)+"\n").encode())
    return dict(requests=len(rows),content_sha256=h.hexdigest(),
                public_rules_sha256=hashlib.sha256(compact([FACTS,ACTIONS,RULES,PUBLIC_POLICY]).encode()).hexdigest(),
                languages=dict(Counter(r["language"] for r in rows)),
                source_counts=dict(Counter(r["source"] for r in rows)),
                policy_language=dict(sorted(Counter(r["policy"]+"/"+r["language"] for r in rows).items())),
                speakers_unknown=sum(not r["speaker"] for r in rows),
                distinct_source_speakers=len({(r["source"].split("/")[0],r["speaker"]) for r in rows if r["speaker"]}),
                templates=len({template(r) for r in rows}),evidence=dict(Counter(r["evidence"] for r in rows)))


def receipt(split):
    return load(ROOT / "locks" / f"state-{split}-v3.json")


def verified_rows(data,split):
    path = data / VERSION / (split+".jsonl.gz")
    expected = receipt(split)
    if content_hash(path) != expected["content_sha256"]:
        raise ValueError(f"Local {split} differs from the public lock")
    rows=list(records(path))
    if any(expected[k] != v for k,v in describe(rows).items()) or expected["roster"] != [r["id"] for r in rows]:
        raise ValueError("Population, roster or public decision rules differ from the frozen version")
    return rows


def audit(data):
    test, train = (verified_rows(data,split) for split in ("test","train"))
    if receipt("train")["locked_test_sha256"] != receipt("test")["content_sha256"]:
        raise ValueError("Incorrect parent test lock")
    report = {}
    for name in ("audio","sha","text","template","family","speaker"):
        a,b=({t for r in rows for t in tokens(r) if t[0]==name} for rows in (test,train))
        report[name] = dict(test_distinct=len(a),train_distinct=len(b),shared=len(a & b))
    if any(v["shared"] for v in report.values()):
        raise ValueError("Training/evaluation overlap found")
    return report


def build(data,cache,split):
    folder=data / VERSION
    folder.mkdir(parents=True,exist_ok=True)
    test = verified_rows(data,"test") if split=="train" else None
    expected=receipt(split)
    if test is not None and expected["locked_test_sha256"] != receipt("test")["content_sha256"]:
        raise ValueError("TRAIN was built against a different TEST")
    dest=folder / (split+".jsonl.gz")
    if dest.exists():
        return verified_rows(data,split)
    if split=="train":
        from state_train_sources import train_candidates
        items=train_candidates(data,cache,test)
    else:
        items=test_candidates(data,cache)
    rows=ordered(items)
    if describe(rows)["content_sha256"] != expected["content_sha256"]:
        raise ValueError(f"Rebuilt {split} differs from frozen rows")
    if test is not None:
        blocked={v for r in test for v in tokens(r)}
        if any(blocked.intersection(tokens(r)) for r in rows):
            raise ValueError("TRAIN intersects locked TEST")
    with TemporaryDirectory(dir=folder) as tmp:
        path=Path(tmp)/dest.name
        with writer(path) as emit:
            for row in rows:
                emit(row)
        path.replace(dest)
    return verified_rows(data,split)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split",choices=["test","train","audit"])
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--cache",type=Path,required=True)
    args=parser.parse_args()
    report = audit(args.data) if args.split=="audit" else describe(build(args.data,args.cache,args.split))
    print(json.dumps(report,ensure_ascii=False,indent=2))
