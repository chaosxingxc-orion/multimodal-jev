"""Verify, rebuild or install the self-contained single-step paper dataset."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

FILES = ("train.jsonl.gz","dev.jsonl.gz","test.jsonl.gz","menus.json","restricted.json",
         "mmsu_full_reference.jsonl.gz","mmsu_speech_tasks.jsonl.gz","repair_choice.jsonl.gz")
HERE = Path(__file__).resolve().parent
ENGINE = HERE/"engine" if (HERE/"engine").is_dir() else HERE


def sha(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def copy_flat(source, out):
    out.mkdir()
    for name in FILES:
        shutil.copyfile(source / name,out / name)
    with gzip.open(source/"difficulty.jsonl.gz","rt",encoding="utf8") as src:
        with gzip.open(out/"difficulty.jsonl.gz","wt",encoding="utf8",newline="\n") as dst:
            for line in src:
                if json.loads(line)["view"] != "stop-branch":
                    dst.write(line)
    write_clean_slurp(source,out/"slurp_clean_test.jsonl.gz")


def write_clean_slurp(source, dest):
    reviewed=json.loads((ENGINE/"locks/slurp-clean-test-v7.json").read_bytes())["excluded_recordings"]
    exclusions={(int(group),name) for group,names in reviewed.items() for name in names}
    observed=set()
    groups=set()
    kept=0
    with gzip.open(source/"test.jsonl.gz","rb") as src, gzip.open(dest,"xb") as output:
        for line in src:
            r=json.loads(line)
            if r["task"]!="slurp":
                continue
            group=r["source_key"]
            member=Path(r["audio"]["member"]).name
            if str(group) in reviewed:
                if (group,member) not in exclusions or (group,member) in observed:
                    raise ValueError("Unexpected recording in excluded SLURP group")
                observed.add((group,member))
                continue
            groups.add(group)
            output.write(line)
            kept+=1
    if observed!=exclusions or len(observed)!=87 or len(groups)!=2947 or kept!=12991:
        raise ValueError("SLURP clean TEST roster differs from the publication protocol")


def verify(data, lock):
    receipt=json.loads(lock.read_bytes())
    files=receipt["content_sha256"]
    for name, expected in files.items():
        if sha(data/name) != expected:
            raise ValueError("Single-step release differs: "+name)
    for name,expected in receipt["protocol_sha256_lf"].items():
        content=(lock.parent/name).read_text(encoding="utf8").encode("utf8")
        if hashlib.sha256(content).hexdigest()!=expected:
            raise ValueError("Single-step protocol differs: "+name)
    print("Verified",len(files),"data files and",len(receipt["protocol_sha256_lf"]),"protocol files.")


def install(source, target):
    if target.exists():
        raise ValueError("Choose a new installation directory")
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/"dataset"; stage.mkdir()
        copy_flat(source,stage/"data")
        engine=stage/"engine"; engine.mkdir()
        for name in ("build.py","resources.py","evaluate.py","unified.py","test_unified.py","train.py","harness.py","tracks.py","branch.py"):
            shutil.copyfile(ENGINE/name,engine/name)
        locks=engine/"locks"; locks.mkdir()
        split_specs=json.loads((ENGINE/"locks/splits.json").read_bytes())
        parts={part for split in split_specs for part in split["parts"]}
        for name in sorted(parts|{"sources.json","criteria.json","minds-labels.json","views.json","splits.json","tracks-v1.json","slurp-clean-test-v7.json"}):
            shutil.copyfile(ENGINE/"locks"/name,locks/name)
        shutil.copyfile(__file__,stage/"single_step_bundle.py")
        shutil.copyfile(HERE/"requirements.txt",stage/"requirements.txt")
        packaged=ENGINE!=HERE
        shutil.copyfile(HERE/("README.md" if packaged else "SINGLE-STEP-PACKAGE.md"),stage/"README.md")
        shutil.copyfile(HERE/("TASK.md" if packaged else "SINGLE-STEP-TASK.md"),stage/"TASK.md")
        shutil.copyfile(HERE/("receipt.json" if packaged else "locks/flat-unified-v1.json"),stage/"receipt.json")
        verify(stage/"data",stage/"receipt.json")
        stage.rename(target)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["install","verify","rebuild"])
    p.add_argument("--base",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--cache",type=Path)
    a=p.parse_args()
    if a.action=="install":
        if not a.base or not a.out:
            p.error("install requires --base and --out")
        install(a.base,a.out)
    elif a.action=="verify":
        verify(a.base or HERE/"data", HERE/"receipt.json")
    else:
        if not a.cache or not a.out or a.out.exists():
            p.error("rebuild requires --cache and a new --out directory")
        sys.path.insert(0,str(HERE/"engine"))
        from build import build
        from resources import metadata
        metadata(a.cache)
        a.out.parent.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=a.out.parent) as temp:
            root=Path(temp)/"base";root.mkdir()
            build(a.cache,root)
            flat=Path(temp)/"flat";copy_flat(root,flat)
            verify(flat,HERE/"receipt.json")
            flat.rename(a.out)
