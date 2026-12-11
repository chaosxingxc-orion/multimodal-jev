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


def verify(data, lock):
    files = json.loads(lock.read_bytes())["content_sha256"]
    for name, expected in files.items():
        if sha(data/name) != expected:
            raise ValueError("Single-step release differs: "+name)
    print("Verified",len(files),"frozen single-step files.")


def install(source, target):
    if target.exists():
        raise ValueError("Choose a new installation directory")
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage=Path(tmp)/"dataset"; stage.mkdir()
        copy_flat(source,stage/"data")
        engine=stage/"engine"; engine.mkdir()
        for name in ("build.py","resources.py","evaluate.py","train.py","harness.py","tracks.py","branch.py"):
            shutil.copyfile(HERE/name,engine/name)
        locks=engine/"locks"; locks.mkdir()
        split_specs=json.loads((HERE/"locks/splits.json").read_bytes())
        parts={part for split in split_specs for part in split["parts"]}
        for name in sorted(parts|{"sources.json","criteria.json","minds-labels.json","views.json","splits.json","tracks-v1.json"}):
            shutil.copyfile(HERE/"locks"/name,locks/name)
        shutil.copyfile(__file__,stage/"single_step_bundle.py")
        shutil.copyfile(HERE/"requirements.txt",stage/"requirements.txt")
        shutil.copyfile(HERE/"SINGLE-STEP-PACKAGE.md",stage/"README.md")
        info=dict(protocol="flat-v2",train=245543,dev=56631,test=124534,
                  content_sha256={p.name:sha(p) for p in sorted((stage/"data").iterdir())})
        (stage/"receipt.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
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
