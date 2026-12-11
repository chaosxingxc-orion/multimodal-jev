"""Build or verify the two primary test tracks and STOP DAG supervision."""
import argparse
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
from pathlib import Path
import tempfile

from branch import branch_projection
from resources import ROOT, compact, load, locator, records, writer


VERSION = "tracks-v1"
CORE_VIEWS = {
    "single-step": ("slurp-choice", "stop-choice", "a2t-select", "speechfc-select", "entity-select"),
    "flat-v2": ("slurp-choice", "stop-choice", "a2t-select", "speechfc-select", "entity-select"),
    "dag": ("stop-branch",),
}
FILES = ("single-step-test", "dag-test", "dag-train", "dag-dev")


def test_path(root, track, view):
    if view not in CORE_VIEWS[track]:
        raise ValueError(f"{view} is not a primary view of {track}")
    if track == "flat-v2":
        return root / "test.jsonl.gz"
    return root / VERSION / f"{track}-test.jsonl.gz"


def write_partitions(root, dest):
    branches = load(root / "branches.json")
    with ExitStack() as stack:
        emit = {name: stack.enter_context(writer(dest / (name + ".jsonl.gz"))) for name in FILES}
        for split in ("test", "train", "dev"):
            for row in records(root / (split + ".jsonl.gz")):
                if row["task"] == "stop":
                    status, children = branch_projection(row, branches)
                    if status == "eligible":
                        emit["dag-" + split](dict(row, branch_gold=children))
                        continue
                if split == "test":
                    emit["single-step-test"](row)


def inspect(folder):
    report = {}
    test_sets = []
    for name in FILES:
        h = hashlib.sha256()
        tasks, languages, cardinality = Counter(), Counter(), Counter()
        ids, audio, families = set(), set(), set()
        for row in records(folder / (name + ".jsonl.gz")):
            ident = row["id"]
            if ident in ids:
                raise ValueError(f"Duplicate ID in {name}: {ident}")
            ids.add(ident)
            audio.add(locator(row["audio"]))
            families.add(row["family"])
            tasks[row["task"]] += 1
            languages[row["language"]] += 1
            if "branch_gold" in row:
                cardinality[str(len(row["branch_gold"]))] += 1
            h.update(compact(row).encode("utf8") + b"\n")
        report[name] = dict(rows=len(ids), audio_locators=len(audio), families=len(families),
                            tasks=dict(tasks), languages=dict(languages), content_sha256=h.hexdigest())
        if cardinality:
            report[name]["child_cardinality"] = dict(cardinality)
        if name.endswith("-test"):
            test_sets.append((ids, audio, families))
    overlap = [len(a & b) for a, b in zip(*test_sets)]
    if overlap[0] or overlap[1]:
        raise ValueError("Test tracks share a source ID or audio locator")
    return dict(version=VERSION, files=report,
                test_overlap=dict(zip(("ids", "audio_locators", "families"), overlap)))


def verify(root, folder):
    report = inspect(folder)
    if report != load(ROOT / "locks" / (VERSION + ".json")):
        raise ValueError("Track files differ from the frozen receipt")
    with gzip.open(root / "stop-branch.jsonl.gz", "rb") as original:
        if hashlib.file_digest(original, "sha256").hexdigest() != report["files"]["dag-test"]["content_sha256"]:
            raise ValueError("DAG test differs from the original branch view")
    return report


def build_tracks(root):
    dest = root / VERSION
    if dest.exists():
        return verify(root, dest)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / VERSION
        stage.mkdir()
        write_partitions(root, stage)
        report = verify(root, stage)
        try:
            stage.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
            return verify(root, dest)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = verify(args.data, args.data / VERSION) if args.check else build_tracks(args.data)
    print(compact({key: meta["rows"] for key, meta in result["files"].items()}))
