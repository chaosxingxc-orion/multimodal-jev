"""Count verifiable serial supervision in existing TRAIN manifests. No model calls."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import decision_rules_scale
import decision_rules_v3
from action_only import read_test, worlds
from branch import branch_projection
from continuous import content_hash
from resources import ROOT, compact, load, locator, records


def stop_inventory(rows, branches, heldout, *, frozen):
    cardinality, parent_child = Counter(), Counter()
    single, strict, families, strict_families = set(), set(), set(), set()
    known_speakers = 0
    overlaps = Counter()
    for row in rows:
        if row["task"] != "stop":
            continue
        status, children = branch_projection(row, branches)
        if frozen and (status != "eligible" or children != row["branch_gold"]):
            raise ValueError(f"Official tree disagrees with the frozen branch in {row['id']}")
        if status != "eligible":
            continue
        cardinality[len(children)] += 1
        if len(children) != 1:
            continue
        audio = locator(row["audio"])
        root, = row["positive"]
        parent_child[root, children[0]] += 1
        single.add(audio)
        families.add(row["family"])
        known_speakers += int(bool(row["speaker"]))
        for key, value in (("audio", audio), ("family", row["family"]), ("text_key", row["text_key"])):
            if value is not None and value in heldout[key]:
                overlaps[key] += 1
        if row["native_label"].count("[IN:") == 2:
            strict.add(audio)
            strict_families.add(row["family"])
    return dict(child_cardinality=dict(cardinality), single_audio=len(single), single_families=len(families),
                strict_two_node_audio=len(strict), strict_families=len(strict_families),
                parent_child_types=len(parent_child), known_speaker_rows=known_speakers,
                heldout_overlap_rows={key: overlaps[key] for key in heldout}), single, strict


def audit(data, paper):
    locks = ROOT / "locks"
    track = data / "tracks-v1/dag-train.jsonl.gz"
    expected = load(locks / "tracks-v1.json")["files"]["dag-train"]["content_sha256"]
    if content_hash(track) != expected:
        raise ValueError("STOP TRAIN manifest differs from its frozen receipt")
    branches = load(data / "branches.json")
    base_hashes = load(locks / "receipt.json")["content_sha256"]
    if hashlib.sha256(compact(branches).encode("utf8")).hexdigest() != base_hashes["branches"]:
        raise ValueError("STOP child menus differ from the frozen menus")
    heldout = {key: set() for key in ("audio", "family", "text_key")}
    heldout_counts = {}
    for split in ("dev", "test"):
        strict = 0
        path = data / (split + ".jsonl.gz")
        if content_hash(path) != base_hashes[split]:
            raise ValueError(f"Unrecognized base {split} manifest")
        for row in records(path):
            if row["task"] == "stop":
                heldout["audio"].add(locator(row["audio"]))
                heldout["family"].add(row["family"])
                heldout["text_key"].add(row["text_key"])
                if row["native_label"].count("[IN:") == 2:
                    status, children = branch_projection(row, branches)
                    strict += int(status == "eligible" and len(children) == 1)
        heldout_counts[split] = strict
    inventory, frozen_single, frozen_strict = stop_inventory(records(track), branches, heldout, frozen=True)
    report = {"frozen_stop": inventory, "strict_two_node_heldout_rows": heldout_counts}
    if paper:
        for name in ("full-train", "balanced-train"):
            path = paper / name / "train.jsonl.gz"
            expected = load(path.with_name("receipt.json"))["output_sha256"][path.name]
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected file identity for {name}")
            summary, single, strict = stop_inventory(records(path), branches, heldout, frozen=False)
            summary["shared_single_audio"] = len(single & frozen_single)
            summary["shared_strict_audio"] = len(strict & frozen_strict)
            report[name] = summary
    for folder, lock, rules in (("continuous-v3", "state-train-v3", decision_rules_v3),
                                ("continuous-scale-v1", "scale-train-v1", decision_rules_scale)):
        path = data / folder / "train.jsonl.gz"
        if content_hash(path) != load(locks / (lock + ".json"))["content_sha256"]:
            raise ValueError(f"Unexpected TRAIN manifest for {folder}")
        depth = Counter()
        for row in records(path):
            paths = (rules.target_path(row["policy"], world) for world in (0, 1))
            depth[max(sum(bool(set(step) - rules.FACTS.keys()) for step in path) for path in paths)] += 1
        report[folder] = {"nonquery_decision_steps": dict(depth)}
    pilot = read_test(data)
    report["action-only-v1"] = dict(train=load(locks / "action-only-v1.json")["train_recordings"],
                                    test_recordings=len(pilot), test_paths=sum(1 for r in pilot for _ in worlds(r)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--single-step-package", type=Path, help="Also compare the local paper training manifests")
    args = parser.parse_args()
    print(json.dumps(audit(args.data, args.single_step_package), indent=2, sort_keys=True))
