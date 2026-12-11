"""Official SLURP sentences with grouped readings and source-level sampling."""

import argparse
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import slurp_coverage as coverage
import slurp_grounded_frames as grounded
import slurp_parallel as source
from continuous import content_hash
from resources import ROOT, compact, digest, load, records, writer
from slu_continuous import official
from slurp_parallel_frames import blind

VERSION = "slurp-diversity-v5"
LOCK = ROOT / "locks" / (VERSION + ".json")
SYNTH = "https://zenodo.org/records/4274930/files/slurp_synth.tar.gz"


def features(row):
    tokens = row["native"]["tokens"]
    spans = sorted((tuple(e["span"]), e["type"]) for e in row["native"]["entities"])
    tags = defaultdict(list)
    for ids, label in spans:
        for i in ids:
            tags[i].append((ids, label))
    template = []
    for i, word in enumerate(tokens):
        if i not in tags:
            template.append(source.norm(word))
        else:
            template.extend("{" + t + "}" for ids, t in tags[i] if i == ids[0])
    return {"template": " ".join(template), "signature": sorted(t for _, t in spans)}


def targets(raw):
    return {"I." + raw["scenario"] + "/" + raw["action"], *("S." + e["type"] for e in raw["entities"])}


def word_keys(raw):
    return {
        ("sentence", source.norm(raw["sentence"])),
        ("tokens", source.norm(" ".join(t["surface"] for t in raw["tokens"]))),
    }


def row_targets(row):
    return {"I." + row["reference"]["intent"], *("S." + s[0] for s in row["reference"]["slots"])}


def make_source(raw, split, readings):
    tokens = {t["id"]: t["surface"] for t in raw["tokens"]}
    pairs = sorted({(e["type"], source.norm(" ".join(tokens[i] for i in e["span"]))) for e in raw["entities"]})
    first = readings[0]
    base = {
        "id": f"SLURP/{split}/{raw['slurp_id']}",
        "source_id": raw["slurp_id"],
        "split": split,
        "language": "en",
        "intent": raw["scenario"] + "/" + raw["action"],
        "audio": first["audio"],
        "speaker": first["speaker"],
        "bindings": pairs,
        "native": {
            **{
                k: raw[k]
                for k in ("intent", "scenario", "action", "sentence", "sentence_annotation", "entities")
            },
            "tokens": [tokens[i] for i in range(len(tokens))],
        },
    }
    row = grounded.make_row(
        base, cues=coverage.CUES, single_omission=coverage.SINGLE, linked_roles=coverage.LINKS
    )
    row.update(
        readings=readings,
        semantics=features(row),
        business=bool(pairs) and base["intent"] in coverage.ACTION_INTENTS,
    )
    return row


def recording_quality(rec, entities):
    if source.correct_recording(rec, bool(entities)):
        return "strict"
    if entities and rec.get("ent_wer") == 0 and rec.get("wer") is not None:
        return "entity_exact"
    return "publisher_correct"


def ambiguous_channels(raw):
    """Both microphones from one capture must agree on the source, even across splits."""
    stems = defaultdict(set)
    for split, rows in raw.items():
        for r in rows:
            for j in r["recordings"]:
                stem = j["file"].removesuffix(".flac").removesuffix("-headset")
                stems[stem].add((split, r["slurp_id"]))
    return {stem for stem, sources in stems.items() if len(sources) > 1}


def human_readings(raw, meta, split, owners, unique, allow_publisher=False):
    result = []
    for rec in raw["recordings"]:
        name = rec["file"]
        details = meta[name]
        speaker = details.get("usrid")
        group = source.speaker_group(speaker)
        if owners.get(group) != split or unique[name] != 1 or rec["status"] != "correct":
            continue
        quality = recording_quality(rec, raw["entities"])
        if quality == "publisher_correct" and not allow_publisher:
            continue
        result.append(
            {
                "speaker": speaker,
                "group": group,
                "event": str(details["recid"]),
                "channel": "close" if name.endswith("-headset.flac") else "distant",
                "quality": quality,
                "wer": rec["wer"],
                "ent_wer": rec.get("ent_wer"),
                "audio": {"archive": source.AUDIO, "archive_bytes": 3918185662, "member": "slurp_real/" + name},
            }
        )
    return sorted(result, key=lambda a: (a["quality"] != "strict", a["audio"]["member"]))


def synthetic_readings(raw, mirror, unique):
    if not mirror or any(
        raw[k] != mirror[k]
        for k in ("intent", "scenario", "action", "sentence", "tokens", "entities", "sentence_annotation")
    ):
        return []
    return [
        {
            "speaker": None,
            "group": None,
            "event": None,
            "channel": "synthetic",
            "quality": "official_tts",
            "audio": {"archive": SYNTH, "archive_bytes": 2839670545, "member": "slurp_synth/" + r["file"]},
        }
        for r in sorted(mirror["recordings"], key=lambda x: x["file"])
        if r["status"] == "synthetic" and r.get("wer") == 0 and unique[r["file"]] == 1
    ]


def owners_for(raw, metadata):
    roles = defaultdict(set)
    for s, rows in raw.items():
        for r in rows:
            for j in r["recordings"]:
                user = metadata[str(r["slurp_id"])]["recordings"][j["file"]].get("usrid")
                roles[source.speaker_group(user)].add(s)
    return source.speaker_owners(roles)


def reserve_speakers(raw, metadata, owners, unique, excluded, train_cost):
    """Fill native evaluation label gaps with whole speakers before choosing TRAIN audio."""
    changes = {}
    for split in ("devel", "test"):
        by_speaker = defaultdict(set)
        broad = defaultdict(set)
        target = set()
        for r in raw[split]:
            if (split, r["slurp_id"]) in excluded:
                continue
            labels = targets(r)
            target.update(labels)
            for rec in r["recordings"]:
                name = rec["file"]
                g = source.speaker_group(metadata[str(r["slurp_id"])]["recordings"][name].get("usrid"))
                if not g or unique[name] != 1 or rec["status"] != "correct":
                    continue
                broad[g].update(labels)
                if recording_quality(rec, r["entities"]) != "publisher_correct":
                    by_speaker[g].update(labels)
        for pool in (by_speaker, broad):
            available = set().union(*(ts for g, ts in pool.items() if owners.get(g) == split))
            missing = target - available
            while missing:
                eligible = [g for g, ts in pool.items() if owners.get(g) == "train" and ts & missing]
                if not eligible:
                    break
                g = min(eligible, key=lambda k: (-len(pool[k] & missing), train_cost[k], k))
                changes[g] = {
                    "old": "train",
                    "new": split,
                    "labels": sorted(pool[g] & missing),
                    "v4_train_recordings": train_cost[g],
                }
                owners[g] = split
                missing -= pool[g]
    return changes


def collect(cache, previous, train_cost):
    raw = {s: list(records(official(cache, "SLURP/" + s + ".jsonl"))) for s in source.SPLITS}
    synth = list(records(official(cache, "SLURP/train_synthetic.jsonl")))
    synth_ids = Counter(r["slurp_id"] for r in synth)
    synth_by_id = {r["slurp_id"]: r for r in synth if synth_ids[r["slurp_id"]] == 1}
    syn_files = Counter(j["file"] for r in synth for j in r["recordings"])
    real_files = Counter(j["file"] for rows in raw.values() for r in rows for j in r["recordings"])
    conflicts = ambiguous_channels(raw)
    blocked_sources = defaultdict(set)
    for split, rows in raw.items():
        for r in rows:
            for j in r["recordings"]:
                if j["file"].removesuffix(".flac").removesuffix("-headset") in conflicts:
                    real_files[j["file"]] = 0
                    blocked_sources[split].add(r["slurp_id"])
    metadata = load(cache / "SLURP/metadata.json")
    excluded = {(r["split"], r["slurp_id"]) for r in records(cache / "SLURP/exclusions-v7.jsonl")}
    owners = owners_for(raw, metadata)
    changes = reserve_speakers(raw, metadata, owners, real_files, excluded, train_cost)
    result = {}
    locked_words = {
        key: s for s, rows in raw.items() for r in rows if r["slurp_id"] in previous[s] for key in word_keys(r)
    }
    reserved_ids, reserved_words = set(), set()
    for split in source.SPLITS:
        prior = previous[split]
        rows = sorted(raw[split], key=lambda r: r["slurp_id"] not in prior)
        accepted, pending, seen = [], [], set()
        for r in rows:
            sid = r["slurp_id"]
            words = word_keys(r)
            if (
                sid in reserved_ids
                or words & reserved_words
                or words & seen
                or (split, sid) in excluded
                or any(locked_words.get(w, split) != split for w in words)
            ):
                continue
            human = human_readings(r, metadata[str(sid)]["recordings"], split, owners, real_files)
            if human:
                accepted.append(make_source(r, split, human))
                seen.update(words)
            else:
                pending.append(r)
        available = set().union(*(row_targets(r) for r in accepted))
        missing = set().union(*(targets(r) for r in rows)) - available
        for r in pending:
            words = word_keys(r)
            if words & seen or (split != "train" and not (targets(r) & missing)):
                continue
            readings = []
            if split != "train":
                readings = human_readings(
                    r, metadata[str(r["slurp_id"])]["recordings"], split, owners, real_files, True
                )
            elif ("train_synthetic", r["slurp_id"]) not in excluded:
                readings = synthetic_readings(r, synth_by_id.get(r["slurp_id"]), syn_files)
            if readings:
                accepted.append(make_source(r, split, readings))
                seen.update(words)
        if split != "train" and not prior <= ({r["source_id"] for r in accepted} | blocked_sources[split]):
            raise ValueError("Missing v4 source: " + split)
        grounded.assign_cases(accepted, VERSION)
        result[split] = accepted
        reserved_ids.update(r["slurp_id"] for r in rows)
        reserved_words.update(("sentence", source.norm(r["sentence"])) for r in rows)
        reserved_words.update(seen)
    return raw, result, changes, conflicts


def hierarchy(row):
    """A take recorded by two microphones is one event. TTS identity is unknown."""
    tree = defaultdict(lambda: defaultdict(list))
    for a in row["readings"]:
        tree[a["group"]][a["event"]].append(a)
    return tree


def reading_weights(row):
    tree = hierarchy(row)
    return {
        a["audio"]["member"]: 1 / (len(tree) * len(events) * len(channels))
        for events in tree.values()
        for channels in events.values()
        for a in channels
    }


def keys(row):
    intent = row["reference"]["intent"]
    signature = (intent, tuple(row["semantics"]["signature"]))
    return signature, (intent, row["semantics"]["template"])


def weights(rows):
    """Mix class-balanced source selection with intent / signature / wording sampling."""
    base = {r["id"]: r["probability"] for r in coverage.sampling_weights(rows)}
    templates = defaultdict(Counter)
    signatures = defaultdict(set)
    for r in rows:
        sig, temp = keys(r)
        signatures[sig[0]].add(sig)
        templates[sig][temp] += 1
    for r in rows:
        sig, temp = keys(r)
        structural = 1 / (
            len(signatures) * len(signatures[sig[0]]) * len(templates[sig]) * templates[sig][temp]
        )
        yield {
            "id": r["id"],
            "probability": (base[r["id"]] + structural) / 2,
            "reading_probability": reading_weights(r),
        }


def summarize(rows, train_keys):
    sigs, temps = zip(*(keys(r) for r in rows)) if rows else ((), ())
    takes = [a for r in rows for a in r["readings"]]
    humans = [a for a in takes if a["group"] is not None]
    events = {(a["group"], a["event"]) for a in humans}
    distinct = {a["group"] for a in humans}
    codes = Counter(a["speaker"].split("-")[0] for a in humans)
    frame_forms = defaultdict(set)
    for r in rows:
        if r["reference"]["slots"]:
            frame_forms[compact(r["reference"])].add(r["semantics"]["template"])
    return {
        "sentences": len(rows),
        "recordings": len(takes),
        "human_speakers": len(distinct),
        "human_events": len(events),
        "business_sentences": sum(r["business"] for r in rows),
        "zero_slot_sentences": sum(not r["reference"]["slots"] for r in rows),
        "synthetic_only_sentences": sum(
            all(a["quality"] == "official_tts" for a in r["readings"]) for r in rows
        ),
        "channels": dict(Counter(a["channel"] for a in takes)),
        "speaker_codes_by_recording": dict(codes),
        "quality": dict(Counter(a["quality"] for a in takes)),
        "multispeaker_sentences": sum(len({a["group"] for a in r["readings"] if a["group"]}) > 1 for r in rows),
        "paired_mic_events": len(
            {(a["group"], a["event"]) for a in humans if a["channel"] == "close"}
            & {(a["group"], a["event"]) for a in humans if a["channel"] == "distant"}
        ),
        "intent_slot_signatures": len(set(sigs)),
        "templates": len(set(temps)),
        "gold_frames": len({compact(r["reference"]) for r in rows}),
        "nonempty_frames_with_multiple_templates": sum(len(forms) > 1 for forms in frame_forms.values()),
        "unseen_template_sentences": sum(t not in train_keys[1] for t in temps),
        "unseen_signature_sentences": sum(s not in train_keys[0] for s in sigs),
        "with_foils": sum(len(r["frames"]) > 1 for r in rows),
    }


def write_groups(folder, stem, rows):
    path = folder / (stem + ".jsonl.gz")
    with writer(path) as emit:
        for r in rows:
            emit(r)
    return {path.name: content_hash(path)}


def coverage_table(report):
    lines = [
        "# SLURP v5 逐类语音与语义覆盖",
        "",
        "同一格内依次为独立原句／可识别真人说话人数／去槽值表达模板数。模板键包含主意图。官方合成录音不计入真人数。开发补充是 Devel 的子集。",
    ]
    for prefix, title in (("I.", "意图"), ("S.", "槽位类型")):
        lines.extend(
            [
                "",
                "## " + title,
                "",
                "| 官方类别 | Train | Devel | Test | 开发补充 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for lab in sorted(t for t in report["train"]["labels"] if t.startswith(prefix)):
            cells = []
            for p in ("train", "devel", "test", "devel-bridge"):
                s = report[p]["labels"][lab]
                cells.append(f"{s['sentences']}／{s['human_speakers']}／{s['templates']}")
            lines.append("| " + " | ".join([lab[2:], *cells]) + " |")
    return "\n".join(lines) + "\n"


def derive(data, cache, folder):
    old = coverage.build(data, cache)
    previous = defaultdict(set)
    train_cost = Counter()
    for p in load(old / "coverage.json")["panels"]:
        for r in records(old / (p + ".jsonl.gz")):
            previous[r["split"]].add(r["source_id"])
            if r["split"] == "train":
                train_cost[source.speaker_group(r["speaker"])] += 1
    raw, groups, changes, conflicts = collect(cache, previous, train_cost)
    official = {s: set().union(*(targets(r) for r in rows)) for s, rows in raw.items()}
    all_labels = set.union(*official.values())
    train_keys = tuple(map(set, zip(*(keys(r) for r in groups["train"]))))
    bridge = [r for r in groups["devel"] if row_targets(r) & (all_labels - official["test"])]
    panels = {**groups, "devel-bridge": bridge}
    report, files = {}, {}
    for p, rows in panels.items():
        labels = defaultdict(list)
        for r in rows:
            for t in row_targets(r):
                labels[t].append(r)
        stats = summarize(rows, train_keys)
        stats.update(
            intent_types=sum(t.startswith("I.") for t in labels),
            slot_types=sum(t.startswith("S.") for t in labels),
            absent=sorted(all_labels - labels.keys()),
            labels={t: summarize(labels[t], train_keys) for t in sorted(all_labels)},
        )
        report[p] = stats
        files.update(write_groups(folder, p + "-groups", rows))
    # Frozen main test remains independently scoreable with its original bytes.
    for suffix in ("", "-blind", "-upstream"):
        name = "test" + suffix + ".jsonl.gz"
        shutil.copyfile(old / name, folder / name)
        files[name] = content_hash(folder / name)
    files.update(write_groups(folder, "train-sampling", weights(groups["train"])))
    index = (
        {"id": r["id"], "source_split": r["split"], "manifest": panel + "-groups.jsonl.gz"}
        for panel in ("test", "devel-bridge")
        for r in panels[panel]
    )
    files.update(write_groups(folder, "heldout-index", index))
    audit_partitions(groups)
    for s in source.SPLITS:
        missing = official[s] - set().union(*(row_targets(r) for r in groups[s]))
        if missing:
            raise ValueError(f"Native coverage shortfall in {s}: {sorted(missing)}")
    if set().union(*(row_targets(r) for r in [*groups["test"], *bridge])) != all_labels:
        raise ValueError("Missing label in held-out inventory")
    path = folder / "diversity.json"
    path.write_bytes((json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode())
    table = folder / "SLURP-DIVERSITY-COUNTS.md"
    table.write_bytes(coverage_table(report).encode())
    return {
        "version": VERSION,
        "files": files,
        "diversity_sha256": digest(path),
        "speaker_reservations": changes,
        "excluded_ambiguous_capture_stems": sorted(conflicts),
        "table_sha256": digest(table),
        "v4_train_sources_retained": len(previous["train"] & {r["source_id"] for r in groups["train"]}),
        "counts": {p: {k: v for k, v in s.items() if k != "labels"} for p, s in report.items()},
    }


def audit_partitions(groups):
    audit = {}
    for s, rows in groups.items():
        takes = [a for r in rows for a in r["readings"]]
        members = {a["audio"]["member"] for a in takes}
        ids = {r["source_id"] for r in rows}
        texts = {source.norm(" ".join(r["native"]["tokens"])) for r in rows}
        if len(members) != len(takes) or len(ids) != len(rows) or len(texts) != len(rows):
            raise ValueError("Repeated source or audio: " + s)
        audit[s] = [
            ids,
            texts,
            members,
            {a["group"] for a in takes if a["group"]},
            {(a["group"], a["event"]) for a in takes if a["group"]},
        ]
    for a, b in combinations(audit, 2):
        if any(x & y for x, y in zip(audit[a], audit[b])):
            raise ValueError("Cross-partition leakage: " + a + "/" + b)


def build(data, cache):
    data.mkdir(parents=True, exist_ok=True)
    dest = data / VERSION
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        stage = Path(tmp) / VERSION
        stage.mkdir()
        receipt = derive(data, cache, stage)
        if receipt != load(LOCK):
            raise ValueError("Release differs from receipt")
        shutil.copyfile(LOCK, stage / "receipt.json")
        for name in ("SLURP-DIVERSITY.md", "SLURP-GROUNDED-FRAMES.md", "SLURP-NOTICE.md"):
            shutil.copyfile(ROOT / name, stage / name)
        if dest.exists():
            if (
                any(content_hash(dest / k) != h for k, h in receipt["files"].items())
                or digest(dest / "diversity.json") != receipt["diversity_sha256"]
            ):
                raise ValueError("Existing release differs from receipt")
            for p in stage.iterdir():
                if p.suffix == ".md" or p.name == "receipt.json":
                    p.replace(dest / p.name)
        else:
            stage.rename(dest)
    return dest


def expanded(row, view, purpose):
    if purpose != "all" and (purpose == "business") != row["business"]:
        return
    for a in row["readings"]:
        if (view == "human" and a["group"] is None) or (view == "strict" and a["quality"] != "strict"):
            continue
        item = {k: v for k, v in row.items() if k != "readings"}
        item.update(
            id=row["id"] + "@" + a["audio"]["member"],
            audio=a["audio"],
            speaker=a["speaker"],
            acoustic=a,
            source_group=row["id"],
        )
        yield item


def export(groups, out, view, purpose, blind_only):
    if groups.resolve() == out.resolve() or out.suffix != ".gz":
        raise ValueError("Choose a separate .jsonl.gz output file")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        with writer(stage) as emit:
            for r in records(groups):
                for item in expanded(r, view, purpose):
                    emit(blind(item) if blind_only else item)
        stage.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    b = subs.add_parser("build")
    b.add_argument("--data", required=True, type=Path)
    b.add_argument("--cache", required=True, type=Path)
    e = subs.add_parser("export")
    e.add_argument("groups", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--view", choices=["all", "human", "strict"], default="all")
    e.add_argument("--purpose", choices=["all", "business", "semantic"], default="all")
    e.add_argument("--blind", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        print(build(args.data, args.cache))
    else:
        export(args.groups, args.out, args.view, args.purpose, args.blind)
