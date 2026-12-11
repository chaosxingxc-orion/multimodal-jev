"""Expand grounded SLURP decisions while preserving the frozen comparison population."""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import shutil
import tempfile

from continuous import content_hash
from resources import ROOT, digest, load, records, writer
from slu_continuous import official
import slurp_grounded_frames as grounded
import slurp_parallel as source


VERSION = "slurp-coverage-v4"
LOCK = ROOT / "locks" / (VERSION + ".json")
ACTION_INTENTS = source.INTENTS | set("""
audio/volume_down audio/volume_mute audio/volume_other audio/volume_up music/settings
play/audiobook play/game play/music play/podcasts play/radio social/post transport/ticket
""".split())
SINGLE = grounded.SINGLE_OMISSION | set("""
artist_name audiobook_author audiobook_name coffee_type currency_name definition_word
drink_type email_address game_name ingredient music_album music_genre news_topic
playlist_name podcast_name radio_name song_name time_zone transport_name
""".split())
LINKS = (("song_name", "by", "artist_name"), ("music_album", "by", "artist_name"),
         ("audiobook_name", "by", "audiobook_author"), ("event_name", "with", "person"),
         ("food_type", "from", "business_name"))
CUES = grounded.INTENT_CUES + (
    ("alarm/query", "alarm/set", r"(?:any |my |an |the )?alarms? (?:are |is |have i |did i )?set\b"),
    ("calendar/query", "calendar/set",
     r"(?:appointments?|meetings?|events?|reminders?) (?:i had |i have |i |had |are |is )?(?:scheduled|set|booked)\b"),
    ("music/query", "play/music", r"(?:song|music) (?:that )?is (?:currently |now )?playing\b"),
    ("music/likeness", "play/music", r"(?:song|music) (?:that is |you are )(?:currently )?playing\b"),
    ("music/dislikeness", "play/music", r"(?:do not|never) play (?:it|that song|this song) again\b"),
    ("music/settings", "play/music", r"repeat (?:the |this )?song (?:that is )?playing (?:now|right now)\b"),
    ("audio/volume_up", "play/music", r"volume of the music (?:that is )?playing now\b"),
    ("audio/volume_down", "play/music", r"volume of the music (?:that is )?playing now\b"),
    ("play/radio", "play/music", r"(?:radio )?station that plays (?:\w+ ){0,3}music\b"),
    ("play/podcasts", "play/music", r"play (?:a |the |my )?podcast about music\b"),
)


def panel_for(row):
    primary = row["intent"] in ACTION_INTENTS and bool(row["bindings"])
    split = row["split"]
    if split == "train":
        return "train" if primary else "train-semantic"
    return split + ("-business-extension" if primary else "-semantic-extension")


def row_types(row):
    return {t for t, _ in row["reference"]["slots"]}


def coverage(rows):
    """Every label count is the number of distinct recordings furnishing that evidence."""
    gold_i, gold_s, neg_i, contrast_i, neg_s, omitted = [Counter() for _ in range(6)]
    joint = defaultdict(Counter)
    kinds = Counter()
    for r in rows:
        intent = r["reference"]["intent"]
        types = row_types(r)
        gold_i[intent] += 1
        gold_s.update(types)
        joint[intent].update(types)
        rejected = {x["candidate"] for x in r["branches"]["intent"] if not x["label"]}
        neg_i.update(rejected)
        if rejected:
            contrast_i[intent] += 1
        neg_s.update({x["candidate"][0] for x in r["branches"]["slot"] if not x["label"]})
        missing = set()
        gold = {tuple(p) for p in r["reference"]["slots"]}
        for f in r["frames"]:
            if not f["label"]:
                kinds[f["kind"]] += 1
            if f["kind"] == "missing_slot":
                missing.update(t for t, _ in gold.difference(map(tuple, f["frame"]["slots"])))
        omitted.update(missing)
    return dict(recordings=len(rows), speakers=len({source.speaker_group(r["speaker"]) for r in rows}),
                zero_slot=sum(not row_types(r) for r in rows), positive_only=sum(len(r["frames"]) == 1 for r in rows),
                paired_omission=sum("paired_omission_id" in r for r in rows), negative_frames=sum(kinds.values()),
                kinds=kinds, intent_positive=gold_i, slot_positive=gold_s, intent_wrong_candidate=neg_i,
                intent_with_contrast=contrast_i, slot_wrong_candidate=neg_s, slot_omission=omitted,
                intent_slot_positive=joint)


def sampling_weights(rows):
    """Equal mixture of uniform intent and uniform slot-type sampling, within a TRAIN panel."""
    if not rows or any(r["split"] != "train" for r in rows):
        raise ValueError("Expected a nonempty TRAIN panel")
    intents = Counter(r["reference"]["intent"] for r in rows)
    slots = Counter(t for r in rows for t in row_types(r))
    intent_share = 0.5 if slots else 1.0
    for r in rows:
        weight = intent_share / (len(intents) * intents[r["reference"]["intent"]])
        weight += sum((1 - intent_share) / (len(slots) * slots[t]) for t in sorted(row_types(r)))
        yield dict(id=r["id"], probability=weight)


def official_support(cache, split, metadata, locked_speakers, excluded):
    raw_i, raw_s, audio_i, audio_s = [Counter() for _ in range(4)]
    speaker_i, speaker_s = Counter(), Counter()
    for r in records(official(cache, "SLURP/" + split + ".jsonl")):
        intent = r["scenario"] + "/" + r["action"]
        types = {x["type"] for x in r["entities"]}
        raw_i[intent] += 1
        raw_s.update(types)
        usable = [j for j in r["recordings"] if source.correct_recording(j, bool(types))]
        if usable:
            audio_i[intent] += 1
            audio_s.update(types)
        details = metadata[str(r["slurp_id"])]["recordings"]
        groups = {source.speaker_group(details[j["file"]].get("usrid")) for j in usable}
        if ((split, r["slurp_id"]) not in excluded and
                any(g and locked_speakers.get(g, split) == split for g in groups)):
            speaker_i[intent] += 1
            speaker_s.update(types)
    return dict(intent=raw_i, slot=raw_s, audio_eligible_intent=audio_i, audio_eligible_slot=audio_s,
                frozen_speaker_upper_intent=speaker_i, frozen_speaker_upper_slot=speaker_s)


def verify_partitions(groups):
    keys = {}
    for split, rows in groups.items():
        fields = ([r["source_id"] for r in rows], [r["audio"]["member"] for r in rows],
                  [source.norm(" ".join(r["native"]["tokens"])) for r in rows])
        if any(len(set(field)) != len(rows) for field in fields):
            raise ValueError(f"Repeated identity within {split}")
        keys[split] = [set(field) for field in fields] + [{source.speaker_group(r["speaker"]) for r in rows}]
    for a, b in combinations(keys, 2):
        if any(x & y for x, y in zip(keys[a], keys[b])):
            raise ValueError(f"Identity shared across {a} and {b}")


def coverage_table(report):
    lines = ["# SLURP 分类别覆盖", "",
             "各列均按不同原句录音计数。训练与测试各面板的正例列互斥，开发列为所有开发面板之和。",
             "错项列统计该类别作为错误意图或错误绑定类型出现的录音数。单纯从整帧删掉正确绑定归入漏配列。",
             "值为 0 表示该版本缺少相应证据。每种意图与槽位类型组合的支持度可在数据包 coverage.json 的 intent_slot_positive 中查到。"]
    panels, merged = report["panels"], report["combined"]
    cols = [panels["train"], panels["train-semantic"], merged["devel"], panels["test"],
            panels["test-business-extension"], panels["test-semantic-extension"]]
    for kind, title in (("intent", "意图"), ("slot", "槽位类型")):
        lines.extend(["", "## " + title, "",
                      "| 官方类别 | Train 业务 | Train 辅助 | Devel | Test 主 | Test 业务扩展 | Test 辅助 | Train 错项 | Test 错项 |"
                      + (" Train 漏配 | Test 漏配 |" if kind == "slot" else ""),
                      "|---|" + "---:|" * (10 if kind == "slot" else 8)])
        labels = set().union(*(s[kind] for s in report["official"].values()))
        for label in sorted(labels):
            counts = [p[kind + "_positive"].get(label, 0) for p in cols]
            for field in ([kind + "_wrong_candidate", "slot_omission"] if kind == "slot" else [kind + "_wrong_candidate"]):
                counts.extend(merged[s][field].get(label, 0) for s in ("train", "test"))
            lines.append("| " + " | ".join([label, *map(str, counts)]) + " |")
    return "\n".join(lines) + "\n"


def derive(data, cache, staged):
    core = grounded.build(data, cache)
    old = {s: list(records(core / (s + ".jsonl.gz"))) for s in source.SPLITS}
    preferred = {(s, r["source_id"]) for s, rows in old.items() for r in rows}
    panels = defaultdict(list)
    for s in ("test", "devel"):
        panels[s] = old[s]
    retained = set()
    for row in source.build_rows(cache, intents=None, require_slots=False, priority_ids=preferred):
        key = (row["split"], row["source_id"])
        if key in preferred:
            retained.add(key)
            if row["split"] != "train":
                continue
        panels[panel_for(row)].append(grounded.make_row(row, cues=CUES, single_omission=SINGLE, linked_roles=LINKS))
    if retained != preferred:
        raise ValueError("Expansion lost a frozen source recording")

    files, stats = {}, {}
    by_split = defaultdict(list)
    for panel, rows in panels.items():
        split = rows[0]["split"]
        by_split[split].extend(rows)
        if panel in ("test", "devel"):
            for suffix in ("", "-blind", "-upstream"):
                name = panel + suffix + ".jsonl.gz"
                shutil.copyfile(core / name, staged / name)
                files[name] = content_hash(staged / name)
        else:
            grounded.assign_cases(rows, VERSION)
            files.update(grounded.write_panel(staged, panel, rows))
        stats[panel] = coverage(rows)
        if split == "train":
            path = staged / (panel + "-sampling.jsonl.gz")
            with writer(path) as emit:
                for item in sampling_weights(rows):
                    emit(item)
            files[path.name] = content_hash(path)
    verify_partitions(by_split)
    locked_speakers = {source.speaker_group(r["speaker"]): s for s, rows in old.items() for r in rows}
    metadata = load(cache / "SLURP/metadata.json")
    excluded = {(r["split"], r["slurp_id"]) for r in records(cache / "SLURP/exclusions-v7.jsonl")}
    official_counts = {s: official_support(cache, s, metadata, locked_speakers, excluded) for s in source.SPLITS}
    report = dict(official=official_counts, panels=stats, combined={s: coverage(rows) for s, rows in by_split.items()})
    table = staged / "SLURP-COVERAGE-COUNTS.md"
    table.write_bytes(coverage_table(report).encode())
    coverage_path = staged / "coverage.json"
    coverage_path.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return dict(version=VERSION, frozen_comparison=grounded.VERSION, files=files,
                coverage_sha256=digest(coverage_path), table_sha256=digest(table),
                counts={p: {k: st[k] for k in ("recordings", "zero_slot", "positive_only", "negative_frames",
                                                "paired_omission")} for p, st in stats.items()})


def build(data, cache):
    data.mkdir(parents=True, exist_ok=True)
    dest = data / VERSION
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp) / VERSION
        staged.mkdir()
        receipt = derive(data, cache, staged)
        if receipt != load(LOCK):
            raise ValueError("Expanded release differs from receipt")
        for name in ("SLURP-COVERAGE.md", "SLURP-NOTICE.md", "SLURP-GROUNDED-FRAMES.md"):
            shutil.copyfile(ROOT / name, staged / name)
        shutil.copyfile(LOCK, staged / "receipt.json")
        if dest.exists():
            if (any(content_hash(dest / k) != h for k, h in receipt["files"].items())
                    or digest(dest / "coverage.json") != receipt["coverage_sha256"]):
                raise ValueError("Existing expanded release differs from receipt")
            for path in staged.iterdir():
                if path.suffix == ".md" or path.name == "receipt.json":
                    path.replace(dest / path.name)
        else:
            staged.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.data, args.cache))
