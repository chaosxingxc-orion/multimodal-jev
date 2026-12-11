"""Build the SLURP parallel proposal/Select projection from publisher annotations."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import tempfile
import unicodedata

from continuous import content_hash
from resources import ROOT, acquire, load, records, writer
from slu_continuous import official

VERSION = "slurp-parallel-select-v1"
LOCK = ROOT / "locks" / (VERSION + ".json")
SPLITS = ("test", "devel", "train")
INTENTS = set("""
alarm/remove alarm/set calendar/remove calendar/set email/addcontact email/sendemail
iot/cleaning iot/coffee iot/hue_lightchange iot/hue_lightdim iot/hue_lightoff iot/hue_lighton
iot/hue_lightup iot/wemo_off iot/wemo_on lists/createoradd lists/remove takeaway/order transport/taxi
""".split())
AUDIO = "https://zenodo.org/records/4274930/files/slurp_real.tar.gz"


def norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def speaker_group(speaker):
    return speaker.rsplit("-", 1)[-1] if speaker and speaker.rsplit("-", 1)[-1].isdigit() else None


def correct_recording(rec, has_slots):
    entity_error = rec.get("ent_wer")
    return (rec.get("status") == "correct" and rec.get("wer") == 0
            and (entity_error == 0 or (not has_slots and entity_error is None)))


def speaker_owners(speaker_roles):
    owners = {}
    weights = {"train": 70, "devel": 15, "test": 15}
    for key, roles in speaker_roles.items():
        if key is not None:
            choices = [s for s in sorted(roles) for _ in range(weights[s])]
            bucket = int(hashlib.sha256(("speaker-v1/" + key).encode()).hexdigest(), 16)
            owners[key] = choices[bucket % len(choices)]
    return owners


def build_rows(cache, *, intents=INTENTS, require_slots=True, priority_ids=()):
    source = load(ROOT / "locks/sources.json")["SLURP/train.jsonl"]["url"]
    meta = load(acquire(source.rsplit("/", 1)[0] + "/metadata.json", cache / "SLURP/metadata.json",
                        "be7943d576c0b79b34ae32796e5c9474bd3d4d123bb35e38f73497f4a429fb83"))
    clean = load(ROOT / "locks/slurp-clean-test-v7.json")
    excluded = {(x["split"], x["slurp_id"]) for x in records(acquire(
        clean["source"], cache / "SLURP/exclusions-v7.jsonl", clean["sha256"]))}
    raw = {s: list(records(official(cache, f"SLURP/{s}.jsonl"))) for s in SPLITS}
    speaker_roles = defaultdict(set)
    file_ids = defaultdict(set)
    for split, rows in raw.items():
        for r in rows:
            sid = str(r["slurp_id"])
            for rec in r["recordings"]:
                name = rec["file"]
                file_ids[name].add((split, sid))
                speaker = meta[sid]["recordings"][name].get("usrid")
                speaker_roles[speaker_group(speaker)].add(split)
    # A speaker unique to an official partition stays there. Shared speakers have a
    # fixed owner; a recording is only retained in its own official partition.
    owners = speaker_owners(speaker_roles)
    held_words, held_ids = set(), set()
    for split in SPLITS:
        seen = set()
        ordered = raw[split]
        if priority_ids:
            ordered = sorted(ordered, key=lambda r: (split, r["slurp_id"]) not in priority_ids)
        for r in ordered:
            sid = r["slurp_id"]
            words = norm(r["sentence"])
            intent = r["scenario"] + "/" + r["action"]
            if ((intents is not None and intent not in intents) or (require_slots and not r["entities"])
                    or (split, sid) in excluded
                    or words in held_words or sid in held_ids or words in seen):
                continue
            details = meta[str(sid)]["recordings"]
            eligible = [rec["file"] for rec in r["recordings"]
                        if correct_recording(rec, bool(r["entities"]))
                        and len(file_ids[rec["file"]]) == 1
                        and owners.get(speaker_group(details[rec["file"]].get("usrid"))) == split]
            if not eligible:
                continue
            chosen = min(eligible, key=lambda x: hashlib.sha256(x.encode()).digest())
            tokens = {t["id"]: t["surface"] for t in r["tokens"]}
            bindings = sorted({(e["type"], norm(" ".join(tokens[i] for i in e["span"])))
                               for e in r["entities"]})
            if any(not value for _, value in bindings):
                raise ValueError(f"Empty annotated span at {sid}")
            seen.add(words)
            yield dict(id=f"SLURP/{split}/{sid}", split=split, source_id=sid, language="en",
                       speaker=details[chosen]["usrid"], audio=dict(archive=AUDIO,
                       member="slurp_real/" + chosen, archive_bytes=3918185662),
                       native=dict(intent=r["intent"], scenario=r["scenario"], action=r["action"],
                                   sentence_annotation=r["sentence_annotation"], entities=r["entities"],
                                   tokens=[t["surface"] for t in r["tokens"]]),
                       intent=intent, bindings=bindings)
        held_words.update(norm(r["sentence"]) for r in raw[split])
        held_ids.update(r["slurp_id"] for r in raw[split])


def build(dest, cache):
    receipt = load(LOCK)
    dest.mkdir(parents=True, exist_ok=True)
    final = dest / VERSION
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp) / VERSION
        folder.mkdir()
        groups = defaultdict(list)
        for row in build_rows(cache):
            groups[row["split"]].append(row)
        for split in SPLITS:
            name = split + ".jsonl.gz"
            with writer(folder / name) as emit:
                for row in groups[split]:
                    emit(row)
            if content_hash(folder / name) != receipt["files"][name]:
                raise ValueError("Build differs from receipt: " + name)
        notice = folder / "SLURP-NOTICE.md"
        notice.write_bytes((ROOT / notice.name).read_bytes())
        if final.exists():
            if any(content_hash(final / name) != sha for name, sha in receipt["files"].items()):
                raise ValueError("Existing release differs from receipt")
            notice.replace(final / notice.name)
        else:
            folder.rename(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.data, args.cache))
