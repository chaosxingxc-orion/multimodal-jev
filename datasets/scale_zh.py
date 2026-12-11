"""Verified Chinese expansion of the continuous benchmark from publisher TEST audio."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import tarfile
import wave

from resources import ROOT, acquire, load, locator, records
from state_cats_train import TEST_ROOT, project
from state_data import norm, verified_rows


SMART_SOURCE = "SpeechFCEval/SpeechFC_SmartInteract/metadata.jsonl"
# Exhaustive review of the small set of non-core SmartInteract rows with the
# relevant published tools. A service label alone does not authorize an action.
SMART_ADDITIONS = {
    "call-07": ("recorded_call", "call"),
    "call-19": ("call", "call"),
    "call-26": ("call", "call"),
    "call-38": ("recorded_call", "call"),
    "call-39": ("call", "call"),
    "set_reminder-21": ("create_reminder", "set_reminder"),
    "set_reminder-28": ("create_reminder", "set_reminder"),
    "set_reminder-35": ("create_reminder", "set_reminder"),
}


def wav_sha(payload):
    with wave.open(io.BytesIO(payload), "rb") as clip:
        frames = clip.getnframes()
        size = frames * clip.getnchannels() * clip.getsampwidth()
        if frames < 1 or clip.getframerate() < 1 or len(clip.readframes(frames)) != size:
            raise ValueError("Incomplete PCM WAV payload")
    return hashlib.sha256(payload).hexdigest()


def cats_rows(cache):
    publication = load(ROOT / "locks/cats-test-v3.json")
    url, sha = publication["url"], publication["archive_sha256"]
    archive = acquire(url, cache / "cats-test-v3", sha)
    wanted = {f"{TEST_ROOT}/{domain}/test.json" for domain in ("map", "music", "video")}
    candidates = {}
    with tarfile.open(archive, "r|*") as source:
        for item in source:
            name = item.name.removeprefix("./")
            if name not in wanted:
                continue
            wanted.remove(name)
            folder, _ = name.rsplit("/", 1)
            domain = folder.rsplit("/", 1)[1]
            for dialog in json.load(source.extractfile(item)):
                user = dialog["utterances"][0]
                policy = project(domain, user)
                if not policy:
                    continue
                source_id = user["wav_id"]
                member = f"{folder}/audios/{source_id}.wav"
                if member in candidates:
                    raise ValueError(f"Duplicate CATSLU test audio identity: {member}")
                candidates[member] = dict(
                    id=f"CATSLU:test:{source_id}", policy=policy, language="zh", source="CATSLU",
                    source_id=source_id, family=dialog["dlg_id"], speaker=user.get("speaker_id", dialog.get("speaker_id")),
                    text=user["manual_transcript"].strip(), native=user["semantic"], split="test",
                    audio=dict(archive=url, member=member, archive_sha256=sha),
                )
    if wanted:
        raise ValueError(f"Missing CATSLU test annotation member: {sorted(wanted)}")

    pending = set(candidates)
    with tarfile.open(archive, "r|*") as source:
        for item in source:
            name = item.name.removeprefix("./")
            if name in pending and item.isfile():
                candidates[name]["audio"]["sha256"] = wav_sha(source.extractfile(item).read())
                pending.remove(name)
    if pending:
        raise ValueError(f"Missing CATSLU test WAV member: {sorted(pending)[:3]}")
    return [candidates[key] for key in sorted(candidates)]


def smart_rows(cache):
    spec = load(ROOT / "locks/sources.json")[SMART_SOURCE]
    index = acquire(spec["url"], cache / SMART_SOURCE, spec["sha256"])
    reviewed = {}
    for raw in records(index):
        key = raw["dataset_key"]
        if key not in SMART_ADDITIONS:
            continue
        policy, tool = SMART_ADDITIONS[key]
        native = json.loads(raw["ground_truth"])
        if len(native) != 1 or set(native[0]) != {tool} or raw["file_name"] != f"wav/{key}.wav":
            raise ValueError(f"Unexpected annotated SpeechFCEval record: {key}")
        text = raw["utterance"]
        family = hashlib.sha256(norm(text).encode()).hexdigest()
        url = spec["url"].rsplit("/", 1)[0] + "/" + raw["file_name"]
        reviewed[key] = dict(
            id=f"test:{SMART_SOURCE}#{key}", policy=policy, language="zh", source=SMART_SOURCE,
            source_id=key, family=family, speaker=None, text=text, native=native, split="benchmark",
            audio=dict(url=url, path=raw["file_name"]),
        )
    if set(reviewed) != set(SMART_ADDITIONS):
        raise ValueError("The reviewed SpeechFCEval SmartInteract roster differs from its publisher metadata")

    def verified(row):
        url = row["audio"]["url"]
        path = acquire(url, cache / "media" / hashlib.sha256(url.encode()).hexdigest())
        row["audio"]["sha256"] = wav_sha(path.read_bytes())
        return row

    with ThreadPoolExecutor(max_workers=8) as downloads:
        return list(downloads.map(verified, (reviewed[key] for key in sorted(reviewed))))


def test_rows(data: Path, cache: Path):
    """Exclude core audio, while keeping distinct recordings of repeated requests."""
    core = verified_rows(data, "test")
    locators = {locator(row["audio"]) for row in core}
    hashes = {row["audio"]["sha256"] for row in core if row["audio"].get("sha256")}
    families = {(row["source"], row["family"]) for row in core}
    for row in cats_rows(cache) + smart_rows(cache):
        audio = row["audio"]
        ref, sha = locator(audio), audio["sha256"]
        family = (row["source"], row["family"])
        if ref in locators or sha in hashes or family in families:
            continue
        locators.add(ref)
        hashes.add(sha)
        families.add(family)
        if row["source"] == SMART_SOURCE:
            # Mask only publisher-annotated lexical values to make roster statistics
            # distinguish wording from changes of names, contents or scheduled times.
            values = {value for args in row["native"][0].values() for aliases in args.values()
                      for alias in aliases if isinstance(alias, str) and (value := norm(alias))}
            text = norm(row["text"])
            for value in sorted(values, key=lambda item: (-len(item), item)):
                text = text.replace(value, "_")
            row["template"] = row["policy"] + "_" + text
        yield row
