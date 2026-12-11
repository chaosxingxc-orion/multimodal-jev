"""Build and score the frozen single-source SpokenFC business decision chains."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import tempfile

from continuous import content_hash
from harness import choose, evidence_for_menu
from resources import ROOT, acquire, load, materialize, records, writer
from serial_execution_train import STOP, norm, rollout


VERSION = "spokenfc-chain-v1"
LOCK = ROOT / "locks" / (VERSION + ".json")
SPLITS = {"train_id": "train", "test_ood": "test"}
READ_PREFIXES = ("find_", "search_", "get_", "query_", "check_")
RULE = ("Choose the next authorized action. The harness binds arguments and advances to the "
        "requested time. A requested new object does not yet exist. A contact to be blocked starts "
        "unblocked. An address to be removed is present and unique for that contact. "
        "A rejected write has no effect. On rejection, stop and report the incomplete request.")


def source_rows(lock, cache, split):
    def source(name):
        spec = lock["metadata"][name]
        return acquire(spec["url"], cache / name, spec["sha256"])

    raw = list(records(source(f"raw--final_data_1228--level_2--{split}.jsonl")))
    processed = load(source(f"processed--data_msswift--{split}.json"))
    pairs = {}
    for entry in processed:
        if len(entry["audios"]) == 1 and len(entry["messages"]) == 1 and entry["messages"][0]["role"] == "user":
            path = entry["audios"][0]
            if path in pairs:
                raise ValueError("Duplicate single-turn WAV in the processed split: " + path)
            pairs[path] = entry
    base = f"https://media.githubusercontent.com/media/QwenAudio/FunResearch/{lock['revision']}/SpokenFC/data/"
    for pick in lock["picks"][split]:
        line = pick["line"]
        record = raw[line - 1]
        path = f"audio/final_data_audio/level_2/{split}/id_{line}.wav"
        original = record["Ground Truth"][0]["result"]
        calls = [x["Function Call"] for x in original]
        if len(record["Ground Truth"]) != 1 or json.loads(pairs[path]["solution"]) != calls:
            raise ValueError("Mismatch between raw and processed gold for " + path)
        actions = [calls[i].split("(", 1)[0] for i in pick["scored_indices"]]
        public = {e["name"]: e["description"] for e in record["available_function"]
                  if not e["name"].startswith(READ_PREFIXES)}
        if len(actions) != 2 or not set(actions) <= public.keys() or STOP in public:
            raise ValueError("Action/menu mismatch for " + path)
        public[STOP] = "Stop the sequence and report the request incomplete."
        yield dict(id=f"SpokenFC/level_2/{split}/{line}", source="SpokenFC", source_split=split,
                   source_line=line, split=SPLITS[split], language="en", speaker=None,
                   audio_origin="publisher-tts", audio=dict(url=base + path, sha256=pick["wav_sha256"]),
                   text=record["query"], context=record["environment"], candidates=dict(sorted(public.items())),
                   native=dict(scenario=record["scenario"], calls_and_feedback=original,
                               available_function=record["available_function"]),
                   scored_indices=pick["scored_indices"], actions=actions, family=pick["family"],
                   receipt_evidence="project-controlled-replay")


def build(data, cache):
    lock = load(LOCK)
    dest = data / VERSION
    data.mkdir(exist_ok=True, parents=True)
    seen_audio, seen_text = set(), set()
    with tempfile.TemporaryDirectory(dir=data) as work:
        staged = Path(work) / VERSION
        staged.mkdir()
        for split, role in SPLITS.items():
            path = staged / (role + ".jsonl.gz")
            with writer(path) as emit:
                for row in source_rows(lock, cache, split):
                    sha, words = row["audio"]["sha256"], norm(row["text"])
                    if sha in seen_audio or words in seen_text:
                        raise ValueError("Repeated audio or normalized request: " + row["id"])
                    seen_audio.add(sha)
                    seen_text.add(words)
                    emit(row)
            if content_hash(path) != lock["files"][path.name]:
                raise ValueError("Manifest differs from the frozen receipt: " + path.name)
        if dest.exists():
            for name, want in lock["files"].items():
                if content_hash(dest / name) != want:
                    raise ValueError("Local release differs from the frozen receipt: " + name)
        else:
            staged.rename(dest)
    return dest


def evaluate(rows, score):
    """score(packet) supplies member probabilities. Aggregate once per original request."""
    def decide(packet):
        return choose(evidence_for_menu(packet["candidates"], score(packet), "membership"))

    by_request = []
    for row in rows:
        results = [rollout(row, decide, reject_at=position, menus={"en": row["candidates"]},
                           policy_text=RULE) for position in (None, *range(len(row["actions"])))]
        rewards = [x["reward"] for x in results]
        by_request.append(dict(id=row["id"], all_correct=min(rewards), success=rewards[0],
                               rejection=rewards[1:], mean_reward=mean(rewards)))
    if not by_request:
        raise ValueError("Expected at least one recording")
    return dict(recordings=len(by_request), paths=sum(1 + len(r["rejection"]) for r in by_request),
                all_paths_exact=mean(r["all_correct"] for r in by_request),
                success_path_exact=mean(r["success"] for r in by_request),
                rejection_path_exact=mean(mean(r["rejection"]) for r in by_request),
                mean_reward=mean(r["mean_reward"] for r in by_request), by_request=by_request)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--audio", action="store_true", help="Acquire and hash-check all selected WAVs.")
    args = p.parse_args()
    dest = build(args.data, args.cache)
    for role in SPLITS.values():
        manifest = dest / (role + ".jsonl.gz")
        if args.audio:
            materialize(manifest, args.cache, dest / "audio" / role)
        print(role, dict(Counter(len(row["actions"]) for row in records(manifest))))
