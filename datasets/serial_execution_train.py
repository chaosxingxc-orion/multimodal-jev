"""Build the reviewed TRAIN-only projection and replay its offline business decisions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import unicodedata

from action_only import read_test
from continuous import content_hash
from resources import ROOT, acquire, compact, load, locator, records, writer


VERSION = "serial-execution-train-v1"
STOP = "stop_and_report"
LOCK = ROOT / "locks" / (VERSION + ".json")
POLICY = {
    "en": "Choose the next authorized action. Arguments and referenced objects are bound by the harness. "
          "A new object does not yet exist. Contact addresses are unique within a contact. "
          "The cabin camera starts off and the window starts closed. "
          "If a required action is rejected with no change, stop the sequence and report it incomplete.",
    "zh": "选择当前应采取的动作。对象和参数由系统绑定。待新建的对象尚不存在，同一联系人的地址不可重复。"
          "车内摄像头初始关闭，车窗初始关闭。若必要动作被拒且未改变状态，停止后续动作，告知请求未完成。",
}


def norm(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def source_rows(cache, lock):
    sources = {}
    for name, spec in lock["metadata"].items():
        path = acquire(spec["url"], cache / VERSION / name, spec["sha256"])
        sources[name] = load(path) if name.endswith(".json") else list(records(path))
    for pick in lock["picks"]:
        name = pick["source"]
        meta = sources[pick["metadata_file"]][pick["line"] - 1]
        text = meta["query"]
        if text != pick["text"]:
            raise ValueError("Source utterance mismatch: " + pick["id"])
        if name == "SpokenFC":
            original = meta["Ground Truth"][0]["result"]
            paired = sources["sfc-processed.json"][pick["processed_index"]]
            calls = [step["Function Call"] for step in original]
            if (paired["audios"] != [pick["wav_path"]] or len(paired["messages"]) != 1
                    or json.loads(paired["solution"]) != calls):
                raise ValueError("Single-turn WAV and official actions do not agree: " + pick["id"])
            kept = [calls[i].split("(", 1)[0] for i in pick["scored_indices"]]
            if kept != pick["actions"]:
                raise ValueError("Projected actions differ from official function names")
            native = dict(scenario=meta["scenario"], calls_and_feedback=original)
            context = meta["environment"]
        elif name == "MAC-SLU":
            if str(meta["id"]) != pick["source_id"] or len(meta["semantics"]) != len(pick["actions"]):
                raise ValueError("Chinese recording and reviewed semantic labels do not agree")
            native = dict(semantics=meta["semantics"], clauses=meta["split_sens"])
            context = {}
        else:
            raise ValueError("Unsupported training source: " + name)
        yield dict(id=pick["id"], source=name, source_id=pick["source_id"], split="train",
                   language=pick["language"], speaker=None, audio_origin="publisher-tts",
                   audio=pick["audio"], text=text, source_line=pick["line"], native=native,
                   context=context, stratum=pick["stratum"], actions=pick["actions"],
                   scored_indices=pick["scored_indices"], receipt_evidence="project-controlled-replay",
                   source_metadata=lock["metadata"][pick["metadata_file"]]["url"])


def check_isolation(rows, data, lock):
    # The current business TEST also checks its own protocol hash.
    read_test(data)
    audio = {locator(r["audio"]) for r in rows}
    hashes = {r["audio"]["sha256"] for r in rows}
    words = {norm(r["text"]) for r in rows}
    if min(len(audio), len(hashes), len(words), len({r["id"] for r in rows})) != len(rows):
        raise ValueError("Repeated training audio, phrase or ID")
    # Base release stores a text key in place of the transcript.
    from build import key, normalized
    text_keys = {key(normalized(r["text"])) for r in rows}
    for filename, expected in lock["protected_manifests"].items():
        path = data / filename
        if content_hash(path) != expected:
            raise ValueError("Frozen split differs from its receipt: " + filename)
        for held in records(path):
            a = held["audio"]
            if (locator(a) in audio or a.get("sha256") in hashes or held.get("text_key") in text_keys
                    or norm(held.get("text") or "") in words):
                raise ValueError("Held-out match: " + filename + " / " + str(held.get("id")))


def check_source_splits(rows, cache, lock):
    phrases = {norm(r["text"]) for r in rows}
    mac_ids = {r["source_id"] for r in rows if r["source"] == "MAC-SLU"}
    for name, spec in lock["source_holdouts"].items():
        path = acquire(spec["url"], cache / VERSION / name, spec["sha256"])
        for entry in records(path):
            if name.startswith("mac-") and str(entry["id"]) in mac_ids:
                raise ValueError("Source ID repeated in " + name)
            utterances = [entry.get("query", ""), entry.get("original_query", "")]
            utterances.extend(m["content"] for m in entry.get("conversation", []) if m["role"] == "user")
            if any(norm(t) in phrases for t in utterances if isinstance(t, str) and t):
                raise ValueError("Source utterance repeated in " + name)


def build(data, cache, *, verify_project_splits=False):
    lock = load(LOCK)
    rows = list(source_rows(cache, lock))
    check_source_splits(rows, cache, lock)
    if verify_project_splits:
        check_isolation(rows, data, lock)
    dest = data / VERSION
    dest.mkdir(exist_ok=True, parents=True)
    out = dest / "train.jsonl.gz"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        fresh = Path(tmp) / out.name
        with writer(fresh) as emit:
            for row in rows:
                emit(row)
        expected = lock["train_sha256"]
        if content_hash(fresh) != expected:
            raise ValueError("Derived TRAIN differs from its release receipt")
        if out.exists():
            if content_hash(out) != expected:
                raise ValueError("Existing TRAIN differs from the release")
        else:
            fresh.replace(out)
    return rows


def rollout(row, policy, *, reject_at=None, menus=None, policy_text=None):
    """policy sees audio, common menu, public context and past actions/receipts only.

    reject_at is the zero-based index of an attempted prerequisite or final write.
    None means that all authorized writes take effect. The policy returns an action ID.
    """
    actions = row["actions"]
    if reject_at is not None and (type(reject_at) is not int or not 0 <= reject_at < len(actions)):
        raise ValueError("Invalid rejection position")
    lang = row["language"]
    menu = (load(LOCK)["menus"] if menus is None else menus)[lang]
    history = []
    expected_actions = actions if reject_at is None else [*actions[:reject_at + 1], STOP]
    for i, expected in enumerate(expected_actions):
        packet = dict(audio=row["audio"], context=row["context"], policy=policy_text or POLICY[lang],
                      candidates=dict(menu), history=[dict(h) for h in history])
        selected = policy(packet)
        if selected not in menu:
            raise ValueError("Unknown action outside the supplied menu")
        if selected != expected:
            return dict(reward=0, business_completed=False, outcome="incorrect_action",
                        failed_step=i + 1, selected=selected, history=history)
        receipt = "reported" if selected == STOP else "rejected_no_change" if i == reject_at else "applied"
        history.append(dict(action=selected, receipt=receipt))
    return dict(reward=1, business_completed=reject_at is None,
                outcome="completed" if reject_at is None else "correct_stop", history=history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--verify-project-splits", action="store_true",
                        help="Independently repeat the release isolation audit against an existing full data build.")
    args = parser.parse_args()
    built = build(args.data, args.cache, verify_project_splits=args.verify_project_splits)
    print(json.dumps(dict(recordings=len(built), languages=dict(Counter(r["language"] for r in built)),
                          receipt_paths=sum(len(r["actions"]) + 1 for r in built))))
