"""Build one correct and ten distinct incorrect frames for each frozen SLURP recording."""
import argparse
from collections import Counter
from pathlib import Path
import random
import tempfile

from continuous import content_hash
from resources import ROOT, compact, load, records, writer
from slurp_decision_chain import frame, fingerprint, train_bank
import slurp_parallel as source


VERSION = "slurp-parallel-frames-v2"
LOCK = ROOT / "locks" / (VERSION + ".json")
SPLITS = ("train", "devel", "test")
# Frozen task ontology with positive examples on both the train and locked test sides.
INTENTS = source.INTENTS - {"iot/hue_lighton", "iot/hue_lightup"}
QUOTA = {"correct": 1, "intent": 2, "misbound_slot": 3, "extra_slot": 3,
         "missing_slot": 1, "intent_and_slot": 1}
CONTRASTS = {
    "date": "monday tuesday wednesday thursday friday saturday sunday".split(),
    "timeofday": ["morning", "afternoon", "evening"],
    "color_type": "red blue green yellow purple white orange".split(),
    "meal_type": ["breakfast", "lunch", "dinner"],
    "house_place": ["kitchen", "bedroom", "bathroom", "garage", "living room"],
    "time": [f"{h} {part}" for h in "one two three four five six seven eight nine ten eleven twelve".split()
             for part in ("am", "pm")],
}


CONDITIONS = ("reference", "wrong_intent", "extra_intent", "wrong_binding", "extra_binding",
              "missed_binding", "both_wrong", "absent_binding")
BRANCHES = ("intent", "slot")
CONDITION_KIND = {"wrong_intent": "intent", "extra_intent": "intent", "wrong_binding": "misbound_slot",
                  "extra_binding": "extra_slot", "both_wrong": "intent_and_slot",
                  "missed_binding": "missing_slot", "absent_binding": "missing_slot"}


def supports_condition(row, condition):
    if condition in ("reference", "predicted", "assigned"):
        return True
    return any(x["kind"] == CONDITION_KIND[condition] for x in row["frames"])


def make_row(row, bank):
    rng = random.Random(fingerprint(VERSION, row["id"]))
    intent = row["intent"]
    pairs = [tuple(p) for p in row["bindings"]]
    present = set(pairs)
    intents, vocabulary = bank
    wrong_i = rng.sample([i for i in intents if i != intent], len(intents) - 1)
    wrong_i.sort(key=lambda i: i.split("/")[0] != intent.split("/")[0])
    i1, i2 = wrong_i[:2]
    pivot = rng.choice(pairs)
    same_sentence = [(p, (t, p[1])) for p in pairs for t in sorted({t for t, _ in pairs})
                     if (t, p[1]) not in present]
    if same_sentence:
        pivot, first = rng.choice(same_sentence)
    else:
        first = rng.choice([(t, pivot[1]) for t in vocabulary if (t, pivot[1]) not in present])

    words = " " + source.norm(" ".join(row["native"]["tokens"])) + " "
    def absent(value):
        return " " + value + " " not in words

    other_types = [(t, pivot[1]) for t in vocabulary if (t, pivot[1]) not in present | {first}]
    distinct = CONTRASTS.get(pivot[0], ())
    other_values = [(pivot[0], v) for v in vocabulary.get(pivot[0], ())
                    if pivot[1] in distinct and v in distinct and absent(v) and (pivot[0], v) not in present]
    # Same-type substitutions are optional. Do not import a value from Dev/Test to fill a quota.
    foils = [first, *rng.sample(other_values, min(2, len(other_values)))]
    foils.extend(rng.sample(other_types, 3 - len(foils)))
    # Include plausible but unrequested typed pairs from the training vocabulary as additions.
    existing_types = {t for t, _ in pairs}
    additions = [(t, v) for t, values in vocabulary.items() if t not in existing_types
                 for v in values if (t, v) not in foils and absent(v)]
    extras = [first, *rng.sample(additions, 2)]
    rest = present - {pivot}
    items = []
    def add(i, slots, kind):
        f = frame(i, slots)
        items.append(dict(id=fingerprint(row["id"], f)[:24], frame=f, kind=kind,
                          label=int(kind == "correct")))

    add(intent, pairs, "correct")
    for i in (i1, i2):
        add(i, pairs, "intent")
    for pair in foils:
        add(intent, rest | {pair}, "misbound_slot")
    for pair in extras:
        add(intent, present | {pair}, "extra_slot")
    add(intent, rest, "missing_slot")
    add(i1, rest | {foils[0]}, "intent_and_slot")
    rng.shuffle(items)
    correct = frame(intent, pairs)
    if (Counter(x["kind"] for x in items) != QUOTA
            or len({compact(x["frame"]) for x in items}) != 11
            or any(x["label"] != int(x["frame"] == correct) for x in items)):
        raise ValueError("Non-unique or mislabeled frame panel: " + row["id"])

    hypotheses = {"intent": sorted({x["frame"]["intent"] for x in items}),
                  "slot": [list(p) for p in sorted({tuple(p) for x in items for p in x["frame"]["slots"]})]}
    branches = {}
    for branch, pool in hypotheses.items():
        # Order and IDs are independent of labels. The two branches have no shared history.
        branches[branch] = [dict(id=fingerprint(row["id"], branch, atom)[:24], candidate=atom,
                                 label=int(atom == intent if branch == "intent" else tuple(atom) in present))
                            for atom in pool]
    return dict(id=row["id"], source="SLURP", source_id=row["source_id"], split=row["split"],
                language=row["language"], speaker=row["speaker"], audio=row["audio"], native=row["native"],
                reference=correct, branches=branches, frames=items)


def blind(row):
    return dict(id=row["id"], audio=row["audio"],
                branches={k: [dict(id=x["id"], candidate=x["candidate"]) for x in v]
                          for k, v in row["branches"].items()},
                frames=[dict(id=x["id"], frame=x["frame"]) for x in row["frames"]])


def controlled_inputs(row, condition):
    """Fixed counterfactual upstream outputs for TRAIN or separate diagnostic evaluation."""
    if condition not in CONDITIONS:
        raise ValueError("Unknown upstream condition")
    public = blind(row)
    ref = row["reference"]
    intents = {ref["intent"]}
    slots = {tuple(s) for s in ref["slots"]}
    if condition in CONDITION_KIND:
        subset = [f for f in row["frames"] if f["kind"] == CONDITION_KIND[condition]]
        if not subset:
            raise ValueError("No matching contrast for this request: " + condition)
        if condition in ("missed_binding", "absent_binding") and "paired_omission_id" in row:
            proposal, = [f["frame"] for f in subset if f["id"] == row["paired_omission_id"]]
        else:
            proposal = min(subset, key=lambda f: fingerprint(condition, f["id"]))["frame"]
        if condition == "extra_intent":
            intents.add(proposal["intent"])
        else:
            intents = {proposal["intent"]}
        slots = {tuple(s) for s in proposal["slots"]}
    if condition == "absent_binding":
        omitted, = {tuple(s) for s in ref["slots"]} - slots
        public["branches"]["slot"] = [x for x in public["branches"]["slot"] if tuple(x["candidate"]) != omitted]
        public["frames"] = [x for x in public["frames"] if list(omitted) not in x["frame"]["slots"]]
    scores = {
        "intent": {x["id"]: 0.9 if x["candidate"] in intents else 0.1 for x in public["branches"]["intent"]},
        "slot": {x["id"]: 0.9 if tuple(x["candidate"]) in slots else 0.1 for x in public["branches"]["slot"]},
    }
    return public, scores


def derive(data, cache, folder):
    base = source.build(data, cache)
    def eligible(split):
        return [r for r in records(base / (split + ".jsonl.gz")) if r["intent"] in INTENTS]

    train = eligible("train")
    bank = train_bank(train)
    stats, files = {}, {}
    for split in SPLITS:
        src = train if split == "train" else eligible(split)
        rows = [make_row(row, bank) for row in src]
        # Balance the default teaching condition across requests, independent of the frame labels.
        for i, row in enumerate(sorted(rows, key=lambda r: fingerprint(VERSION, "condition", r["id"]))):
            condition = CONDITIONS[:-1][i % (len(CONDITIONS) - 1)]
            _, scores = controlled_inputs(row, condition)
            row["upstream_case"] = dict(condition=condition, branches=scores)
        counts = Counter(r["reference"]["intent"] for r in rows)
        if split in ("train", "test") and counts.keys() != INTENTS:
            raise ValueError("Positive intent coverage mismatch")
        kinds = Counter(f["kind"] for r in rows for f in r["frames"])
        stats[split] = dict(recordings=len(rows), frames=sum(kinds.values()), positive=kinds["correct"],
                            negative=sum(kinds.values()) - kinds["correct"], kinds=dict(sorted(kinds.items())),
                            requests_by_intent=dict(sorted(counts.items())),
                            supplied_conditions=dict(sorted(Counter(r["upstream_case"]["condition"]
                                                                     for r in rows).items())),
                            local_labels={k: dict(sorted(Counter(str(x["label"]) for r in rows
                                                for x in r["branches"][k]).items())) for k in ("intent", "slot")})
        for suffix in ("", "-blind", "-upstream"):
            path = folder / (split + suffix + ".jsonl.gz")
            with writer(path) as emit:
                for row in rows:
                    if suffix == "-upstream":
                        emit(dict(id=row["id"], branches=row["upstream_case"]["branches"]))
                    else:
                        emit(blind(row) if suffix else row)
            files[path.name] = content_hash(path)
    return dict(version=VERSION, source_version=source.VERSION, per_recording=QUOTA,
                intents=sorted(INTENTS), counts=stats, files=files)


def build(data, cache):
    data.mkdir(parents=True, exist_ok=True)
    dest = data / VERSION
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp) / VERSION
        staged.mkdir()
        receipt = derive(data, cache, staged)
        if receipt != load(LOCK):
            raise ValueError("Frozen parallel release mismatch")
        (staged / "receipt.json").write_bytes(LOCK.read_bytes())
        for name in ("SLURP-PARALLEL-FRAMES.md", "SLURP-NOTICE.md"):
            (staged / name).write_bytes((ROOT / name).read_bytes())
        if dest.exists():
            for name, expected in receipt["files"].items():
                if content_hash(dest / name) != expected:
                    raise ValueError("Local release mismatch: " + name)
            for path in staged.iterdir():
                if path.suffix != ".gz":
                    path.replace(dest / path.name)
        else:
            staged.rename(dest)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    args = p.parse_args()
    print(build(args.data, args.cache))
