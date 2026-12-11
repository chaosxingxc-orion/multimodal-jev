"""Build and replay intent, bound slot/value queries, and a final frame decision."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import tempfile

from continuous import content_hash
from harness import evidence_for_menu
from resources import ROOT, compact, load, records, writer
import slurp_parallel as source


VERSION = "slurp-decision-chain-v1"
LOCK = ROOT / "locks" / (VERSION + ".json")
ORDER = ("train", "devel", "test")
QUESTIONS = {
    "intent": "Does the utterance request this primary intent?",
    "slot": "Should this slot/value pair now be added to the accepted intent? Accept each supported pair only once.",
    "final": "Does this proposal exactly describe the request, with its intent and every proposed pair already accepted?",
}


def fingerprint(*parts):
    return hashlib.sha256(compact(parts).encode()).hexdigest()


def frame(intent, pairs):
    return dict(intent=intent, slots=[list(x) for x in sorted(set(pairs))])


def query(kind, candidate):
    return dict(kind=kind, question=QUESTIONS[kind], candidate=candidate)


def target(reference, q, history):
    """Evaluate against the actual prefix. A rejected duplicate may be reconsidered."""
    kind, value = q["kind"], q["candidate"]
    if kind == "intent":
        return int(value == reference["intent"])
    accepted_intent = history[0]["candidate"] if history[0]["decision"] else None
    accepted = {tuple(h["candidate"]) for h in history if h["kind"] == "slot" and h["decision"]}
    if kind == "slot":
        return int(accepted_intent == reference["intent"] and value in reference["slots"]
                   and tuple(value) not in accepted)
    if kind == "final":
        proposed = {tuple(pair) for pair in value["slots"]}
        required = {tuple(pair) for pair in reference["slots"]}
        return int(accepted_intent == value["intent"] == reference["intent"] and proposed == required
                   and len(proposed) == len(value["slots"]) and proposed <= accepted)
    raise ValueError("Unknown decision kind: " + kind)


def append_decision(history, q, decision):
    history.append(dict(kind=q["kind"], candidate=q["candidate"], decision=decision))


def train_bank(rows):
    types = defaultdict(set)
    intents = set()
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Foil bank must use TRAIN only")
        intents.add(row["intent"])
        for t, v in row["bindings"]:
            types[t].add(v)
    return sorted(intents), {k: sorted(v) for k, v in sorted(types.items())}


def construct(row, bank):
    rng = random.Random(fingerprint(VERSION, row["id"]))
    intents, vocabulary = bank
    intent = row["intent"]
    pairs = [tuple(x) for x in row["bindings"]]
    rng.shuffle(pairs)
    true = set(pairs)
    truth = frame(intent, pairs)
    other_intents = [i for i in intents if i != intent]
    same_domain = [i for i in other_intents if i.split("/")[0] == intent.split("/")[0]]
    other_intent = rng.choice(same_domain or other_intents)
    # Prefer a genuine within-utterance cross-binding for the changed-type probe.
    cross = [(p, (t, p[1])) for p in pairs for t in sorted({t for t, _ in pairs})
             if (t, p[1]) not in true]
    if cross:
        pivot, type_foil = rng.choice(cross)
    else:
        pivot = rng.choice(pairs)
        type_foil = rng.choice([(t, pivot[1]) for t in vocabulary if (t, pivot[1]) not in true])
    tokens = " " + source.norm(" ".join(row["native"]["tokens"])) + " "
    alternatives = [(pivot[0], v) for v in vocabulary.get(pivot[0], ())
                    if (pivot[0], v) not in true and " " + v + " " not in tokens]
    if not alternatives:
        alternatives = [(t, v) for t, values in vocabulary.items() for v in values
                        if v != pivot[1] and (t, v) not in true and " " + v + " " not in tokens]
    value_foil = rng.choice(alternatives)
    def insert(item):
        seq = list(pairs)
        seq.insert(rng.randrange(len(seq) + 1), item)
        return seq

    with_value, with_type = insert(value_foil), insert(type_foil)
    missing = [p for p in pairs if p != pivot]
    replaced = [type_foil if p == pivot else p for p in pairs]
    variants = [
        ("complete", intent, pairs, truth),
        ("reject_value_foil", intent, with_value, truth),
        ("reject_type_foil", intent, with_type, truth),
        ("repeat_pair", intent, insert(pivot), truth),
        ("wrong_intent", other_intent, pairs, frame(other_intent, pairs)),
        ("wrong_binding_in_final", intent, with_type, frame(intent, replaced)),
        ("omitted_in_final", intent, pairs, frame(intent, missing)),
        ("missing_prior_support", intent, replaced, truth),
    ]
    rng.shuffle(variants)
    chains = []
    for variant, proposed_intent, slots, final in variants:
        queries = [query("intent", proposed_intent), *(query("slot", list(pair)) for pair in slots),
                   query("final", final)]
        history, labels = [], []
        for q in queries:
            label = target(truth, q, history)
            labels.append(label)
            append_decision(history, q, label)
        chains.append(dict(id=fingerprint(row["id"], queries)[:24], variant=variant,
                           queries=queries, teacher_labels=labels))
    if len({c["id"] for c in chains}) != 8 or sum(c["teacher_labels"][-1] for c in chains) != 4:
        raise ValueError("Unbalanced or duplicated chain fixture for " + row["id"])
    return dict(id=row["id"], source="SLURP", split=row["split"], source_id=row["source_id"],
                language=row["language"], speaker=row["speaker"], audio=row["audio"], native=row["native"],
                reference=truth, chains=chains)


def statistics(rows):
    nodes = defaultdict(Counter)
    depths, positions, intents = Counter(), defaultdict(Counter), Counter()
    for row in rows:
        intents[row["reference"]["intent"]] += 1
        for c in row["chains"]:
            depths[len(c["queries"])] += 1
            for i, (q, y) in enumerate(zip(c["queries"], c["teacher_labels"], strict=True), 1):
                nodes[q["kind"]][str(y)] += 1
                if q["kind"] == "slot":
                    positions[str(i)][str(y)] += 1
    return dict(requests=len(rows), chains=sum(depths.values()), steps=sum(k*v for k,v in depths.items()),
                decisions_per_chain=dict(sorted(depths.items())), labels=dict(nodes),
                slot_labels_by_position=dict(positions), requests_by_intent=dict(sorted(intents.items())))


def training_steps(rows):
    """Teacher prefixes; equal loss mass for each intent, node kind and binary target."""
    strata = Counter()
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Step supervision must come from TRAIN")
        for c in row["chains"]:
            for q, y in zip(c["queries"], c["teacher_labels"], strict=True):
                strata[row["reference"]["intent"], q["kind"], y] += 1
    size = sum(strata.values())
    for row in rows:
        for c in row["chains"]:
            history = []
            for i, (q, y) in enumerate(zip(c["queries"], c["teacher_labels"], strict=True), 1):
                key = (row["reference"]["intent"], q["kind"], y)
                yield dict(request_id=row["id"], chain_id=c["id"], step=i, audio=row["audio"],
                           history=history.copy(), query=q, label=y, weight=size/(len(strata)*strata[key]))
                append_decision(history, q, y)


def blind(rows, out):
    with writer(out) as emit:
        for row in rows:
            for chain in row["chains"]:
                emit(dict(id=chain["id"], audio=row["audio"], queries=chain["queries"]))


def derive(data, cache, folder):
    base = source.build(data, cache)
    bank = train_bank(records(base / "train.jsonl.gz"))
    files, counts = {}, {}
    for split in ORDER:
        rows = [construct(r, bank) for r in records(base / (split + ".jsonl.gz"))]
        path = folder / (split + ".jsonl.gz")
        with writer(path) as emit:
            for row in rows:
                emit(row)
        files[path.name] = content_hash(path)
        counts[split] = statistics(rows)
        if split == "train":
            steps = folder / "train-steps.jsonl.gz"
            with writer(steps) as emit:
                for item in training_steps(rows):
                    emit(item)
            files[steps.name] = content_hash(steps)
        else:
            public = folder / (split + "-blind.jsonl.gz")
            blind(rows, public)
            files[public.name] = content_hash(public)
    return dict(version=VERSION, source_version=source.VERSION, files=files, counts=counts)


def build(data, cache):
    data.mkdir(exist_ok=True, parents=True)
    dest = data / VERSION
    with tempfile.TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp) / VERSION
        staged.mkdir()
        receipt = derive(data, cache, staged)
        if json.loads(json.dumps(receipt)) != load(LOCK):
            raise ValueError("Derived decision chains differ from the frozen receipt")
        (staged / "receipt.json").write_bytes(LOCK.read_bytes())
        for name in ("SLURP-NOTICE.md", "SLURP-DECISION-CHAIN.md"):
            (staged / name).write_bytes((ROOT / name).read_bytes())
        if dest.exists():
            for name, sha in receipt["files"].items():
                if content_hash(dest / name) != sha:
                    raise ValueError("Existing chain manifest differs: " + name)
            for p in staged.iterdir():
                if p.suffix != ".gz":
                    p.replace(dest / p.name)
        else:
            staged.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.data, args.cache))
