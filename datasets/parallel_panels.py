"""Controlled fusion-only panels and TRAIN node targets on the same proposal sets."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from parallel_select import judge, merge, sample, summarize, targets
from resources import compact, records, writer
from continuous import content_hash
from slurp_parallel import LOCK, SPLITS, load


def atoms(row):
    return dict(intents={row["intent"]}, types={t for t, _ in row["bindings"]},
                values={v for _, v in row["bindings"]})


def balanced_requests(rows, count, seed):
    """Yield a reproducible class-balanced stream over approved training rows supplied by the caller."""
    if type(count) is not int or count < 0:
        raise ValueError("Expected a nonnegative request count")
    by_intent = defaultdict(list)
    for row in rows:
        if row["split"] != "train":
            raise ValueError("Balanced sampling requires TRAIN")
        by_intent[row["intent"]].append(row)
    if not by_intent and count:
        raise ValueError("Empty training pool")
    rng = random.Random(seed)
    order = sorted(by_intent)
    for i in range(count):
        if i % len(order) == 0:
            rng.shuffle(order)
        yield rng.choice(by_intent[order[i % len(order)]])


def distractors(options, salt, count):
    return sorted(options, key=lambda x: hashlib.sha256(compact([salt, x]).encode()).digest())[:count]


def make_panel(row, vocabulary):
    truth = atoms(row)
    # Keep component pools unordered. A wrong cross-binding can contain only correct atoms.
    full = {}
    for group, right in truth.items():
        decoys = distractors(vocabulary[group] - right, row["id"] + "/" + group, 1)
        full[group] = sorted(right.union(decoys))
    missing = dict(full)
    omitted = distractors(truth["values"], row["id"] + "/omit", 1)[0]
    missing["values"] = [v for v in full["values"] if v != omitted]
    return {"complete": [full], "missing": [missing]}


def node_targets(row, draws):
    """Offline reference supervision. Supply is preserved even when gold is unreachable."""
    truth = atoms(row)
    supplied = {k: sorted({v for draw in draws for v in draw[k]}) for k in truth}
    singles = {k: {v: int(v in truth[k]) for v in proposed} for k, proposed in supplied.items()}
    return dict(single=singles, joint=targets(row, draws))


def training_vocabulary(data):
    vocabulary = defaultdict(set)
    for row in records(data / "train.jsonl.gz"):
        for group, values in atoms(row).items():
            vocabulary[group].update(values)
    return vocabulary


def panel_rows(rows, vocabulary, split):
    for row in rows:
        panels = make_panel(row, vocabulary)
        entry = dict(id=row["id"], audio=row["audio"], panels=panels)
        if split == "train":
            entry["targets"] = {k: node_targets(row, draws) for k, draws in panels.items()}
        yield entry


def build_panels(data):
    vocabulary = training_vocabulary(data)
    with TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp)
        for split in SPLITS:
            name = split + "-panels.jsonl.gz"
            with writer(staged / name) as emit:
                for panel in panel_rows(records(data / (split + ".jsonl.gz")), vocabulary, split):
                    emit(panel)
            want = load(LOCK)["panels"][name]
            if content_hash(staged / name) != want:
                raise ValueError("Controlled panel differs from receipt: " + name)
        for path in staged.iterdir():
            out = data / path.name
            if out.exists() and content_hash(out) != content_hash(path):
                raise ValueError("Existing panel differs from receipt: " + path.name)
        for path in staged.iterdir():
            if not (data / path.name).exists():
                path.rename(data / path.name)


def evaluate_panels(rows, panels, score):
    """score(packet) receives one menu with no gold, condition name or paired panel."""
    def score_menu(audio, draws):
        menu = merge(draws)
        packet = dict(audio=audio, draws=draws, candidates=menu)
        return draws, score(packet) if menu else {}
    return _evaluate(rows, panels, score_menu)


def evaluate_supplied(rows, panels, score_probability, seed=0):
    """Every model call returns one scalar for a candidate supplied by the harness."""
    def score_menu(audio, panel_draws):
        # The frozen panel supplies one input pool per condition. Sampling consumes
        # only that pool and its scores; it cannot insert an absent slot value.
        pool, = panel_draws
        branches = {group: {item: score_probability(dict(audio=audio, stage=group, candidate=item))
                            for item in pool[group]} for group in ("intents", "types", "values")}
        draws = sample(branches, compact([seed, audio["member"]]))
        probs = {key: score_probability(dict(audio=audio, stage="joint", draws=draws, candidate=triple))
                 for key, triple in merge(draws).items()}
        return draws, probs
    return _evaluate(rows, panels, score_menu)


def _evaluate(rows, panels, score_menu):
    results = defaultdict(list)
    for row, panel in zip(rows, panels, strict=True):
        if row["id"] != panel["id"]:
            raise ValueError("Panel and source request differ")
        for condition, pools in panel["panels"].items():
            draws, probs = score_menu(row["audio"], pools)
            results[condition].append(judge(row, draws, probs))
    return {k: dict(summarize(v), offered_set_exact=sum(r["local_exact"] for r in v) / len(v))
            for k, v in results.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("release", type=Path)
    build_panels(p.parse_args().release)
