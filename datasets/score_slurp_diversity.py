"""Score actual reading-level decisions, giving each official source sentence equal weight."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from resources import records
from score_parallel_frames import index_predictions, logged_result
from slurp_diversity import expanded, keys, reading_weights
from slurp_parallel_frames import CONDITIONS, supports_condition


def metric(values):
    return {"n": len(values), "rate": mean(values) if values else None}


def score(groups, predictions, training_groups, condition, view, purpose):
    index = index_predictions(predictions, condition)
    train_keys = [set(), set()]
    for row in training_groups:
        if row["split"] != "train":
            raise ValueError("Novelty must be computed using TRAIN sources")
        if any(True for _ in expanded(row, view, purpose)):
            for known, key in zip(train_keys, keys(row)):
                known.add(key)
    decision, delivery, all_voices, paired_mics = [], [], [], []
    slices = defaultdict(list)
    recordings = 0
    for r in groups:
        if not supports_condition(r, condition):
            continue
        items = list(expanded(r, view, purpose))
        if not items:
            continue
        acoustic = [x["acoustic"] for x in items]
        w = reading_weights({"readings": acoustic})
        correct = []
        value = 0.0
        delivered = 0.0
        events = defaultdict(dict)
        for item, take in zip(items, acoustic):
            res = logged_result(item, index, condition)
            correct.append(res["decision_exact"])
            weight = w[take["audio"]["member"]]
            value += weight * res["decision_exact"]
            delivered += weight * res["exact"]
            if take["group"]:
                events[take["group"], take["event"]][take["channel"]] = res["decision_exact"]
        recordings += len(items)

        decision.append(value)
        delivery.append(delivered)
        for name, key, known in zip(("signature", "template"), keys(r), train_keys):
            slices[name + ("_seen" if key in known else "_unseen")].append(value)
        if len({a["group"] for a in acoustic if a["group"]}) > 1:
            all_voices.append(int(all(correct)))
        for channels in events.values():
            if set(channels) == {"close", "distant"}:
                paired_mics.append(int(all(channels.values())))
    if index:
        raise ValueError("Unexpected predictions outside this panel or view")
    return {
        "recordings": recordings,
        "sentence_decision": metric(decision),
        "sentence_delivery": metric(delivery),
        "multispeaker_all_readings_correct": metric(all_voices),
        "dual_mic_both_correct": metric(paired_mics),
        "semantic_slices": {
            s: metric(slices[s])
            for s in ("signature_seen", "signature_unseen", "template_seen", "template_unseen")
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("groups", type=Path)
    p.add_argument("predictions", type=Path)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--condition", choices=("predicted", "assigned", *CONDITIONS), default="predicted")
    p.add_argument("--view", choices=["all", "human", "strict"], default="all")
    p.add_argument("--purpose", choices=["all", "business", "semantic"], default="all")
    args = p.parse_args()
    print(
        json.dumps(
            score(
                records(args.groups),
                records(args.predictions),
                records(args.train),
                args.condition,
                args.view,
                args.purpose,
            ),
            indent=2,
        )
    )
