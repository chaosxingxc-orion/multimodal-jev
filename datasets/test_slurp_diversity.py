import unittest

from score_slurp_diversity import score
from slurp_diversity import (
    ambiguous_channels,
    expanded,
    features,
    keys,
    make_source,
    reading_weights,
    synthetic_readings,
    weights,
)
from slurp_parallel_frames import controlled_inputs


def take(group, event, channel):
    name = f"{group}-{event}-{channel}"
    return {
        "speaker": "FE-" + group,
        "group": group,
        "event": event,
        "channel": channel,
        "quality": "strict",
        "audio": {"archive": "official", "member": name},
    }


def source(tokens, ids, slot="time"):
    return {
        "slurp_id": 445,
        "intent": "alarm_set",
        "scenario": "alarm",
        "action": "set",
        "sentence": " ".join(tokens),
        "sentence_annotation": "original",
        "tokens": [{"id": i, "surface": t} for i, t in enumerate(tokens)],
        "entities": [{"type": slot, "span": ids}],
    }


class DiversityTest(unittest.TestCase):
    def test_captured_channels_must_share_source(self):
        first = {
            "slurp_id": 1,
            "recordings": [{"file": "a.flac"}, {"file": "b.flac"}, {"file": "b-headset.flac"}],
        }
        second = {"slurp_id": 2, "recordings": [{"file": "a-headset.flac"}]}
        self.assertEqual(ambiguous_channels({"train": [first], "test": [second]}), {"a"})

    def setUp(self):
        self.takes = [
            take("1", "3", "close"),
            take("1", "3", "distant"),
            take("1", "4", "close"),
            take("2", "5", "distant"),
        ]
        self.raw = source(["wake", "me", "at", "seven", "thirty"], [3, 4])
        self.row = make_source(self.raw, "test", self.takes)

    def test_type_signature_and_lexical_form(self):
        a = self.row
        b = make_source(source(["wake", "me", "at", "eight"], [3]), "train", self.takes)
        c = make_source(source(["set", "alarm", "eight"], [2]), "train", self.takes)
        self.assertEqual(features(a)["template"], "wake me at {time}")
        self.assertEqual(keys(a), keys(b))
        self.assertEqual(keys(a)[0], keys(c)[0])
        self.assertNotEqual(keys(a)[1], keys(c)[1])
        self.assertNotEqual(a["reference"], b["reference"])

    def test_sampling_separates_speaker_event_and_channel(self):
        self.assertEqual(list(reading_weights(self.row).values()), [0.125, 0.125, 0.25, 0.5])
        trained = dict(self.row, split="train")
        (weight,) = list(weights([trained]))
        self.assertEqual(weight["probability"], 1)
        self.assertEqual(sum(weight["reading_probability"].values()), 1)
        self.assertEqual(len(list(expanded(self.row, "strict", "business"))), 4)

    def test_synthetic_requires_matching_gold_and_sentence(self):
        mirror = dict(self.raw, recordings=[{"file": "a.flac", "status": "synthetic", "wer": 0}])
        (result,) = synthetic_readings(self.raw, mirror, {"a.flac": 1})
        self.assertIsNone(result["group"])
        self.assertEqual(result["quality"], "official_tts")
        self.assertEqual(synthetic_readings(self.raw, dict(mirror, entities=[]), {"a.flac": 1}), [])
        self.assertEqual(synthetic_readings(self.raw, mirror, {"a.flac": 2}), [])

    def test_group_scores_not_microphone_weighted(self):
        logs = []
        gold = self.row["reference"]
        for item in expanded(self.row, "all", "all"):
            public, hints = controlled_inputs(item, "reference")
            correct = item["acoustic"]["group"] == "1"
            logs.append(
                {
                    "id": item["id"],
                    "condition": "reference",
                    "branches": hints,
                    "final": {f["id"]: float(correct and f["frame"] == gold) for f in public["frames"]},
                }
            )
        result = score([self.row], logs, [dict(self.row, split="train")], "reference", "all", "all")
        self.assertEqual(result["sentence_decision"], {"n": 1, "rate": 0.5})
        self.assertEqual(result["multispeaker_all_readings_correct"], {"n": 1, "rate": 0})
        self.assertEqual(result["dual_mic_both_correct"], {"n": 1, "rate": 1})
        self.assertEqual(result["semantic_slices"]["template_seen"]["n"], 1)
