import unittest

from score_parallel_frames import decision_reward, evaluate, score_file, score_omission_pairs, training_items
from slurp_grounded_frames import make_row
from slurp_parallel_frames import blind, controlled_inputs, supports_condition


def recording(sentence, intent, spans):
    tokens = sentence.split()
    entities = [dict(type=kind, span=ids) for kind, ids in spans]
    pairs = [[kind, " ".join(tokens[i] for i in ids)] for kind, ids in spans]
    return make_row(dict(id="SLURP/train/example", source_id=1, audio={"member": "example.flac"},
                         native=dict(tokens=tokens, entities=entities), bindings=pairs,
                         language="en", split="train", speaker="s", intent=intent))


class GroundedFramesTest(unittest.TestCase):
    def setUp(self):
        self.row = recording("set alarm thursday at seven thirty pm", "alarm/set",
                             [("date", [2]), ("time", [4, 5, 6])])
        self.simple = recording("start the vacuum cleaner", "iot/cleaning", [("device_type", [2, 3])])

    def test_anchored_candidates_and_blinding(self):
        row = self.row
        negatives = [f for f in row["frames"] if not f["label"]]
        self.assertEqual({f["kind"] for f in negatives}, {"missing_slot", "misbound_slot", "extra_slot"})
        self.assertLessEqual(len(negatives), 10)
        for f in negatives:
            self.assertNotEqual(f["frame"], row["reference"])
            for anchor in f["proof"]["anchors"]:
                words = [row["native"]["tokens"][i] for i in anchor["token_indices"]]
                self.assertEqual(" ".join(words), anchor["quote"])
            for _, value in f["frame"]["slots"]:
                self.assertIn(value, {"thursday", "seven", "seven thirty pm"})
        public = blind(row)
        self.assertEqual(set(public), {"id", "audio", "branches", "frames"})
        self.assertTrue(all(set(f) == {"id", "frame"} for f in public["frames"]))

    def test_intent_requires_explicit_secondary_action(self):
        row = recording("remind me to turn off the lights in ten minutes", "calendar/set",
                        [("event_name", [3, 4, 5, 6]), ("time", [8, 9])])
        wrong, = [f for f in row["frames"] if f["kind"] == "intent"]
        self.assertEqual(wrong["frame"]["intent"], "iot/hue_lightoff")
        self.assertEqual(wrong["proof"]["anchors"][0]["quote"], "remind me to turn off the lights")
        self.assertFalse(supports_condition(self.row, "wrong_intent"))

    def test_positive_only_kept_and_inapplicable_condition_excluded(self):
        self.assertEqual([f["label"] for f in self.simple["frames"]], [1])
        out = score_file([self.simple], [], "absent_binding")
        self.assertEqual((out["population"], out["applicable"]), (1, 0))
        self.assertIsNone(out["correct_abstention_given_unavailable"])

    def test_paired_omission_decision_and_delivery(self):
        full, full_scores = controlled_inputs(self.row, "missed_binding")
        masked, masked_scores = controlled_inputs(self.row, "absent_binding")
        for branch in masked_scores:
            self.assertEqual(masked_scores[branch], {k: full_scores[branch][k] for k in masked_scores[branch]})
        missing, = set(full_scores["slot"]) - set(masked_scores["slot"])
        self.assertLess(full_scores["slot"][missing], 0.5)
        self.assertIn(self.row["reference"], [f["frame"] for f in full["frames"]])
        self.assertNotIn(self.row["reference"], [f["frame"] for f in masked["frames"]])
        cases = list(training_items(self.row, "absent_binding"))
        self.assertTrue(cases)
        self.assertTrue(all(y == 0 and set(packet) == {"candidate", "upstream", "audio"}
                            for _, packet, y in cases))
        for condition, rule, expected in [
            ("absent_binding", lambda p: 0, (1, 0)),
            ("absent_binding", lambda p: 1, (0, 0)),
            ("missed_binding", lambda p: 0, (0, 0)),
            ("missed_binding", lambda p: float(p["candidate"] == self.row["reference"]), (1, 1)),
        ]:
            with self.subTest(condition=condition, expected=expected):
                out = evaluate([self.row, self.simple], None, rule, condition)
                self.assertEqual((out["decision_set_exact"], out["delivery_exact"]), expected)
                self.assertEqual((out["population"], out["applicable"]), (2, 1))
        with self.assertRaises(ValueError):
            decision_reward(["generated"], ["offered"], "gold")

    def test_pair_requires_both_correct_on_same_recording(self):
        def log(condition, allow_correct):
            public, scores = controlled_inputs(self.row, condition)
            final = {x["id"]: float(allow_correct and x["frame"] == self.row["reference"])
                     for x in public["frames"]}
            return dict(id=self.row["id"], condition=condition, branches=scores, final=final)
        masked = log("absent_binding", False)
        for accept, rate in [(True, 1), (False, 0)]:
            result = score_omission_pairs([self.row, self.simple], [log("missed_binding", accept)], [masked])
            self.assertEqual((result["population"], result["paired_requests"], result["paired_decision_exact"]),
                             (2, 1, rate))
        with self.assertRaises(ValueError):
            score_omission_pairs([self.row], [], [masked])
