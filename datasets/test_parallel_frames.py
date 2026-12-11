import copy
import unittest
from collections import Counter

from resources import compact
from score_parallel_frames import (CONDITIONS, branch_scores, controlled_inputs, evaluate,
                                   score_file, training_items, upstream_state)
from slurp_parallel_frames import QUOTA, blind, make_row


class ParallelFramesTest(unittest.TestCase):
    def setUp(self):
        raw = dict(id="ex", speaker="s", source_id=1, split="train", language="en", audio={"member": "a.flac"},
                   intent="alarm/set", bindings=[["date", "thursday"], ["time", "seven pm"]],
                   native={"tokens": ["set", "alarm", "thursday", "seven", "pm"]})
        self.bank = (["alarm/set", "alarm/remove", "calendar/set"], {
            "date": ["friday", "monday", "thursday"], "time": ["seven pm", "eight am", "nine pm"],
            "event_name": ["meeting"], "place_name": ["london"], "person": ["pat"], "color_type": ["blue"]})
        self.row = make_row(raw, self.bank)
        self.row["upstream_case"] = dict(condition="both_wrong",
            branches=controlled_inputs(self.row, "both_wrong")[1])
        self.correct = self.row["reference"]

    def test_parallel_permutation_and_unique_ratio(self):
        row = self.row
        self.assertEqual(Counter(f["kind"] for f in row["frames"]), QUOTA)
        self.assertEqual(len({compact(f["frame"]) for f in row["frames"]}), 11)
        public = blind(row)
        def score(packet):
            self.assertEqual(set(packet), {"audio", "kind", "candidate"})
            return 0.2 if packet["kind"] == "intent" else 0.8
        scores = branch_scores(public, score)
        rev = copy.deepcopy(public)
        for pool in rev["branches"].values():
            pool.reverse()
        reverse_scores = branch_scores(rev, score)
        self.assertEqual(scores, reverse_scores)
        self.assertEqual(upstream_state(public, scores), upstream_state(rev, reverse_scores))
        self.assertTrue(all(x["accepted"] for x in upstream_state(public, scores)["slot"]))
        self.assertNotIn("reference", public)
        self.assertTrue(all(set(f) == {"id", "frame"} for f in public["frames"]))

    def test_override_rejections_and_suppress_false_bindings(self):
        def judge(packet):
            self.assertEqual(set(packet), {"audio", "candidate", "upstream"})
            return float(packet["candidate"] == self.correct)
        for condition in CONDITIONS:
            with self.subTest(condition=condition):
                out = evaluate([self.row], None, judge, condition)
                self.assertEqual(out["select_exact"], int(condition != "absent_binding"))
                if condition not in ("reference", "absent_binding"):
                    self.assertEqual(out["recovered_given_error"], 1)
                if out["endorsed_wrong_frames"]:
                    self.assertEqual(out["endorsed_wrong_rejection"], 1)
        cases = list(training_items(self.row))
        self.assertEqual((len(cases), sum(y for _, _, y in cases)), (11, 1))
        zero = evaluate([self.row], None, lambda _: 0, "both_wrong")
        self.assertEqual((zero["negative_accept_rate"], zero["select_exact"]), (0, 0))

    def test_frozen_conditions_and_missing_scores(self):
        public, hints = controlled_inputs(self.row, "extra_binding")
        scores = {x["id"]: float(x["frame"] == self.correct) for x in public["frames"]}
        pred = dict(id=self.row["id"], condition="extra_binding", branches=hints, final=scores)
        self.assertEqual(score_file([self.row], [pred], "extra_binding")["select_exact"], 1)
        with self.assertRaises(ValueError):
            score_file([self.row], [dict(pred, branches={})], "extra_binding")
        with self.assertRaises(ValueError):
            score_file([self.row], [dict(pred, final={})], "extra_binding")
