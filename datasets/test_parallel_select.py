import unittest

from decision_plan import evaluate_once, history_key
from parallel_panels import balanced_requests, evaluate_supplied, node_targets
from parallel_select import candidate, evaluate, gold, judge, merge, sample, score_file
from resources import compact
from serial_execution_train import STOP


class ParallelSelectTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="sample", audio={"member": "rec.flac"}, intent="alarm/set",
                        bindings=[("date", "tomorrow"), ("time", "six")])
        self.draw = dict(intents=["alarm/set"], types=["time", "date"], values=["six", "tomorrow"])

    def test_swapped_binding_and_missing_supply(self):
        menu = merge([self.draw, self.draw])
        labels = node_targets(self.row, [self.draw])
        swapped = candidate("alarm/set", "date", "six")
        self.assertEqual(labels["joint"][swapped], {"label": 0, "swapped": True})
        self.assertEqual(labels["single"]["values"]["six"], 1)
        self.assertEqual(len(menu), 4)
        result = judge(self.row, [self.draw], {k: 1 for k in menu})
        self.assertEqual((result["complete"], result["exact"], result["swapped_accepted"]), (True, False, 2))
        subset = [dict(self.draw, values=["six"])]
        result = judge(self.row, subset, {k: int(k in gold(self.row)) for k in merge(subset)})
        self.assertEqual((result["exact"], result["local_exact"], result["offered_correct"]), (False, True, 1))
        self.assertFalse(judge(self.row, [], {})["exact"])
        with self.assertRaises(ValueError):
            judge(self.row, [self.draw], {})

    def test_balanced_training_stream(self):
        rows = [dict(split="train", intent=i) for i in ("A", "A", "B")]
        picked = list(balanced_requests(rows, 20, 0))
        self.assertEqual(sum(r["intent"] == "A" for r in picked), 10)
        with self.assertRaises(ValueError):
            list(balanced_requests([dict(split="test", intent="A")], 1, 0))

    def test_supplied_candidate_scalar_only(self):
        panel = {"id": self.row["id"], "panels": {"complete": [self.draw],
                 "missing": [dict(self.draw, values=["six"])]}}
        def score(packet):
            self.assertEqual(packet["audio"], self.row["audio"])
            if packet["stage"] == "joint":
                self.assertEqual(set(packet), {"audio", "stage", "draws", "candidate"})
                return float(candidate(*packet["candidate"]) in gold(self.row))
            self.assertEqual(set(packet), {"audio", "stage", "candidate"})
            self.assertIn(packet["candidate"], self.draw[packet["stage"]])
            return 0.9
        result = evaluate_supplied([self.row], [panel], score)
        self.assertEqual(result["complete"]["exact"], 1)
        self.assertEqual(result["missing"]["exact"], 0)
        self.assertEqual(result["missing"]["offered_set_exact"], 1)
        with self.assertRaises(ValueError):
            evaluate_supplied([self.row], [panel], lambda _: {"new_slot": "tomorrow"})

    def test_sampling_and_one_pass_parity(self):
        branches = {k: {v: 0.8 for v in vs} for k, vs in self.draw.items()}
        key = compact([0, self.row["audio"]["member"]])
        ds = sample(branches, key)
        self.assertEqual(ds, sample(branches, key))
        scores = {k: int(k in gold(self.row)) for k in merge(ds)}
        logged = score_file([self.row], {"sample": dict(branches=branches, probabilities=scores)}, 0)
        def final(packet):
            self.assertEqual(set(packet), {"audio", "draws", "candidates"})
            return scores
        live = evaluate([self.row], lambda _: branches["intents"],
                        lambda _: (branches["types"], branches["values"]), final)
        self.assertEqual(logged, live)
        self.assertEqual(live["exact"], 1)
        draws = [dict(intents=["A"], types=["t"], values=["a"]), dict(intents=["B"], types=["s"], values=["b"])]
        self.assertEqual(len(merge(draws)), 2)

    def test_one_forward_contingent_plan(self):
        calls = []
        row = dict(id="seq", audio={"sha256": "rec"}, context={}, language="en",
                   actions=["A", "B"], candidates={"A": "create", "B": "update", STOP: "stop"})
        def propose(packet):
            self.assertEqual(packet["history"], [])
            calls.append(1)
            histories = [([], "A"), ([("A", "applied")], "B"),
                         ([("A", "rejected_no_change")], STOP),
                         ([("A", "applied"), ("B", "rejected_no_change")], STOP)]
            return {history_key([dict(action=a, receipt=r) for a, r in h]):
                    {k: int(k == target) for k in packet["candidates"]} for h, target in histories}
        self.assertEqual(evaluate_once([row], propose)["all_paths_exact"], 1)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
