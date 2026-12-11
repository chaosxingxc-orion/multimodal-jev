import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from resources import records, writer
from score_decision_chain import chain_reward, replay, score_file
from slurp_decision_chain import blind, construct, target, training_steps


class TestDecisionChain(unittest.TestCase):
    def setUp(self):
        row = dict(id="SLURP/train/demo", source_id=1, split="train", speaker="s1", language="en",
                   audio={"member": "demo.flac"}, native={"tokens": ["alarm", "thursday", "seven", "pm"]},
                   intent="alarm/set", bindings=[["date", "thursday"], ["time", "seven pm"]])
        bank = (["alarm/remove", "alarm/set"], {"date": ["friday", "thursday"], "time": ["noon", "seven pm"]})
        self.row = construct(row, bank)
        self.chains = {c["variant"]: c for c in self.row["chains"]}

    def test_local_and_final_labels(self):
        self.assertEqual(len(self.chains), 8)
        self.assertEqual(sum(c["teacher_labels"][-1] for c in self.chains.values()), 4)
        self.assertEqual(self.chains["complete"]["teacher_labels"], [1, 1, 1, 1])
        self.assertEqual(self.chains["omitted_in_final"]["teacher_labels"], [1, 1, 1, 0])
        self.assertEqual(self.chains["wrong_intent"]["teacher_labels"], [0, 0, 0, 0])
        self.assertEqual(self.chains["missing_prior_support"]["queries"][-1], self.chains["complete"]["queries"][-1])
        self.assertEqual(self.chains["missing_prior_support"]["teacher_labels"][-1], 0)
        for c in self.chains.values():
            trace = replay(self.row, c, lambda p: target(self.row["reference"], p["query"], p["history"]))
            self.assertEqual(chain_reward(trace), 1)
            self.assertEqual([s["y"] for s in trace], c["teacher_labels"])

    def test_dynamic_replay_and_reward(self):
        c = self.chains["complete"]
        def miss_first_pair(p):
            self.assertEqual(set(p), {"audio", "history", "query"})
            return int(len(p["history"]) != 1)
        actual = replay(self.row, c, miss_first_pair)
        teacher = replay(self.row, c, miss_first_pair, "teacher")
        self.assertEqual((actual[-1]["y"], teacher[-1]["y"]), (0, 1))
        self.assertEqual(chain_reward(actual), 0)
        rep = self.chains["repeat_pair"]
        seen = set()
        def miss_then_recover(p):
            if p["query"]["kind"] == "slot":
                k = tuple(p["query"]["candidate"])
                if k not in seen:
                    seen.add(k)
                    return 0
            return 1
        trace = replay(self.row, rep, miss_then_recover)
        self.assertEqual(sum(q["y"] for q in trace if q["kind"] == "slot"), 3)
        with self.assertRaises(ValueError):
            replay(dict(self.row, split="test"), c, lambda _: 0.5, sample_action=lambda _: 1)
        with self.assertRaises(ValueError):
            replay(self.row, c, lambda _: float("nan"))

    def test_blind_export_weights_and_trace_prefix(self):
        mass = defaultdict(float)
        for item in training_steps([self.row]):
            mass[item["query"]["kind"], item["label"]] += item["weight"]
        self.assertEqual(len(mass), 6)
        self.assertLess(max(mass.values()) - min(mass.values()), 1e-9)
        with tempfile.TemporaryDirectory() as tmp:
            m, b, p = [Path(tmp)/(s+".jsonl.gz") for s in ("ref", "blind", "pred")]
            with writer(m) as emit:
                emit(self.row)
            blind([self.row], b)
            for public in records(b):
                self.assertEqual(set(public), {"id", "audio", "queries"})
                self.assertTrue(all(set(q) == {"kind", "candidate", "question"} for q in public["queries"]))
            preds = []
            for c in self.chains.values():
                labels = c["teacher_labels"]
                preds.append(dict(id=c["id"], mode="rollout", steps=[
                    dict(prefix=labels[:i], p=float(y)) for i, y in enumerate(labels)]))
            with writer(p) as emit:
                for pred in preds:
                    emit(pred)
            self.assertEqual(score_file(m, p, "rollout")["chain_exact"], 1)
            preds[0]["steps"][-1]["prefix"] = []
            with writer(p) as emit:
                for pred in preds:
                    emit(pred)
            with self.assertRaises(ValueError):
                score_file(m, p, "rollout")
