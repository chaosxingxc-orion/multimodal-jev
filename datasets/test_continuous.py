"""Contract tests with synthetic probabilities; no speech model or external service."""
import unittest

from continuous import (ACTIONS, AVAILABLE, BOOK, GOALS, NONE, PROBES, PROBE_GOLD, QUOTE,
                        SUPPLY, continuation, replay, root_input, score, terminal)
from vab_graph import project_calls


def submission(ident, menu, truth):
    return {"id": ident, "probabilities": {k: float(k in truth) for k in menu}}


class ContinuousTest(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=k, goal=v, audio={"url": "fixture"}) for k, v in GOALS.items()]
        self.roots = {r["id"]: submission(r["id"], PROBES, PROBE_GOLD[r["goal"]]) for r in self.rows}

    def ends(self, episodes):
        return {key: submission(key, ACTIONS, target)
                for _, _, paths in episodes for key, target in paths}

    def test_visible_evidence(self):
        row = self.rows[0]
        self.assertEqual(set(root_input(row)), {"id", "audio", "criteria", "question", "policy"})
        self.assertEqual(continuation(row, set(), False), continuation(row, set(), True))
        self.assertEqual(continuation(row, set(), True)["observations"], {})
        none = continuation(row, {SUPPLY}, False)
        yes = continuation(row, {SUPPLY}, True)
        self.assertNotEqual(none["id"], yes["id"])
        self.assertEqual(none["observations"], {SUPPLY: "The dispatch search returned zero cars."})
        self.assertEqual(none["criteria"], yes["criteria"])

    def test_decisions_depend_on_speech_and_state(self):
        self.assertEqual(terminal("supply", True), {AVAILABLE})
        self.assertEqual(terminal("book", True), {BOOK})
        self.assertEqual(terminal("book", False), {NONE})
        self.assertEqual(terminal("fare", False), terminal("fare", True))
        self.assertEqual(terminal("fare_and_supply", False), {QUOTE, NONE})

    def test_two_world_denominators(self):
        end_inputs, episodes = replay(self.rows, self.roots)
        self.assertEqual(len(end_inputs), 20)
        correct = self.ends(episodes)
        perfect = score(self.rows, self.roots, correct)
        self.assertEqual(perfect["state_sensitive"], dict(requests=7, both_worlds_exact=1, path_exact=1))
        self.assertEqual(perfect["quote_only"]["requests"], 6)
        self.assertEqual(perfect["terminal_brier_correct_first"], 0)
        for _, _, paths in episodes:
            for key, _ in paths:
                correct[key] = submission(key, ACTIONS, paths[0][1])
        blind = score(self.rows, self.roots, correct)
        self.assertEqual(blind["state_sensitive"]["both_worlds_exact"], 0)
        self.assertEqual(blind["quote_only"]["both_worlds_exact"], 1)

    def test_wrong_checks_and_schema(self):
        roots = {r["id"]: submission(r["id"], PROBES, set()) for r in self.rows}
        steps, episodes = replay(self.rows, roots)
        self.assertTrue(all(s["observations"] == {} for s in steps))
        pred = self.ends(episodes)
        actual = score(self.rows, roots, pred)
        self.assertEqual(actual["overall"]["path_exact"], 0)
        self.assertIsNone(actual["terminal_brier_correct_first"])
        with self.assertRaises(ValueError):
            score(self.rows, self.roots, pred)
        roots[self.rows[0]["id"]]["arguments"] = {}
        with self.assertRaises(ValueError):
            replay(self.rows, roots)
        _, oracle = replay(self.rows, None, True)
        self.assertIsNone(score(self.rows, None, self.ends(oracle), True)["first_exact"])

    def test_native_dataflow_does_not_create_a_decision(self):
        menu = {"geo", "fare", "supply"}
        _, edges = project_calls([{"fare": {"start": {"geo": {}}, "end": {"geo": {}}}}], menu)
        self.assertEqual(len({e["source"] for e in edges}), 2)
        _, edges = project_calls([{"fare": {}}, {"supply": {}}], menu)
        self.assertEqual(edges, [])
        _, edges = project_calls([{"geo": {}}, {"fare": {"origin": "{geo.result[0].id}"}}], menu)
        self.assertEqual(edges[0]["kind"], "reference")


if __name__ == "__main__":
    unittest.main()
