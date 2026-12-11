"""Protocol checks for same-source Top-1 replay, without a speech model."""
import unittest

from spokenfc_chain import STOP, evaluate


class TestSpokenFCChain(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="request", audio={"url": "recording.wav"}, context={}, language="en",
                        actions=["create", "modify"],
                        candidates={"create": "Create", "modify": "Modify", STOP: "Stop"})

    def test_probabilities_and_visibility(self):
        def scorer(packet):
            self.assertEqual(set(packet), {"audio", "candidates", "context", "history", "policy"})
            history = packet["history"]
            action = "create" if not history else "modify" if history[-1]["receipt"] == "applied" else STOP
            return {k: 0.4 if k == action else 0.2 for k in packet["candidates"]}

        result = evaluate([self.row], scorer)
        self.assertEqual((result["recordings"], result["paths"], result["all_paths_exact"]), (1, 3, 1))
        self.assertEqual(result["by_request"][0]["rejection"], [1, 1])

    def test_receipt_blind_and_incomplete_evidence(self):
        def scorer(packet):
            action = "create" if not packet["history"] else "modify"
            return {k: float(k == action) for k in packet["candidates"]}

        result = evaluate([self.row], scorer)
        self.assertEqual(result["success_path_exact"], 1)
        self.assertEqual(result["rejection_path_exact"], 0)
        self.assertEqual(result["all_paths_exact"], 0)
        self.assertAlmostEqual(result["mean_reward"], 1 / 3)
        with self.assertRaises(ValueError):
            evaluate([self.row], lambda _: {"create": 1})


if __name__ == "__main__":
    unittest.main()
