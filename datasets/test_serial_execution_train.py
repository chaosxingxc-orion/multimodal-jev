"""Check every accepted and every first-deviation decision in the released rules."""
import unittest

from resources import load
from serial_execution_train import LOCK, STOP, rollout


class TestExecutionRewards(unittest.TestCase):
    def test_receipts_and_wrong_choices(self):
        lock = load(LOCK)
        menus = lock["menus"]
        self.assertEqual(set(menus["en"]), set(menus["zh"]))
        for p in lock["picks"]:
            row = dict(p, context={})
            actions = row["actions"]
            for reject in (None, *range(len(actions))):
                with self.subTest(episode=row["id"], reject=reject):
                    target = actions if reject is None else [*actions[:reject + 1], STOP]
                    seen = []

                    def teacher(packet):
                        self.assertEqual(set(packet), {"audio", "context", "policy", "candidates", "history"})
                        self.assertEqual(list(packet["candidates"]), list(menus[row["language"]]))
                        seen.append(packet)
                        return target[len(packet["history"])]

                    result = rollout(row, teacher, reject_at=reject, menus=menus)
                    self.assertEqual(result["reward"], 1)
                    self.assertEqual(result["business_completed"], reject is None)
                    if reject is not None:
                        self.assertEqual(seen[-1]["history"][-1]["receipt"], "rejected_no_change")
                    for i, correct in enumerate(target):
                        for wrong in set(menus[row["language"]]) - {correct}:
                            decisions = iter([*target[:i], wrong])
                            result = rollout(row, lambda _: next(decisions), reject_at=reject, menus=menus)
                            self.assertEqual((result["reward"], result["failed_step"]), (0, i + 1))


if __name__ == "__main__":
    unittest.main()
