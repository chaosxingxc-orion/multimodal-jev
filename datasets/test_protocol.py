"""Contract checks with invented scores. No model, network or corpus required."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest

from branch import intents
from evaluate import score
from harness import choose, collect_membership, evidence_for_menu, select
from train import sample


class ProtocolTests(unittest.TestCase):
    def test_policy_boundary(self):
        menu = {"a":"apple","b":"banana"}
        values = collect_membership("audio", {}, menu, lambda _, __, item: {"apple":.45,"banana":.3}[item])
        self.assertEqual(choose(values),"a")
        self.assertEqual(select(values),[])
        self.assertEqual(select({"a":.5,"b":.8}),["a","b"])
        self.assertEqual(choose(evidence_for_menu(["b","a"],{"a":.5,"b":.5},"menu")),"b")
        with self.assertRaises(ValueError):
            evidence_for_menu(menu,values,"menu")

    def test_immediate_children(self):
        tree = "[IN:R [SL:X [IN:A [SL:Y [IN:INNER ] ] ] ] [SL:Z [IN:B ] ] ] | "
        self.assertEqual(intents(tree),("R",["A","B"]))

    def test_predicted_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name, obj in {"menus":{"stop":{"R":"root","S":"other"}},"branches":{"R":{"A":"child"}},
                               "restricted":[]}.items():
                (root/(name+".json")).write_text(json.dumps(obj),encoding="utf8")
            r=dict(id="1",task="stop",language="en",context={},menu="stop",positive=["R"],branch_gold=["A"])
            with gzip.open(root/"stop-branch.jsonl.gz","wt",encoding="utf8") as f:
                print(json.dumps(r),file=f)
            def submit(parent,child,p):
                record={"probabilities":{"R":p,"S":1-p},"branch_root":parent,"branch_probabilities":child}
                return score(root,"stop-branch",{"1":record},"menu")["overall"]
            self.assertEqual(submit("R",{"A":.6},.8)["end_to_end"],1)
            self.assertEqual(submit("S",{},.2)["end_to_end"],0)
            with self.assertRaises(ValueError):
                submit("R",{"A":1},.2)
            with self.assertRaises(ValueError):
                score(root,"stop-branch",{},"menu")

    def test_family_balancing(self):
        rows=[dict(id=str(i),language="en",task="stop",positive=["A"],speaker=str(i%2),family=str(i//2))
              for i in range(8)]
        picks=list(sample(rows,12,3,{}))
        self.assertEqual(len({r["family"] for r in picks}),3)
        self.assertEqual(picks,list(sample(rows[::-1],12,3,{})))


if __name__=="__main__":
    unittest.main()
