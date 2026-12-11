"""Contract checks for real branching, closed-loop flow, and test-first gating."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from decision_rules_v3 import RULES, target_path
from state_data import build, template
from state_eval import advance, iterate, packet, score, supervision


def fixture(name):
    return dict(id="fixture-"+name,language="en",policy=name,audio={"url":"fixture"},
                source="fixture",evidence="fixture")


def prob(q,target):
    return dict(id=q["id"],probabilities={k:float(k in target) for k in q["criteria"]})


class Tests(unittest.TestCase):
    def setUp(self):
        self.rows=[fixture(name) for name in RULES]
        self.pred=[{}, {}, {}]
        for r in self.rows:
            self.assertNotEqual(target_path(r["policy"],0)[-1],target_path(r["policy"],1)[-1])
            for q in supervision(r):
                stage=len(q["history"])
                self.pred[stage][q["id"]]=prob(q,q["positive"])

    def test_paired_action_paths(self):
        self.assertEqual(score(self.rows,self.pred)["results"]["overall"]["both_worlds_exact"],1)
        with self.assertRaises(ValueError):
            score(self.rows,self.pred[:2])
        self.assertEqual(len(self.pred[2]),2)
        for world in (0,1):
            q=packet(fixture("fdb-commute"),[])
            self.assertEqual(set(q),{"id","audio","history","policy","criteria","question"})
            history=advance(fixture("fdb-commute"),world,[],["search_apartments"])
            self.assertNotIn("minutes",str(history))
            self.assertEqual(len(advance(fixture("fdb-commute"),world,history,["calculate_commute"])),2)

    def test_frozen_and_reversed_predictions(self):
        r=fixture("power_off")
        root=packet(r,[])
        inputs=iterate([r],[{root["id"]:prob(root,["power.read"])}])[0][1]
        fixed={i:prob(q,["power.off"]) for i,q in inputs.items()}
        report=score([r],[{root["id"]:prob(root,["power.read"])},fixed])["results"]["overall"]
        self.assertEqual(report["path_exact"],0.5)
        self.assertEqual(report["both_correct_n"],0)

    def test_off_path_evidence(self):
        r=fixture("cancel_event")
        root=packet(r,[])
        guesses={root["id"]:prob(root,["timer.read"])}
        children=iterate([r],[guesses])[0][1]
        self.assertEqual(len(children),1)
        q=next(iter(children.values()))
        self.assertEqual(set(q["history"][0]["observations"]),{"timer.read"})
        report=score([r],[guesses,{q["id"]:prob(q,["calendar.cancel"])}])
        self.assertEqual(report["results"]["overall"]["both_correct_n"],0)
        with self.assertRaises(ValueError):
            iterate([r],[{root["id"]:dict(guesses[root["id"]],arguments={})}])

    def test_split_gate_and_template(self):
        with TemporaryDirectory() as tmp, self.assertRaises(FileNotFoundError):
            build(Path(tmp),Path(tmp),"train")
        def row(name):
            return dict(source="CATSLU",text="导航到"+name,native=[["inform","终点名称",name]])
        self.assertEqual(template(row("南京")),template(row("上海")))

    def test_extended_rules_and_text_weighting(self):
        import decision_rules_scale as rules
        from scale_compare import summarize
        from scale_data import representatives
        rows=[dict(fixture(name),text=name) for name in rules.RULES]
        pred=[{}, {}, {}]
        for r in rows:
            self.assertNotEqual(rules.target_path(r["policy"],0)[-1],rules.target_path(r["policy"],1)[-1])
            for q in supervision(r,rules):
                pred[len(q["history"])][q["id"]]=prob(q,q["positive"])
        self.assertEqual(score(rows,pred,rules)["results"]["overall"]["both_correct_n"],len(rows))
        self.assertEqual(len(representatives([rows[0],rows[0],dict(rows[0],language="zh")])),2)
        self.assertEqual(summarize({"same request":[1,1,1],"another":[-1]})["difference_b_minus_a"],0)


if __name__=="__main__":
    unittest.main()
