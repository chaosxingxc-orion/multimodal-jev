"""Deterministic contract tests for the two single-step readouts."""
import unittest

from unified import score


def example(ident, task, gold):
    row = dict(id=ident, task=task, language="en", positive=gold, source="fixture")
    return row, {"a":"first", "b":"second"}, "question", {}


def predict(ident, a, b):
    # The reference menu controls tie-breaking, even in reversed submission order.
    return dict(id=ident, probabilities={"b":b, "a":a})


class TestUnified(unittest.TestCase):
    def test_joint_readout_on_mixed_population(self):
        rows = [example("low","stop",["a"]), example("both","slurp",["a"]),
                example("boundary","slurp",["b"]), example("multi","a2t",["a","b"]),
                example("empty","entity",[]), example("one","entity",["b"])]
        submissions = [predict("one",0,.8), predict("empty",.2,.3), predict("low",.49,.31),
                       predict("boundary",.5,.5), predict("both",.82,.63), predict("multi",.9,.9)]
        results = score(rows, submissions, "all", {})["results"]
        overall = results["overall"]
        self.assertEqual(overall["select"]["n"],6)
        self.assertEqual(overall["select"]["exact_n"],3)
        self.assertEqual(overall["select"]["candidate_n"],12)
        self.assertEqual((overall["select"]["tp"],overall["select"]["fp"],overall["select"]["fn"]),(5,2,1))
        self.assertEqual(overall["choice"]["n"],3)
        self.assertEqual(overall["choice"]["correct_n"],2)
        self.assertEqual(overall["choice"]["select_exact_n"],0)
        self.assertEqual(overall["choice"]["top1_correct_select_wrong_n"],2)
        self.assertEqual(overall["singleton_gold_diagnostic"],dict(n=4,top1=.75))
        self.assertEqual(results["task/slurp"]["choice"]["macro_f1"],1/3)
        self.assertEqual(results["task/entity"]["select"]["any_accept_given_empty"],0)

    def test_external_choice_uses_official_answer_and_same_threshold(self):
        r = dict(id="m",gold="first")
        rows = [(r,{"a":"first","b":"second"},"question",{})]
        report = score(rows,[predict("m",.5,.3)],"mmsu_full_reference",{})["results"]["overall"]
        self.assertEqual(report["select"]["exact"],report["choice"]["top1"])
        self.assertEqual(report["select"]["member_brier"],(.25+.09)/2)
        with self.assertRaises(ValueError):
            score([(r,{"a":"first","b":"first"},"q",{})],[],"mmsu_full_reference",{})

    def test_incomplete_or_malformed_submission(self):
        rows = [example("one","slurp",["a"])]
        valid = predict("one",.8,.2)
        for submissions in ([], [valid,valid], [predict("other",1,0)], [predict("one",float("nan"),0)],
                            [dict(id="one",probabilities={"a":.4})], [dict(valid,gold="a")]):
            with self.subTest(submissions=submissions), self.assertRaises(ValueError):
                score(rows,submissions,"all",{})
        with self.assertRaises(ValueError):
            score(rows+rows,[valid],"all",{})


if __name__=="__main__":
    unittest.main()
