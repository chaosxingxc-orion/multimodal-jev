"""Contract checks for the query-free action pilot. These use fixed probabilities."""
import unittest

from action_only import MENU, RECEIPTS, REVIEWED, STOP, packet, replay, worlds


ROWS=[dict(id=k,actions=list(chain),audio={"url":"fixture"}) for k,chain in REVIEWED.items()]


def submission(q, action):
    return dict(id=q["id"],probabilities={key:float(key==action) for key in MENU})


def gold_rounds(rows):
    rounds=[{}, {}, {}]
    for row in rows:
        for actions, feedback in worlds(row):
            history=[]
            for i, required in enumerate(actions):
                q=packet(row,history)
                item=submission(q,required)
                assert rounds[i].setdefault(q["id"],item)==item
                if i<len(feedback):
                    history=history+[dict(action=required,receipt=RECEIPTS[feedback[i]])]
    return rounds


class ActionOnly(unittest.TestCase):
    def test_shared_root_and_full_replay(self):
        predictions=gold_rounds(ROWS)
        self.assertEqual([len(p) for p in predictions],[4,8,2])
        for i,p in enumerate(predictions):
            frontier,_,_=replay(ROWS,predictions[:i])
            self.assertEqual(frontier.keys(),p.keys())
            self.assertTrue(all(set(q["criteria"])==set(MENU) for q in frontier.values()))
        frontier,flags,rounds=replay(ROWS,predictions)
        self.assertFalse(frontier)
        self.assertEqual(sum(map(len,flags.values())),9)
        self.assertTrue(all(all(v) for v in flags.values()))
        self.assertTrue(all(brier==0 for stage in rounds for _,brier in stage.values()))

    def test_wrong_action_ends_only_affected_paths(self):
        r=ROWS[0]
        root=packet(r,[])
        guess={root["id"]:submission(root,STOP)}
        frontier,flags,_=replay([r],[guess])
        self.assertFalse(frontier)
        self.assertEqual(flags[r["id"]],[False,False])
        gold=gold_rounds([r])
        children=replay([r],gold[:1])[0]
        fixed={ident:submission(q,r["actions"][1]) for ident,q in children.items()}
        self.assertEqual(replay([r],[gold[0],fixed])[1][r["id"]],[True,False])
        with self.assertRaises(ValueError):
            replay([r],[guess,fixed])


if __name__=="__main__":
    unittest.main()
