import unittest

import slurp_coverage as coverage
from slurp_parallel import correct_recording


def example(intent, sentence, spans):
    words = sentence.split()
    return dict(id=sentence, intent=intent, split="train", speaker="u-1", source_id=1, language="en",
                audio={"member": "example.flac"},
                native=dict(tokens=words, entities=[dict(type=t, span=ids) for t, ids in spans]),
                bindings=[[t, " ".join(words[i] for i in ids)] for t, ids in spans])


class SlurpCoverageTest(unittest.TestCase):
    def test_no_slots_and_audio_quality(self):
        raw = example("audio/volume_down", "lower the volume", [])
        self.assertEqual(coverage.panel_for(raw), "train-semantic")
        self.assertEqual(coverage.grounded.make_row(raw)["branches"]["slot"], [])
        rec = dict(status="correct", wer=0, ent_wer=None)
        self.assertTrue(correct_recording(rec, False))
        self.assertFalse(correct_recording(rec, True))
        self.assertFalse(correct_recording(dict(rec, wer=0.2), False))
        self.assertFalse(correct_recording(dict(rec, status="incorrect"), False))
        self.assertTrue(correct_recording(dict(rec, ent_wer=0), True))

    def test_role_swap_requires_original_connector(self):
        args = ("play/music", "play firework by katy perry", [("song_name", [1]), ("artist_name", [3, 4])])
        raw = example(*args)
        self.assertEqual(coverage.panel_for(raw), "train")
        row = coverage.grounded.make_row(raw, linked_roles=coverage.LINKS)
        swap, = [f for f in row["frames"] if f["kind"] == "misbound_slot"]
        self.assertEqual(swap["frame"]["slots"], [["artist_name", "firework"], ["song_name", "katy perry"]])
        self.assertEqual([a["quote"] for a in swap["proof"]["anchors"]], ["firework", "by", "katy perry"])
        raw["native"]["tokens"][2] = "and"
        self.assertFalse(any(f["kind"] == "misbound_slot" for f in
                             coverage.grounded.make_row(raw, linked_roles=coverage.LINKS)["frames"]))

    def test_auditable_wrong_intent_and_distinct_slot_counts(self):
        raw = example("alarm/query", "do i have any alarms set for tomorrow", [("date", [7])])
        row = coverage.grounded.make_row(raw, cues=coverage.CUES)
        self.assertEqual(coverage.panel_for(raw), "train-semantic")
        wrong, = [f for f in row["frames"] if f["kind"] == "intent"]
        self.assertEqual(wrong["frame"]["intent"], "alarm/set")
        self.assertIn("alarms set", wrong["proof"]["anchors"][0]["quote"])
        counts = coverage.coverage([row])
        self.assertEqual(counts["intent_wrong_candidate"], {"alarm/set": 1})
        self.assertEqual(counts["slot_wrong_candidate"], {})
        self.assertEqual(counts["slot_omission"], {"date": 1})

    def test_training_draws_balance_both_axes(self):
        a = coverage.grounded.make_row(example("iot/coffee", "make coffee", []))
        b = coverage.grounded.make_row(example("play/music", "play x by y", [("song_name", [1]), ("artist_name", [3])]))
        c = coverage.grounded.make_row(example("play/music", "play z", [("song_name", [1])]))
        weights = [x["probability"] for x in coverage.sampling_weights([a, b, c])]
        self.assertEqual(weights, [0.25, 0.5, 0.25])
        self.assertEqual(sum(weights), 1)
        self.assertEqual(list(coverage.sampling_weights([a]))[0]["probability"], 1)
        with self.assertRaises(ValueError):
            list(coverage.sampling_weights([dict(a, split="test")]))
