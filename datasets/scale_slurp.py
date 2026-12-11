"""Review-selected SLURP sentences with every eligible official TEST rendering."""

from slu_continuous import slurp_rows


# These are publisher sentence IDs, not positions in the rendered test manifest.
# The review required an explicit action and a referent the harness can bind.
REVIEWED = {
    "power_on": (286, 322, 389, 426, 3522, 4620, 4618),
    "power_off": (
        427, 428, 997, 1377, 1554, 1784, 2230, 2441, 2578, 2690, 2965, 3077,
        3167, 3326, 3570, 3774, 3775, 3785, 4077, 4088, 4171, 5156, 5396, 5856, 6073,
    ),
    "cab_book": (12121, 12844),
    "meal_order": (1516,),
    "cancel_event": (
        6713, 6761, 7087, 7294, 7890, 7953, 8001, 8055, 8182, 8302, 8409, 8410,
        8562, 8771, 9009, 9030, 10772,
    ),
    "create_reminder": (
        6856, 6897, 6901, 6936, 6937, 7044, 7257, 7258, 7559, 7863, 8079, 8387,
        8388, 8414, 8598, 8642, 8880,
    ),
    "media.catalog_playback": (
        779, 1121, 2007, 2717, 3205, 3980, 4152, 4205, 4273, 4305, 5970, 9457, 9706,
    ),
    "scale_create_alarm": (
        174, 533, 884, 1913, 1982, 2166, 2167, 2334, 3761, 3986, 4654, 4848,
        5082, 5365, 5475, 5568, 6083,
    ),
    "scale_delete_alarm": (59, 1675),
}

NATIVE_GOALS = {
    "power_on": ("iot", {"hue_lighton", "wemo_on"}),
    "power_off": ("iot", {"hue_lightoff", "wemo_off"}),
    "cab_book": ("transport", {"taxi"}),
    "meal_order": ("takeaway", {"order"}),
    "cancel_event": ("calendar", {"remove"}),
    "create_reminder": ("calendar", {"set"}),
    "media.catalog_playback": ("play", {"music"}),
    "scale_create_alarm": ("alarm", {"set"}),
    "scale_delete_alarm": ("alarm", {"remove"}),
}


def test_rows(data, cache):
    """Preserve all verified renderings of each reviewed publisher test sentence."""
    policies = {sentence_id: policy for policy, selected in REVIEWED.items() for sentence_id in selected}
    if len(policies) != sum(map(len, REVIEWED.values())):
        raise ValueError("SLURP review assigns a publisher sentence to more than one policy")
    seen_sentences, seen_recordings = set(), set()
    for row in slurp_rows(data, cache, "test"):
        sentence_id = row["source_id"]
        policy = policies.get(sentence_id)
        if policy is None:
            continue
        scenario, actions = NATIVE_GOALS[policy]
        native = row["native"]
        if native["scenario"] != scenario or native["action"] not in actions:
            raise ValueError(f"Publisher label changed for SLURP sentence {sentence_id}")
        sound = row["audio"]["member"]
        if sound in seen_recordings:
            raise ValueError(f"Duplicate SLURP recording {sound}")
        seen_sentences.add(sentence_id)
        seen_recordings.add(sound)
        yield dict(row, policy=policy)
    if missing := policies.keys() - seen_sentences:
        raise ValueError(f"No verified test recording for SLURP sentence IDs {sorted(missing)}")
