"""Review-selected single-action Audio2Tool TEST requests and their published TTS renderings."""

from resources import load, records
from slu_continuous import official


# Publisher query_idx values are scoped by tier; they do not identify a rendering.
# A zone list is one cleaning request. The state harness binds the published target.
REVIEWED = {
    "tier1_direct": {
        "scale_start_cleaning": (2731, 2734, 2735, 2736, 2737, 2742, 2744, 2746,
                                 2747, 2748, 2749, 2752, 2753, 2754, 2755, 2757),
        "power_off": (2851, 2853, 2857, 2858, 2859, 2861, 2862, 2863, 2865, 2866,
                      2872, 2873, 2874, 2879),
        "scale_reboot_device": (3000, 3005, 3008, 3011, 3014, 3018, 3021, 3022, 3026, 3028),
        "scale_network_speed_test": (3420, 3422, 3424, 3429, 3432, 3433, 3434, 3438,
                                     3440, 3443, 3444, 3445, 3446, 3449),
    },
    "tier2_parametric": {
        "scale_start_cleaning": tuple(i for i in range(3550, 3600) if i != 3567),
        "power_on": tuple(range(3700, 3750, 2)),
        "power_off": tuple(range(3701, 3750, 2)),
        "scale_reboot_device": (*range(4050, 4100), *(i for i in range(4400, 4450)
                                if i not in {4400, 4410, 4420, 4427, 4433, 4442, 4445})),
        "scale_install_app": tuple(i for i in range(4450, 4500) if i not in {4452, 4496, 4497, 4498}),
        "scale_create_alarm": (5300, 5302, 5305, 5306, 5308, 5310, 5312, 5314, 5315, 5317, 5319,
                               5321, 5323, 5325, 5326, 5328, 5331, 5332, 5334, 5336, 5338, 5340,
                               5342, 5344, 5347, 5349),
    },
    "tier5_needle": {
        "scale_start_cleaning": (2732, 2733, 2734),
        "power_on": (2853, 2854),
        "scale_reboot_device": (3008, 3021, 3022, 3028, 3300, 3304),
        "scale_network_speed_test": (3420, 3421, 3422, 3424, 3430, 3435, 3443, 3448),
        "scale_create_alarm": (4500, 4503, 4504, 4506),
    },
    "tier6_correction": {
        "scale_start_cleaning": (2734,),
        "power_on": (2853, 2859),
        "power_off": (2854, 2855),
        "scale_reboot_device": (3008, 3011, 3022, 3028, 3300, 3304),
        "scale_network_speed_test": (3420, 3427, 3435, 3448),
        "scale_install_app": (3720, 3721, 3722, 3723, 3724, 3725),
    },
}

TOOLS = {
    "power_on": {"setPowerState"},
    "power_off": {"setPowerState"},
    "scale_install_app": {"installApp"},
    "scale_reboot_device": {"rebootDevice", "restartDevice"},
    "scale_start_cleaning": {"startCleaning"},
    "scale_network_speed_test": {"runNetworkSpeedTest"},
    "scale_create_alarm": {"setAlarm"},
}

POWER_STATES = {"power_on": "On", "power_off": "Off"}


def test_rows(data, cache):
    """Join only the frozen base TEST rows to their corresponding publisher recordings."""
    selected = {(tier, idx): policy for tier, groups in REVIEWED.items()
                for policy, ids in groups.items() for idx in ids}
    if len(selected) != sum(len(ids) for groups in REVIEWED.values() for ids in groups.values()):
        raise ValueError("Audio2Tool review assigns a query to more than one policy")

    official_sources = {}
    seen_queries, seen_audio = set(), set()
    for row in records(data / "test.jsonl.gz"):
        if row["task"] != "a2t":
            continue
        source = row["source"]
        tier = source.rsplit("/", 1)[-1].removesuffix(".json")
        if tier not in REVIEWED:
            continue
        if source not in official_sources:
            official_sources[source] = load(official(cache, source))
        original = official_sources[source][row["source_key"]]
        query = (original["tier"], original["query_idx"])
        policy = selected.get(query)
        if policy is None:
            continue

        label = row["native_label"]
        tool = original["expected_tool_call"].partition("(")[0].strip()
        if (original["tier"] != tier or tool not in TOOLS[policy] or row["positive"] != [tool]
                or original.get("additional_tool_calls") or label.get("additional_tool_calls")
                or original["expected_tool_call"] != label["expected_tool_call"]
                or original["extracted_params"] != label["extracted_params"]):
            raise ValueError(f"Audio2Tool annotations changed for reviewed query {query}")
        if policy in POWER_STATES and tier != "tier1_direct":
            if original["extracted_params"].get("state") != POWER_STATES[policy]:
                raise ValueError(f"Audio2Tool power direction disagrees with reviewed query {query}")
        speaker_rendering = row["audio"]["path"]
        if not original["path"].endswith(speaker_rendering) or speaker_rendering in seen_audio:
            raise ValueError(f"Audio2Tool audio mismatch for {query}: {speaker_rendering}")
        seen_queries.add(query)
        seen_audio.add(speaker_rendering)
        yield dict(id=row["id"], source="Audio2Tool", source_id=f"{tier}#{query[1]}", split="test",
                   language=row["language"], family=row["family"], speaker=row["speaker"],
                   text=original["query"], native=label, audio=row["audio"], policy=policy)
    if missing := selected.keys() - seen_queries:
        raise ValueError(f"No published TEST audio for reviewed Audio2Tool queries: {sorted(missing)}")
