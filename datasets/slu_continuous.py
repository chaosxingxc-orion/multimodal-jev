"""Single-utterance projections of native SLURP, STOP, CATSLU and VoiceAgentBench labels."""
import json
import re
import tarfile

from resources import ROOT, acquire, digest, load, records
from vab_graph import extract


# Each identifier below was reviewed against a source test request, before TRAIN selection.
SLURP = {
    "power_on": [286,3522,322,389,4620,426,4618],
    "power_off": [2578,2711,3785,2441,5156,5396,3775,4992,3326],
    "cancel_event": [8562,7891,6761,8771,8055,6713,8182,8410,9030,8409,7294,10772,9009,7953,8001],
    "meal_order": [89,3835,2414,5488,1831,668,1516,5840],
    "cab_book": [12159,12377,12329,12844,12244,12558,12745,12212],
}
STOP = {
    "timer_pause":[284,419,775,829,1067,1171,1845,2872,3102,3235],
    "timer_resume":[1857,6113,6182,6341,6655,7366,7547,7741,7890,8746],
    "route":[25781,26785,27345,39124],
    "media.catalog_playback":[93,156,190,747,866,1159,2510,3303,6108,6799],
}
VAB = {"cab_check":[0,7,14], "cab_book":[10,20,30], "cab_fare_supply":[15],
       "basket_add":[1,8,18,21,25,31]}


def mapping(groups):
    return {n: g for g, values in groups.items() for n in values}


def official(cache, name):
    spec = load(ROOT / "locks/sources.json")[name]
    return acquire(spec["url"], cache / name, spec["sha256"])


def slurp_rows(data, cache, split):
    source = f"SLURP/{split}.jsonl"
    original = {r["slurp_id"]: r for r in records(official(cache, source))}
    for row in records(data / (split + ".jsonl.gz")):
        if row["source"] != source:
            continue
        raw = original[row["source_key"]]
        file = row["audio"]["member"].split("/")[-1]
        if not any(x["file"] == file and x.get("status") == "correct" and x.get("wer") == 0
                   for x in raw["recordings"]):
            continue
        yield dict(id=row["id"], source="SLURP", source_id=raw["slurp_id"], split=split, language="en",
                   family=row["family"], speaker=row["speaker"], audio=dict(row["audio"],archive_bytes=3918185662), text=raw["sentence"],
                   native=dict(intent=raw["intent"], scenario=raw["scenario"], action=raw["action"],
                               sentence_annotation=raw["sentence_annotation"]))


def stop_rows(data, cache, split):
    stem = "low_resource_splits/held_in_" + split
    with tarfile.open(official(cache, "stop")) as t:
        texts = t.extractfile(stem + ".ltr").read().decode().splitlines()
    for row in records(data / (split + ".jsonl.gz")):
        if row["task"] != "stop" or row["source_key"][0] != stem:
            continue
        index = row["source_key"][1]
        yield dict(id=row["id"], source="STOP", source_id=f"{stem}#{index}", split=split, language="en",
                   family=row["family"], speaker=row["speaker"], audio=dict(row["audio"],archive_bytes=51032752216),
                   text=texts[index].replace(" ", "").replace("|", " ").strip(), native=row["native_label"])


def cats_rows(cache, split):
    if split == "test":
        lock = load(ROOT / "locks/cats-test-v3.json")
        for doc in lock["documents"]:
            file = cache / doc["cache"]
            if not file.exists() or digest(file) != doc["sha256"]:
                path = acquire(lock["url"], cache / "cats-test-v3")
                with tarfile.open(path) as archive:
                    file.write_bytes(archive.extractfile(doc["member"]).read())
            if digest(file) != doc["sha256"]:
                raise ValueError("Unexpected official CATSLU test metadata")
            for dialog in load(file):
                u = dialog["utterances"][0]
                k = u["wav_id"]
                if k in doc["items"]:
                    item = doc["items"][k]
                    yield dict(id=f"CATSLU:test:{k}", source="CATSLU", source_id=k, split="test",
                               language="zh", speaker=None, family=dialog["dlg_id"],
                               audio=dict(archive=lock["url"], member=item["member"], sha256=item["sha256"]),
                               text=u["manual_transcript"], native=u["semantic"], policy=item["policy"])
        return
    spec = load(ROOT / "locks/cats-test-v3.json") if split == "test" else load(ROOT / "locks/sources.json")["cats"]
    path = acquire(spec["url"], cache / ("cats-test-v3" if split == "test" else "cats"), spec["sha256"])
    with tarfile.open(path, "r|*") as archive:
        for entry in archive:
            if not entry.name.endswith(f"/{split}.json"):
                continue
            folder = entry.name.removeprefix("./").rsplit("/", 1)[0]
            domain = folder.split("/")[-1]
            if domain not in {"map", "music"}:
                continue
            for dialog in json.load(archive.extractfile(entry)):
                u = dialog["utterances"][0]
                facts = {tuple(x) for x in u["semantic"]}
                text = u["manual_transcript"].strip()
                if (domain == "map" and ("inform","操作","导航") in facts
                        and any(x[:2] == ("inform","终点名称") for x in facts)
                        and re.search("导航",text)):
                    policy = "route"
                elif (domain == "music" and any(len(x) == 3 and x[1] in {"歌曲名","歌名"} for x in facts)
                      and re.search("播放|放一首|我想听|我要听",text)):
                    policy = "media.catalog_playback"
                else:
                    continue
                audio_id = u["wav_id"]
                yield dict(id=f"CATSLU:{split}:{audio_id}", source="CATSLU", source_id=audio_id,
                           split=split, language="zh", speaker=None, family=dialog["dlg_id"],
                           audio=dict(archive=spec["url"], member=folder+"/audios/"+audio_id+".wav",
                                      archive_sha256=spec["sha256"]),
                           text=text, native=u["semantic"], policy=policy)


def test_rows(data, cache):
    picks = mapping(SLURP)
    for r in slurp_rows(data, cache, "test"):
        policy = picks.pop(r["source_id"], None)
        if policy:
            yield dict(r, policy=policy)
    if picks:
        raise ValueError(f"Missing reviewed SLURP IDs {picks}")
    picks = mapping(STOP)
    for r in stop_rows(data, cache, "test"):
        policy = picks.pop(int(r["source_id"].split("#")[-1]), None)
        if policy:
            yield dict(r, policy=policy)
    if picks:
        raise ValueError("Missing reviewed STOP IDs")
    picks = mapping(VAB)
    for r in extract(cache):
        n = int(r["id"].split("_")[-1])
        if n in picks:
            raw = load(cache / "vab-seqdep-en.json")[r["source_row"]]
            yield dict(id="VAB:"+r["id"], source="VoiceAgentBench", source_id=r["id"], family=r["id"],
                       split="official-evaluation", language="en", speaker=None, text=raw["query"],
                       audio=r["audio"], native=r["native_label"], policy=picks[n])
    yield from cats_rows(cache, "test")
