"""Load the frozen bilingual directory-transfer cohort from its publisher's test split."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from resources import ROOT, acquire, load, records


POLICY = "contact.directory_transfer"
LOCK = ROOT / "locks/continuous-zh-source-v3.json"


def request_key(audio):
    """Return the publisher's prompt-family key, shared across voices and augmentations."""
    return Path(audio).stem.split("_", 1)[0]


def test_rows(cache: Path):
    lock = load(LOCK)
    source = lock["source"]
    base_url = f"{source['url']}/resolve/{source['revision']}/"

    def source_file(spec):
        return acquire(base_url + spec["path"], cache / source["id"] / spec["path"],
                       spec["sha256"])

    official = list(records(source_file(source["test"])))
    # The original voice split repeats many prompts. Check the entire publisher
    # train metadata, which also covers the repository's smaller Contact train.
    train = source_file(source["train_pointer"])
    train_families = {request_key(row["turns"][0]["audio"]) for row in records(train)}
    with source_file(source["directory"]).open(encoding="utf8", newline="") as f:
        directory = list(csv.DictReader(f))
    if len(official) != lock["official_test_rows"]:
        raise ValueError("Contact-Attendant publisher test row count differs")

    result = []
    for pick in lock["rows"]:
        row = official[pick["row"]]
        path, text = pick["path"], pick["text"]
        family = request_key(path)
        expected_family = "e" + hashlib.md5(text.encode("utf8"), usedforsecurity=False).hexdigest()[:10]
        label = json.loads(row["target_text"])
        if (row["audio"] != path or row["split"] != "test" or row["action"] != "resolve"
                or label != {"action": "resolve", "name": row["name"]} or row["style"] != "request"
                or not path.endswith("_a0.wav") or family != expected_family or family in train_families):
            raise ValueError(f"Invalid Contact-Attendant test source row {pick['row']}")
        language = row["lang"]
        name_field = {"zh": "full_chinese", "en": "display_en"}[language]
        matches = [entry for entry in directory if entry[name_field] in text]
        if len(matches) != 1 or matches[0]["display_en"] != row["name"]:
            raise ValueError(f"Contact-Attendant directory mismatch for {path}")
        match = matches[0]
        result.append(dict(
            id=f"{source['id']}:{family}", policy=POLICY, language=language, source=source["id"],
            source_id=f"{source['test']['path']}#{pick['row']}", family=f"{source['id']}:{family}",
            request_key=family, template=pick["template"], speaker=row["voice"], text=text,
            audio=dict(url=base_url + path, sha256=pick["sha256"]), split=row["split"],
            native=dict(label=label, style=row["style"], language=language,
                        directory_match=dict(name=match[name_field], extension=match["ext"],
                                             department=match["department"]),
                        projected_goal="transfer", speech="synthetic"),
        ))
    for field in ("family", "template"):
        if len({row[field] for row in result}) != len(result):
            raise ValueError(f"Duplicate Contact-Attendant test {field}")
    if len({row["native"]["label"]["name"] for row in result}) != len(result):
        raise ValueError("Duplicate Contact-Attendant test contact")
    if Counter(row["language"] for row in result) != lock["language_counts"]:
        raise ValueError("Contact-Attendant test language counts differ")
    if sorted({row["speaker"] for row in result}) != lock["test_voices"]:
        raise ValueError("Contact-Attendant test voices differ")
    return result
