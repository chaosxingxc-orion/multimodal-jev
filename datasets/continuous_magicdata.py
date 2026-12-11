"""Load reviewed human-recorded playback requests from MAGICDATA's official test split."""

import hashlib
from pathlib import Path

from resources import ROOT, acquire, load


LOCK = ROOT / "locks/continuous-magicdata-v3.json"


def test_rows(cache: Path):
    lock = load(LOCK)
    source = lock["source"]
    index = source["transcript_index"]
    path = acquire(index["url"], cache / source["id"] / "test.text", index["sha256"])
    transcript = dict(line.split(" ", 1) for line in path.read_text("utf8").splitlines())
    if len(transcript) != index["utterances"]:
        raise ValueError("MAGICDATA test transcript index differs")

    rows = []
    seen_titles = set()
    for pick in lock["rows"]:
        member = Path(pick["member"])
        text = transcript[member.stem]
        title = pick["requested_title"]
        speaker = member.parent.name
        if text != pick["text"] or title not in text or title in seen_titles:
            raise ValueError(f"Unverified playback request: {member.stem}")
        seen_titles.add(title)
        title_key = hashlib.sha256(title.encode("utf8")).hexdigest()[:24]
        rows.append(dict(
            id=f"{source['id']}:{member.stem}", policy=lock["policy"], language="zh",
            source=source["id"], source_id=member.stem, family=f"{source['id']}:{title_key}",
            speaker=speaker, text=text,
            audio=dict(archive=source["test_archive"]["url"], member=member.as_posix(),
                       sha256=pick["sha256"]),
            native=dict(transcript=text, projected_goal="play_full_title", requested_title=title,
                        speech="human_read", label_provenance="manual mapping from a test transcript"),
            split="test",
        ))
    if sorted({row["speaker"] for row in rows}) != lock["test_speakers"]:
        raise ValueError("MAGICDATA test speaker roster differs")
    return rows
