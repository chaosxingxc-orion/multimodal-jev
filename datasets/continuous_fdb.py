"""Read the reviewed conditional-action cohort from Full-Duplex-Bench v3."""

from pathlib import Path

from resources import ROOT, load


def test_rows(cache: Path):
    """Yield one original human recording per locked scenario for ZIP materialization."""
    lock = load(ROOT / "locks/continuous-fdb-v3.json")
    source = lock["source"]
    for item in lock["items"]:
        scenario = item["scenario"]
        yield dict(
            id=f"test:{source}#{scenario}",
            policy=item["policy"],
            language="en",
            source=source,
            source_id=scenario,
            family=f"{source}#{scenario}",
            speaker=item["speaker"],
            text=item["intent_summary"],
            audio=dict(archive=lock["archive_url"], member=item["audio_member"],
                       sha256=item["audio_sha256"]),
            native=dict(metadata_member=item["metadata_member"],
                        metadata_sha256=item["metadata_sha256"],
                        upstream_calls=item["upstream_calls"], branches=item["branches"]),
            split="official-evaluation",
        )
