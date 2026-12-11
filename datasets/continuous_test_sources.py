"""Read reviewed public audio and intent evidence for the continuous test cohort."""

from pathlib import Path

from resources import ROOT, load, locator


def test_rows(data: Path):
    """Yield the locked publisher excerpts, independent of other local dataset releases."""
    lock = load(ROOT / "locks/continuous-test-selection-v3.json")
    seen_ids, seen_families, seen_audio = set(), set(), set()
    for group in lock["sources"]:
        source = group["source"]
        prefix, _, ref = group["metadata_url"].partition("/resolve/")
        revision = ref.split("/", 1)[0]
        audio_root = f"{prefix}/resolve/{revision}/{group['audio_prefix']}"
        for item in group["items"]:
            ident = f"{source}#{item['official_id']}"
            audio = {"url": audio_root + item["audio_path"], "path": item["audio_path"],
                     "sha256": item["audio_sha256"]}
            family = item["family"]
            if ident in seen_ids or family in seen_families or locator(audio) in seen_audio:
                raise ValueError(f"Duplicate test source, utterance family, or audio: {ident}")
            seen_ids.add(ident)
            seen_families.add(family)
            seen_audio.add(locator(audio))
            yield dict(id=f"test:{ident}", policy=item["policy"], language=group["language"],
                       source=source, source_id=item["official_id"], family=family,
                       speaker=item.get("speaker"), text=item["text"], audio=audio,
                       native=item["native"], split=group["split"])
