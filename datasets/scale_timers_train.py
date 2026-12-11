"""Read a deduplicated sample of the publisher's human-recorded train-real split."""

import ast
import csv
import hashlib
import io
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile
import urllib.request
import zlib

from resources import ROOT, load


LOCAL_HEADER = struct.Struct("<4s5H3I2H")
GOALS = {"SetAlarm": "scale_create_alarm", "SetTimer": "scale_create_timer"}


def open_member(ref):
    """Read and verify one deflated member using its locked offset in the Zenodo ZIP."""
    offset, compressed_size = ref["zip_range"]
    end = offset + compressed_size + 511
    request = urllib.request.Request(ref["archive"], headers={"Range": f"bytes={offset}-{end}"})
    expected = f"bytes {offset}-{end}/{ref['zip_total_bytes']}"
    with urllib.request.urlopen(request, timeout=45) as response:
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise OSError(f"Unexpected archive range response for {ref['member']}")
        local = response.read(end - offset + 1)
    header = LOCAL_HEADER.unpack_from(local)
    name_end = LOCAL_HEADER.size + header[-2]
    data_start = name_end + header[-1]
    if (header[0] != b"PK\x03\x04" or header[3] != 8
            or local[LOCAL_HEADER.size:name_end].decode("utf-8") != ref["member"]
            or len(local) < data_start + compressed_size):
        raise ValueError(f"ZIP member no longer matches the lock: {ref['member']}")
    raw = zlib.decompress(local[data_start:data_start + compressed_size], -zlib.MAX_WBITS)
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError(f"ZIP member hash mismatch: {ref['member']}")
    return io.BytesIO(raw)


def reference(lock, item):
    return dict(archive=lock["archive"], member=item["member"], sha256=item["sha256"],
                zip_range=[item["offset"], item["compressed_bytes"]], zip_total_bytes=lock["archive_bytes"])


def train_rows(data, cache):
    """Join the hash-locked audio members to the original train-real CSV."""
    lock = load(ROOT / "locks/scale-timers-source.json")
    annotation = lock["annotation"]
    cache_file = cache / "timers-and-such" / annotation["member"]
    if cache_file.is_file():
        csv_bytes = cache_file.read_bytes()
        if hashlib.sha256(csv_bytes).hexdigest() != annotation["sha256"]:
            raise ValueError("Cached Timers and Such training CSV hash mismatch")
    else:
        with open_member(reference(lock, annotation)) as official:
            csv_bytes = official.read()
        cache_file.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=cache_file.parent,delete=False) as pending:
            pending.write(csv_bytes)
        temp=Path(pending.name)
        try:
            temp.replace(cache_file)
        finally:
            temp.unlink(missing_ok=True)
    original = {row["path"]: row for row in csv.DictReader(io.StringIO(csv_bytes.decode("utf-8")))}
    for item in lock["items"]:
        member = item["member"]
        if not member.startswith("train-real/") or not member.endswith(".wav"):
            raise ValueError(f"Timers and Such member outside train-real: {member}")
        row = original[member]
        label = ast.literal_eval(row["semantics"])
        text = row["transcription"]
        if not text.casefold().startswith(item["family"] + " for ") or float(row["WER"]) != 0:
            raise ValueError(f"The locked prompt no longer matches its source: {member}")
        yield dict(id=f"timers-and-such:v1:{member}", policy=GOALS[label["intent"]], language="en",
                   source="Timers and Such", source_id=member, split="train", family=item["family"],
                   speaker=row["speakerId"], text=text, native=label, audio=reference(lock, item))
