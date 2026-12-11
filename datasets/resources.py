"""Pinned source acquisition and audio materialization. Paths are caller-owned."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(Path(path).read_bytes())


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@contextmanager
def writer(path):
    with path.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as out:
        yield lambda row: out.write(compact(row).encode("utf8") + b"\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def records(path):
    opener = gzip.open if path.suffix==".gz" else open
    with opener(path, "rt", encoding="utf8") as f:
        yield from map(json.loads, f)


def acquire(url, dest, expected=None, expected_bytes=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (dest.is_file() and (expected_bytes is None or dest.stat().st_size == expected_bytes)
            and (digest(dest) == expected if expected else dest.stat().st_size > 0)):
        return dest
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            if "drive.google.com/file/d/" in url:
                import gdown
                if not gdown.download(id=url.split("/d/")[1].split("/")[0], output=str(temp), quiet=True):
                    raise OSError("Drive download failed. Put the publisher archive at " + str(dest))
            else:
                with urllib.request.urlopen(url, timeout=90) as src, temp.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
                    length = src.headers.get("Content-Length")
                    if length is not None and out.tell() != int(length):
                        raise OSError("Incomplete HTTP response: " + url)
            if expected_bytes is not None and temp.stat().st_size != expected_bytes:
                raise OSError("Incomplete source archive: " + url)
            if not temp.stat().st_size or (expected and digest(temp) != expected):
                raise ValueError(f"Source hash or size mismatch for {url}")
            os.replace(temp, dest)
            return dest
        except OSError:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
        finally:
            temp.unlink(missing_ok=True)


def metadata(cache):
    for key, spec in load(ROOT / "locks/sources.json").items():
        acquire(spec["url"], cache / key, spec["sha256"])


def locator(audio):
    return audio.get("url") or (audio.get("shard", "") + "#" + str(audio["row"]) if "shard" in audio
                               else audio["archive"] + "#" + (audio.get("member") or audio["relative_path"]))


def materialize(manifest, cache, output):
    """Read each archive/shard once; write only the audio members actually requested."""
    groups = defaultdict(dict)
    for r in records(manifest):
        a = r["audio"]
        groups[a.get("url") or a.get("shard") or a["archive"]][locator(a)] = a
    output.mkdir(parents=True, exist_ok=True)
    sources = {v["url"]: (cache / k, v["sha256"]) for k, v in load(ROOT / "locks/sources.json").items()}
    with tempfile.NamedTemporaryFile(dir=output, delete=False, mode="w", encoding="utf8") as idx:
        index_path = Path(idx.name)
        try:
            for url, refs in groups.items():
                first = next(iter(refs.values()))
                blob, expected = sources.get(url, (cache / "media" / hashlib.sha256(url.encode()).hexdigest(), None))
                def publish(a, stream):
                    ident = locator(a)
                    extension = Path(a.get("member") or a.get("relative_path") or a.get("path") or url).suffix
                    if extension not in {".wav", ".flac", ".mp3", ".ogg"}:
                        extension = ".wav"
                    name = hashlib.sha256(ident.encode()).hexdigest() + extension
                    path = output / name
                    with tempfile.NamedTemporaryFile(dir=output, delete=False) as out:
                        tmp = Path(out.name)
                    try:
                        with tmp.open("wb") as out:
                            shutil.copyfileobj(stream, out)
                        sha = digest(tmp)
                        if not tmp.stat().st_size or a.get("sha256", sha) != sha:
                            raise ValueError("Audio integrity failure: " + ident)
                        os.replace(tmp, path)
                        idx.write(compact({"locator": ident, "path": name, "sha256": sha}) + "\n")
                    finally:
                        tmp.unlink(missing_ok=True)
                if "zip_range" in first:
                    from scale_timers_train import open_member
                    for a in refs.values():
                        with open_member(a) as stream:
                            publish(a, stream)
                    continue
                blob = acquire(url, blob, first.get("sha256") if "url" in first else first.get("archive_sha256", expected),
                               first.get("archive_bytes"))
                if "url" in first:
                    with blob.open("rb") as src:
                        publish(first, src)
                elif "shard" in first:
                    import io
                    import pyarrow.parquet as pq
                    needed = {a["row"]: a for a in refs.values()}
                    offset = 0
                    for batch in pq.ParquetFile(blob).iter_batches(columns=["audio"], batch_size=32):
                        for i in range(batch.num_rows):
                            a = needed.pop(offset + i, None)
                            if a is not None:
                                publish(a, io.BytesIO(batch.column(0)[i].as_py()["bytes"]))
                        offset += batch.num_rows
                    if needed:
                        raise ValueError("Parquet audio row missing")
                elif zipfile.is_zipfile(blob):
                    with zipfile.ZipFile(blob) as archive:
                        for a in refs.values():
                            with archive.open(a["member"]) as stream:
                                publish(a, stream)
                else:
                    needed = {(a.get("member") or (a["root"] + "/" + a["relative_path"])): a for a in refs.values()}
                    with tarfile.open(blob, "r|*") as archive:
                        for entry in archive:
                            name = entry.name.removeprefix("./")
                            if entry.isfile() and name in needed:
                                publish(needed.pop(name), archive.extractfile(entry))
                    if needed:
                        raise ValueError("Missing archive member: " + next(iter(needed)))
            idx.close()
            os.replace(index_path, output / "audio-index.jsonl")
        finally:
            idx.close()
            index_path.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["metadata", "audio"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.action == "metadata":
        metadata(a.cache)
    elif a.manifest and a.out:
        materialize(a.manifest, a.cache, a.out)
    else:
        p.error("audio requires --manifest and --out")
