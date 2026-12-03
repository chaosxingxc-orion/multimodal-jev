"""Install a verified evaluation archive on local storage; never rewrite a frozen cache."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory

from multimodal_jev.local_checkpoint import commit_json, sync_directory
from multimodal_jev.local_runtime_storage import check_paths


def publish(root, digest, stream):
    import re
    if not re.fullmatch('[0-9a-f]{64}', digest) or not root.is_absolute():
        raise ValueError('absolute local root and SHA-256 required')
    check_paths({'evaluation replica': root})
    root.mkdir(parents=True, exist_ok=True)
    final = root/digest
    receipt = dict(schema='jev-readable-eval-archive-v1', archive_sha256=digest)
    if final.exists():
        if final.is_symlink() or json.loads((final/'PUBLICATION.json').read_bytes()) != receipt:
            raise ValueError('existing replica differs')
        return final
    with TemporaryDirectory(dir=root) as work:
        archive = Path(work)/'archive'
        with archive.open('wb') as out:
            shutil.copyfileobj(stream, out)
        with archive.open('rb') as source:
            import hashlib
            if hashlib.file_digest(source, 'sha256').hexdigest() != digest:
                raise ValueError('incomplete evaluation archive')
        dest = Path(work)/'data'
        dest.mkdir()
        with tarfile.open(archive) as bundle:
            for member in bundle:
                rel = Path(member.name)
                if rel.is_absolute() or '..' in rel.parts or not (member.isdir() or member.isfile()):
                    raise ValueError('expected only relative directories and regular files')
                target = dest/rel
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.extractfile(member) as src, target.open('xb') as out:
                        shutil.copyfileobj(src, out)
                        out.flush()
                        os.fchmod(out.fileno(), 0o644)
                        os.fsync(out.fileno())
        for folder, _, _ in os.walk(dest, topdown=False):
            os.chmod(folder, 0o755)
            sync_directory(folder)
        commit_json(dest/'PUBLICATION.json', receipt)
        dest.rename(final)
        sync_directory(root)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('sha256')
    args = parser.parse_args()
    print(publish(args.root, args.sha256, sys.stdin.buffer))
