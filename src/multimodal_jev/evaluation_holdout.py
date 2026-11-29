"""Select a content-pinned TEST roster from a fully validated parent seal."""
from hashlib import sha256
import json
from pathlib import Path


def selected(rows, pin, *, key):
    if not pin:
        return rows
    data = Path(pin['path']).read_bytes()
    if sha256(data).hexdigest() != pin['sha256']:
        raise ValueError('TEST roster digest differs')
    roster = json.loads(data)
    if not isinstance(roster, list) or not roster or sorted(set(roster)) != roster:
        raise ValueError('expected unique sorted TEST ids')
    ids = set(roster)
    subset = [row for row in rows if key(row) in ids]
    if len(subset) != len(ids) or {key(row) for row in subset} != ids:
        raise ValueError('TEST roster outside parent population or duplicates')
    return subset
