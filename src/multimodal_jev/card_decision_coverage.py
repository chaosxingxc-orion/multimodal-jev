"""Replace redundant boundary recordings with missing, audited decision-risk recordings."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from multimodal_jev.baseline import file_hash


def covering_indices(ordered, previous_indices, coverage):
    path = Path(coverage['mined_manifest'])
    if file_hash(path) != coverage['mined_sha256']:
        raise ValueError('mining source differs')
    manifest = json.loads(path.read_bytes())
    data = path.with_name('mining.jsonl')
    if file_hash(data) != manifest['report']['files'][data.name]:
        raise ValueError('mined rows differ')
    index = {r['id']: i for i,r in enumerate(ordered)}
    required = set()
    reasons = Counter()
    seen = set()
    for line in data.open():
        row = json.loads(line)
        uid = row['id']
        if uid in seen or uid not in index:
            raise ValueError('inconsistent mining population')
        seen.add(uid)
        orig = ordered[index[uid]]
        if (row['gold'],row['audio_sha256'],row['group']) != (orig['intent'],orig['audio_sha256'],orig['group']):
            raise ValueError('mining label or source identity changed')
        hits = set(coverage['include_reasons']).intersection(row['reasons'])
        if hits:
            required.add(index[uid])
            reasons.update(hits)
    if seen != set(index):
        raise ValueError('mining population incomplete')
    before=set(previous_indices)
    missing=required-before
    # Prefer displacing a recording with a same-class, rival and source-type replacement.
    # A group may lose a replicate, but never its last recording.
    def stratum(i):
        r=ordered[i]
        return r['gold'], r['competitor'], r['synthetic']
    def key(i):
        return hashlib.sha256(f"{coverage['seed']}:{ordered[i]['id']}".encode()).digest()
    groups=Counter(ordered[i]['group'] for i in before|missing)
    pools=defaultdict(list)
    for i in sorted(before-required,key=key):
        if ordered[i]['stratum']=='boundary':
            pools[stratum(i)].append(i)
    removed=set()
    for i in sorted(missing,key=key):
        g,c,s=stratum(i)
        for bucket in sorted(pools,key=lambda b:(b!=(g,c,s),b[0]!=g,b[2]!=s,b[1]!=c,b)):
            while pools[bucket]:
                candidate=pools[bucket].pop()
                group=ordered[candidate]['group']
                if groups[group]>1:
                    groups[group]-=1
                    removed.add(candidate)
                    break
            else:
                continue
            break
        else:
            raise ValueError('insufficient replaceable boundary rows')
    selected=(before-removed)|missing
    if not required<=selected or len(selected)!=len(before):
        raise ValueError('failed exact risk coverage')
    return sorted(selected),dict(added=len(missing),removed=len(removed),all_risk_rows=len(required),
        reasons=dict(reasons),retained=len(before)-len(removed),previous_groups_lost=0)
