"""Count potential reciprocal negative partners in a frozen, single-label TRAIN view."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
from pathlib import Path

import torch

from tools.reports.score_equal_coverage import pinned


def measure(root, digest):
    m = pinned(root/'MANIFEST.json', digest)
    rows = pinned(root/'rows.json', m['files']['rows.json'])
    pairs = pinned(root/'select-pairs.json', m['files']['select-pairs.json'])
    raw = (root/'reference.pt').read_bytes()
    if sha256(raw).hexdigest() != m['files']['reference.pt']:
        raise ValueError('different reference')
    p = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    ordered = sorted(rows.values(), key=lambda x:x['index'])
    n, k = p.shape
    if ([t['index'] for t in ordered] != list(range(n)) or not torch.isfinite(p).all()
            or not ((0 <= p) & (p <= 1)).all() or not pairs['anchors'].keys() <= rows.keys()):
        raise ValueError('invalid reference or pair population')
    y = torch.tensor([t['gold'] for t in ordered])
    wrong = p.masked_fill(torch.nn.functional.one_hot(y,k).bool(), -1).argmax(1).tolist()
    miss = (p.argmax(1) != y).tolist()
    by_gold, by_pair = defaultdict(list), defaultdict(list)
    for t,c in zip(ordered, wrong, strict=True):
        by_gold[t['gold']].append(t)
        by_pair[t['gold'],c].append(t)
    counts = Counter()
    for t,c in zip(ordered,wrong,strict=True):
        def eligible(b):
            return b['group'] != t['group'] and b['audio_sha256'] != t['audio_sha256']
        counts['other_audio_of_rival_class'] += any(eligible(v) for v in by_gold[c])
        rev = [v for v in by_pair[c,t['gold']] if eligible(v)]
        counts['reciprocal_first_rival'] += bool(rev)
        counts['reciprocal_both_wrong'] += miss[t['index']] and any(miss[v['index']] for v in rev)
    existing = [sum(any(s['relation']=='boundary' and (s['member'],s['partner_member'])==(1,0)
                        for s in link['supervision']) for link in links) for links in pairs['anchors'].values()]
    return dict(manifest_sha256=digest,anchors=n,classes=k,original_explicit_boundary_anchors=sum(x>0 for x in existing),
                original_explicit_boundary_links=sum(existing),eligible_anchor_counts=dict(counts))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('manifest_sha')
    ap.add_argument('output',type=Path)
    a=ap.parse_args()
    a.output.write_text(json.dumps(measure(a.root,a.manifest_sha),indent=2)+'\n')
