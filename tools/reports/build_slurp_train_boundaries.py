"""Build a 68-card bank from admitted real and synthetic TRAIN annotations; no evaluation rows."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

from multimodal_jev.baseline import file_hash
from tools.reports.build_transfer_holdouts import norm, write


def checked(path, sha):
    if file_hash(path) != sha:
        raise ValueError('input identity changed: '+str(path))
    return Path(path).read_bytes()


def build(c, release, metadata, synthetic, pool):
    manifest = json.loads(checked(release/'MANIFEST.json',c['release']))
    members = {}
    def admit(r):
        if (r['official_split'] != 'train' or r['role'] != 'learning' or r['known_pending_source'] is not False
                or r['id'] in members):
            raise ValueError('duplicate or unapproved TRAIN recording')
        members[r['id']] = r['intent']
    for line in checked(release/'learning.jsonl',manifest['files']['learning.jsonl']).splitlines():
        admit(json.loads(line))
    synthetic_members = json.loads(checked(synthetic,c['synthetic_members']))
    for r in synthetic_members:
        admit(r)
    data = json.loads(checked(pool,c['pool']))
    labels = data['labels']
    if set(data['rows']) != set(members) or set(members.values()) != set(labels):
        raise ValueError('TRAIN population or label set changed')
    specs = json.loads(Path(c['criteria']).read_bytes())
    if set(specs)!=set(labels):
        raise ValueError('criteria must cover the training ontology')
    samples = defaultdict(set)
    seen = set()
    counts = defaultdict(Counter)
    for part,file,pin in [('real','train.jsonl','real_metadata'),('synthetic','train_synthetic.jsonl','synthetic_metadata')]:
        for line in checked(metadata/file,c[pin]).splitlines():
            r = json.loads(line)
            label = r['scenario']+'_'+r['action']
            for rec in r['recordings']:
                uid = 'slurp:'+rec['file']
                if uid not in members:
                    continue
                if uid in seen or members[uid] != label:
                    raise ValueError('duplicate or mismatched native annotation')
                seen.add(uid)
                counts[label][part]+=1
                samples[label].add(norm(r['sentence']))
    if seen != members.keys():
        raise ValueError('missing TRAIN annotation')
    output, hit_counts = {}, {}
    for label in labels:
        row=specs[label]
        hits=Counter()
        for k,texts in samples.items():
            hits[k]=sum(all(any(' '+phrase+' ' in ' '+t+' ' for phrase in group)
                            for group in row['evidence']) and (not row.get('exact_short') or len(t.split()) <= c['short_greeting_word_limit']) for t in texts)
        hit_counts[label] = hits
        n=hits[label]
        total=sum(hits.values())
        output[label]=dict(membership=row['meaning'],recordings=dict(counts[label]),distinct_texts=len(samples[label]),
                           matching_texts=n,matching_other_label_texts=total-n,
                           supported=n>=c['min_distinct_texts_for_direction'] and n/max(1,total)>=c['min_precision_for_direction'])
    for k,row in output.items():
        peers=specs[k]['peers']
        if not peers or len(set(peers))!=len(peers) or set(peers)-(set(labels)-{k}):
            raise ValueError('invalid peer')
        text='Membership: '+row['membership']
        active = []
        contrasts = {}
        for p in peers:
            a,b=hit_counts[k][k],hit_counts[k][p]
            x,y=hit_counts[p][p],hit_counts[p][k]
            # Equal class priors: compare hit rates, not raw counts from unequal labels.
            def specificity(n,m,own,other):
                t=n/len(samples[own])
                f=m/len(samples[other])
                return t/(t+f) if t+f else 0
            valid=(p not in specs[k].get('unresolved_peers',[]) and
                   min(a,x)>=c['min_distinct_texts_for_direction'] and
                   min(specificity(a,b,k,p),specificity(x,y,p,k))>=c['min_pair_specificity'])
            contrasts[p]=dict(own_hits=a,own_cues_on_peer=b,peer_hits=x,peer_cues_on_own=y,admitted=valid)
            if valid:
                active.append(p)
                text+=' Distinguish from '+p.replace('_',' ')+': '+output[p]['membership']
        if 'limit' in specs[k]:
            text+=' '+specs[k]['limit']
        row.update(peers=peers,text=text,active_peers=active,contrast_support=contrasts)
    return dict(schema='jev-slurp-membership-boundaries-v1',label_order=labels,cards=output,
                recipe=c,criteria_sha256=file_hash(c['criteria']),population=len(members),
                distinct_train_texts=len(set.union(*samples.values())))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('config','release','metadata','synthetic','pool','output'):p.add_argument(k,type=Path)
    a=p.parse_args()
    write(a.output,build(json.loads(a.config.read_bytes()),a.release,a.metadata,a.synthetic,a.pool))
