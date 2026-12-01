"""Seal a new source-only confirmation roster without consulting any prediction matrix."""
import argparse
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.fixed_card_sampling import norm
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from tools.reports.active_edge_panel import checked
from tools.reports.pilot_stage2_business_rewards import key


def reserve(c):
    load=lambda pin: json.loads(checked(pin).read_bytes())
    manifest=load(c['release'])
    learning=checked(dict(path=Path(c['release']['path']).parent/'learning.jsonl',sha256=manifest['files']['learning.jsonl']))
    def admitted(r):
        return r['role']=='learning' and r['official_split']=='train' and r['known_pending_source'] is False
    real={r['id']:r for line in learning.read_bytes().splitlines() if admitted(r:=json.loads(line))}
    annotation={}; ambiguous=set(); all_annotations=set()
    for line in checked(c['annotation']).read_bytes().splitlines():
        r=json.loads(line)
        for a in r['recordings']:
            uid='slurp:'+a['file']
            ident=norm(r['sentence']),r['slurp_id']
            all_annotations.add(ident)
            if uid in annotation and annotation[uid]!=ident:ambiguous.add(uid)
            annotation[uid]=ident
    synth=load(c['synthetic'])
    with np.load(checked(c['index']),allow_pickle=False) as f:
        ids,g,folds=(f[k] for k in ('ids','groups','folds'))
        edges=[f['pair_exact:different/'+str(k)] for k in (0,1)]
    if len(set(ids))!=len(ids) or not set(ids)<=annotation.keys():raise ValueError('invalid real index')
    used_ids=set(); blocked_groups=set(g[~np.isin(folds,c['training_folds'])]); hashes=set()
    for old in c['excluded_panels']:
        rows=load(old['metadata'])['rows']
        with np.load(checked(old['arrays']),allow_pickle=False) as f:
            if [r['id'] for r in rows]!=list(f['ids']):raise ValueError('exclusion population mismatch')
            blocked_groups.update(f['groups'])
        used_ids.update(r['id'] for r in rows);hashes.update(r['audio_sha256'] for r in rows)
    used_ids.update(i for i,group in zip(ids,g,strict=True) if group in blocked_groups)
    texts={annotation[i][0] for i in used_ids if i in annotation}
    sources={annotation[i][1] for i in used_ids if i in annotation}
    hashes.update(real[i]['audio_sha256'] for i in used_ids if i in real)
    for r in synth:
        if r['id'] in used_ids:
            texts.add(norm(r['annotation_text']));sources.add(r['slurp_id']);hashes.add(r['audio_sha256'])
    # Overlapping filenames cannot identify a single source; exclude every linked wording/source.
    if ambiguous:
        for line in checked(c['annotation']).read_bytes().splitlines():
            r=json.loads(line)
            if any('slurp:'+a['file'] in ambiguous for a in r['recordings']):
                texts.add(norm(r['sentence']));sources.add(r['slurp_id'])
    positions=[i for i,(u,group) in enumerate(zip(ids,g,strict=True)) if group not in blocked_groups
               and u in real and u not in ambiguous and u not in used_ids and annotation[u][0] not in texts and annotation[u][1] not in sources]
    selected=[]; kept_real=[]
    for i in sorted(positions,key=lambda i:(key(c['seed'],'real',str(g[i])),str(ids[i]))):
        r=real[ids[i]]
        if r['audio_sha256'] in hashes:continue
        hashes.add(r['audio_sha256']);kept_real.append(i);selected.append(str(ids[i]))
        if len(kept_real)==c['real']:break
    if len(kept_real)!=c['real']:raise ValueError('too few disjoint real recordings')
    texts.update(a[0] for a in all_annotations);sources.update(a[1] for a in all_annotations)
    hashes.update(r['audio_sha256'] for r in real.values())
    for r in sorted(synth,key=lambda r:key(c['seed'],'synthetic',r['id'])):
        t=norm(r['annotation_text']);s=r['slurp_id'];h=r['audio_sha256']
        if not admitted(r) or r['id'] in used_ids or t in texts or s in sources or h in hashes:continue
        selected.append(r['id']);texts.add(t);sources.add(s);hashes.add(h)
        if len(selected)==c['real']+c['synthetic_count']:break
    if len(set(selected))!=c['real']+c['synthetic_count']:raise ValueError('incomplete or duplicate selection')
    pairs=[int((np.isin(e[:,0],kept_real)&np.isin(e[:,1],kept_real)).sum()) for e in edges]
    if min(pairs)<=0:raise ValueError('missing same-rule pair contrast')
    return dict(ids=selected,ambiguous_filenames_excluded=len(ambiguous),real=len(kept_real),real_groups=len(set(g[kept_real])),synthetic=len(selected)-len(kept_real),
                equivalent_nonmember_member=pairs,seed=c['seed'],selection='source identity and TRAIN annotation only')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('config','local','output'):parser.add_argument(k,type=Path)
    a=parser.parse_args()
    roster=reserve(load_config(a.config,a.local)[0])
    roster['config_sha256']=file_hash(a.config)
    if not a.output.exists():commit_json(a.output,roster)
    elif json.loads(a.output.read_bytes())!=roster:raise ValueError('sealed roster differs')
    print(json.dumps(dict(sha256=file_hash(a.output),**{k:v for k,v in roster.items() if k!='ids'}),indent=2))
