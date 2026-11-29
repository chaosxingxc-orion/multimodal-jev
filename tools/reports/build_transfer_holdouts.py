"""Freeze project splits and derive directional MINDS cards using only the TRAIN slice."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

from multimodal_jev.baseline import file_hash


def write(path, value):
    data = (json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + '\n').encode()
    if path.exists() and path.read_bytes() != data:
        raise ValueError(f'published content changed: {path}')
    if not path.exists():
        path.write_bytes(data)
    return sha256(data).hexdigest()


def norm(text):
    return ' '.join(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text or '').casefold()))


def parquet(path, cols):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    return pf.read(columns=cols).to_pylist(), json.loads(pf.schema_arrow.metadata[b'huggingface'])['info']['features']


def sealed(root, ds, digest):
    if file_hash(root/'MANIFEST.json') != digest:
        raise ValueError('source seal changed')
    m = json.loads((root/'MANIFEST.json').read_bytes())
    def get(path):
        if file_hash(root/path) != m['files'][path]:
            raise ValueError('seal member changed')
        return json.loads((root/path).read_bytes())
    rows = get(f'inference/{ds}/rows.json')
    targets = get(f'scoring/{ds}/targets.json')
    if any((a['id'],a['audio_sha256']) != (b['id'],b['audio_sha256']) for a,b in zip(rows,targets,strict=True)):
        raise ValueError('unpaired sealed truth')
    out = {r['id']:r for r in targets}
    if len(out) != len(rows):
        raise ValueError('duplicate sealed id')
    return out


def groupsplit(records, seed, frac):
    """Connected components of all leakage keys, including transitive/cross-stratum groups."""
    parent = {r['id']:r['id'] for r in records}
    if len(parent) != len(records) or not 0 < frac < 1:
        raise ValueError('invalid split input')
    def root(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    first = {}
    for r in records:
        for key in r['keys']:
            if key[-1]:
                a,b = root(r['id']),root(first.setdefault(key,r['id']))
                parent[max(a,b)] = min(a,b)
    comps = defaultdict(list)
    for r in records:
        comps[root(r['id'])].append(r)
    totals, picked = Counter(),Counter()
    test = set()
    def order(k):
        return (-len(comps[k]), sha256(f'{seed}:{k}'.encode()).digest())
    for k in sorted(comps,key=order):
        counts = Counter(r['stratum'] for r in comps[k])
        totals.update(counts)
        before = sum((picked[s]-frac*totals[s])**2 for s in counts)
        after = sum((picked[s]+n-frac*totals[s])**2 for s,n in counts.items())
        if after < before:
            test.update(r['id'] for r in comps[k]); picked.update(counts)
    if set(totals) != set(picked) or any(picked[s] == totals[s] for s in totals):
        raise ValueError('lost a stratum in one split')
    train = set(parent)-test
    keysets = [{key for r in records if r['id'] in ids for key in r['keys'] if key[-1]} for ids in (train,test)]
    if keysets[0] & keysets[1]:
        raise ValueError('split leakage')
    return dict(train=sorted(train),test=sorted(test)),dict(
        groups=len(comps), train_groups=sum(k in train for k in comps),
        test_groups=sum(k in test for k in comps), train=len(train),test=len(test),
        overlap_ids=0,overlap_group_keys=0,
        strata={s:dict(train=n-picked[s],test=picked[s]) for s,n in totals.items()})


def train_confusions(c, archive, dataset, train, labels):
    from multimodal_jev import evaluation_blocks as blocks
    manifest = blocks.checked_plan(archive, blocks.read(archive/'plan.json')['plan']['namespace'])
    plan = manifest['plan']
    if (manifest['sha256'] != c['history_plan'] or plan['policies']['stage1'] != c['policy_id']
            or plan['inputs'][dataset]['seal_sha256'] != c['minds_seal']):
        raise ValueError('unbound TRAIN predictions')
    seen = set()
    confusion = Counter()
    for block in plan['blocks']:
        if (block['dataset'], block['arm']) != (dataset, 'stage1'):
            continue
        for row in blocks.read_block(archive, manifest, block)['prob']['records']:
            uid = row['id']
            if uid not in train:
                continue
            if uid in seen or len(row['prob']) != len(labels):
                raise ValueError('duplicate or incomplete TRAIN prediction')
            seen.add(uid)
            confusion[train[uid][0], labels[max(range(len(labels)), key=row['prob'].__getitem__)]] += 1
    if seen != set(train):
        raise ValueError('missing TRAIN predictions')
    return confusion


def cards(c, source, train_ids, labels, confusion):
    if sorted(source) != sorted(train_ids):
        raise ValueError('rule compiler must receive exactly TRAIN')
    definitions = {r['id']:r['description'] for r in labels}
    specs = json.loads(Path(c['semantic_clauses']).read_bytes())
    if set(specs) != set(definitions):
        raise ValueError('incomplete semantic ontology')
    texts = {u:' '+norm(r[2])+' ' for u,r in source.items()}
    sizes = Counter(r[0] for r in source.values())
    witnesses = {}
    for k, spec in specs.items():
        peer = spec['peer']
        if peer == k or peer not in definitions:
            raise ValueError('invalid semantic peer')
        # Balanced bilateral Top-1 confusion on TRAIN; this complements the semantic peer.
        near = max(sorted(set(specs)-{k}), key=lambda j: confusion[k,j]/sizes[k]+confusion[j,k]/sizes[j])
        valid = []
        for idx,clause in enumerate(spec['clauses']):
            groups = clause['all_of']
            if not groups or not all(g and all(norm(x)==x and x for x in g) for g in groups):
                raise ValueError('invalid phrase matcher')
            hits = [u for u,t in texts.items() if all(any(' '+x+' ' in t for x in g) for g in groups)]
            pos = sorted(u for u in hits if source[u][0]==k)
            locs = len({source[u][1] for u in pos})
            if len(pos) < c['min_support'] or locs < c['min_locales'] or len(pos)/len(hits) < c['min_precision']:
                continue
            valid.append(dict(index=idx,meaning=clause['meaning'],support_ids=pos,positive=len(pos),
                              other=len(hits)-len(pos),peer=sum(source[u][0]==peer for u in hits),locales=locs))
        if not valid:
            raise ValueError('no TRAIN evidence for '+k)
        witnesses[k] = dict(peer=peer, confused_peer=near, outbound=confusion[k,near],
                            inbound=confusion[near,k], population=sizes[k], clauses=valid)
    out = {}
    for k,w in witnesses.items():
        # Only state a semantic boundary with positive evidence on BOTH sides.
        # A frequent model confusion without a supported contrast is diagnostic only.
        admitted = []
        for rule in specs[k]['boundaries']:
            p = rule['peer']
            if p not in (w['peer'],w['confused_peer']):
                continue
            own = next((i for i in w['clauses'] if i['index']==rule['own_clause']),None)
            other = next((i for i in witnesses[p]['clauses'] if i['index']==rule['peer_clause']),None)
            if own and other:
                admitted.append(dict(rule, own_support=own['positive'],peer_support=other['positive']))
        if not admitted:
            raise ValueError('missing supported pairwise boundary: '+k)
        w['boundaries'] = admitted
        out[k] = definitions[k]+' Membership: '+' '.join(i['meaning'] for i in w['clauses'])
        for rule in admitted:
            p = rule['peer']
            out[k] += ' Distinguish from '+p.replace('_',' ')+': here the goal is '+specs[k]['outcome']+'; for '+p.replace('_',' ')+', it is '+specs[p]['outcome']+'.'
    return out,witnesses


def build(c, data, native, output, *, archive=None):
    dst=output; dst.mkdir(parents=True,exist_ok=True)
    ds='MINDS_native14'; gold=sealed(native,ds,c['minds_seal'])
    records=[]; annotations={}; catalog=None
    for path in sorted((data/'minds14').glob('*/train-*.parquet')):
        rows,ft=parquet(path,['path','lang_id','intent_class','transcription','english_transcription'])
        cats=ft['intent_class']['names']
        if catalog is not None and catalog!=cats: raise ValueError('inconsistent ontology')
        catalog=cats
        for r in rows:
            loc=ft['lang_id']['names'][r['lang_id']]; k=cats[r['intent_class']]
            uid='minds14:'+sha256((loc+'\0'+r['path']).encode()).hexdigest()
            if uid in annotations or (k,loc)!=(gold[uid]['gold'],gold[uid]['group']):raise ValueError('unbound source row')
            annotations[uid]=(k,loc,r['english_transcription'] or '')
            records.append(dict(id=uid,stratum=loc+'/'+k,keys=[('audio',gold[uid]['audio_sha256']),
                                ('original',loc,norm(r['transcription'])),('english',norm(r['english_transcription']))]))
    if set(annotations)!=set(gold): raise ValueError('incomplete MINDS metadata')
    split,info=groupsplit(records,c['seed'],c['test_fraction'])
    pins={s:write(dst/(ds+'-'+s+'.json'),v) for s,v in split.items()}
    summary={ds:dict(info,rosters=pins)}
    if archive is not None:
        if file_hash(c['definition'])!=c['definition_sha256']:raise ValueError('definition changed')
        labels=json.loads(Path(c['definition']).read_bytes())['candidates']
        if [l['id'] for l in labels]!=catalog:raise ValueError('native label order changed')
        train = {i:annotations[i] for i in split['train']}
        confusion = train_confusions(c,archive,ds,train,catalog)
        text,proof=cards(c,train,split['train'],labels,confusion)
        evidence=write(dst/'rule-support.json',proof)
        overlay=dict(schema='jev-train-derived-cards-v1',dataset=ds,seal_sha256=c['minds_seal'],
                     rules=text,split_sha256=pins,evidence_sha256=evidence, history_plan=c['history_plan'],
                     definition_sha256=c['definition_sha256'], clause_sha256=file_hash(c['semantic_clauses']),
                     source='released_english_transcription_and_intent_class_on_train_only')
        oh=write(dst/'cards.json',overlay)
        write(dst/'rule-provenance.json',dict(overlay_sha256=oh,rule_support_sha256=evidence,rosters=pins))
    ds='MMSU_polysemy'; gold=sealed(data/'mmsu-jev/polysemy-v1',ds,c['mmsu_seal'])
    records=[]
    for path in sorted((data/'mmsu/data').glob('*.parquet')):
        rows,_=parquet(path,['id','task_name','question'])
        for r in rows:
            if r['task_name']!='polysemy_reasoning':continue
            uid=r['id']; q=norm(r['question'])
            terms=re.findall(r'["“]([^"”]+)["”]',r['question'])
            records.append(dict(id=uid,stratum='polysemy',keys=[('audio',gold[uid]['audio_sha256']),('question',q),
                *(('target_word',norm(t)) for t in terms)]))
    if {r['id'] for r in records}!=set(gold):raise ValueError('incomplete MMSU')
    split,info=groupsplit(records,c['seed'],c['test_fraction'])
    summary[ds]=dict(info,rosters={s:write(dst/(ds+'-'+s+'.json'),v) for s,v in split.items()})
    ds='SIB_FLEURS_eng_topic7'; gold=sealed(data/'sib-fleurs-jev/eng-topic-v1',ds,c['sib_seal'])
    sets={}; summary[ds]={}
    for part in ['train','validation','test']:
        ids=[];groups=set(); texts=set(); files=set(); sentences=Counter()
        for path in sorted((data/'sib-fleurs/data/eng_Latn').glob(part+'-*.parquet')):
            rows,ft=parquet(path,['id','filename','sentence','category'])
            for r in rows:
                group=str(r['id']); groups.add(group);texts.add(norm(r['sentence'])); k=ft['category']['names'][r['category']]
                for f in r['filename']:
                    uid=group+':'+f;ids.append(uid);files.add(f);sentences[k]+=1
                    if part=='test' and (gold[uid]['gold'],gold[uid]['group'])!=(k,group):raise ValueError('SIB seal mismatch')
        if not ids or len(ids)!=len(set(ids)) or (part=='test' and set(ids)!=set(gold)):raise ValueError('invalid SIB roster')
        sets[part]=(groups,texts,files)
        summary[ds][part]=dict(recordings=len(ids),groups=len(groups),per_class=sentences,
                                roster_sha256=write(dst/(ds+'-'+part+'.json'),sorted(ids)))
    summary[ds]['overlap']={a+'_'+b:[len(x&y) for x,y in zip(sets[a],sets[b])] for a,b in
                            [('train','test'),('validation','test'),('train','validation')]}
    # Retain official boundaries; real and synthetic training may record the same sentence.
    ds='SLURP'; summary[ds]={}; sets={}
    for part in ['train','train_synthetic','devel','test']:
        groups=set();rec=set();texts=set(); labels=set(); references=0
        path=data/'slurp/metadata'/(part+'.jsonl')
        for line in path.read_text().splitlines():
            r=json.loads(line);groups.add(r['slurp_id']);texts.add(norm(r['sentence']));labels.add(r['intent'])
            for a in r['recordings']:
                references+=1
                rec.add(a['file'])
        sets[part]=(groups,texts,rec)
        summary[ds][part]=dict(recordings=len(rec),recording_references=references,groups=len(groups),classes=len(labels),metadata_sha256=file_hash(path))
    summary[ds]['overlap_with_test']={p:[len(x&y) for x,y in zip(sets[p],sets['test'])] for p in sets if p!='test'}
    write(dst/'splits.json',summary)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('config','datasets','native_seal','output'):p.add_argument(key,type=Path)
    p.add_argument('--train-prediction-archive', type=Path, help='Derive cards using TRAIN-only text, labels and original predictions')
    a=p.parse_args()
    build(json.loads(a.config.read_bytes()),a.datasets,a.native_seal,a.output,archive=a.train_prediction_archive)
