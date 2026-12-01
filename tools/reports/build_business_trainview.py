"""Publish frozen TRAIN-only counterfactual episodes; leave live experiments immutable."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_file, commit_json
from multimodal_jev.local_config import load_config


def checked(pin):
    path = Path(pin['path'])
    if file_hash(path) != pin['sha256']:
        raise ValueError(f'input identity changed: {path.name}')
    return path


def stratified(indices, keys, count, rng):
    """Visit confusion types in shuffled rounds, without duplicating recordings."""
    buckets = defaultdict(list)
    for i in indices:
        buckets[keys[i]].append(int(i))
    names = sorted(buckets)
    for items in buckets.values():
        rng.shuffle(items)
    if len(indices) < count:
        raise ValueError('insufficient unique eligible anchors')
    out = []
    while len(out) < count:
        for j in rng.permutation(len(names)):
            bucket = buckets[names[j]]
            if bucket:
                out.append(bucket.pop())
                if len(out) == count:
                    break
    return out


def build(cfg, identity):
    full = json.loads(checked(cfg['full']).read_bytes())
    audit = json.loads(checked(cfg['score']).read_bytes())
    fact = json.loads(checked(cfg['factor_receipt']).read_bytes())
    if (audit['passed'] is not True or audit['full_sha256'] != cfg['full']['sha256']
            or fact['input_sha256'] != cfg['factors']['sha256']
            or fact['policies']['source_policy'] != audit['policy_id']
            or fact['policies']['training_score_sha256'] != audit['score_sha256']):
        raise ValueError('frozen scores not bound to audited model and roster')
    release = checked(cfg['release'])
    roster = checked(dict(path=release.parent/'learning.jsonl',
                          sha256=json.loads(release.read_bytes())['files']['learning.jsonl']))
    approved = {r['id']:r for line in roster.read_bytes().splitlines() if
                (r := json.loads(line))['official_split'] == 'train' and r['role'] == 'learning'
                and r['known_pending_source'] is False}
    source = {r['id']:r for r in full['rows']}
    labels = full['labels']
    with np.load(checked(cfg['factors']), allow_pickle=False) as f:
        ids, y, p, g, folds = (f[k] for k in ('ids','gold','prob','groups','folds'))
        eq = [f[f'pair_exact:different/{s}'] for s in (0,1)]
    if (len(set(ids)) != len(ids) or p.shape != (len(ids),len(labels))
            or not np.isfinite(p).all() or not np.all((p >= 0) & (p <= 1))):
        raise ValueError('invalid source bank')
    reserved = set()
    for pin in cfg['reserved_panels']:
        with np.load(checked(pin),allow_pickle=False) as old:
            reserved.update(old['groups'])
    with np.load(checked(cfg['calibration']),allow_pickle=False) as old:
        if not np.array_equal(old['group'],g) or not np.array_equal(old['gold'],y):
            raise ValueError('calibration index does not describe TRAIN')
        reserved.update(g[old['confirm']]); reserved.update(g[old['calibrate']])
    used = set()
    records, metadata, summaries = [], {}, []
    rivals = np.where(np.arange(len(labels)) != y[:,None],p,-1).argmax(1)
    margins = p[np.arange(len(ids)),y] - p[np.arange(len(ids)),rivals]
    keys = list(zip(y.tolist(),rivals.tolist()))
    output = Path(cfg['output'])
    for fold in cfg['folds']:
        rng = np.random.default_rng([cfg['seed'],fold])
        pool = np.flatnonzero((folds == fold) & ~np.isin(g,list(reserved)))
        groups = set(g[pool])
        if groups & used:
            raise ValueError('source groups cross training folds')
        used |= groups
        for i in pool:
            uid = ids[i]
            a, row = approved[uid],source[uid]
            if (row['synthetic'] or a['audio_sha256'] != row['audio_sha256']
                    or a['intent'] != row['intent'] or a['intent'] != labels[y[i]]):
                raise ValueError('unverified audio, split or member truth')
        strict = pool[margins[pool]<0]
        classes = {j:pool[y[pool] == j] for j in np.unique(y[pool])}
        choices = {i:cand[g[cand]!=g[i]] for i in strict if (cand:=classes.get(rivals[i])) is not None}
        hard = stratified([i for i,peers in choices.items() if len(peers)],keys,cfg['hard_per_fold'],rng)
        # Independent uniform sampling for the proper membership component; do not filter by outcome.
        replay = rng.choice(pool,size=cfg['representative_per_fold'],replace=False)
        guard_pool = pool[(margins[pool]>0)&(margins[pool]<=cfg['guard_margin'])]
        guards = rng.choice(guard_pool,size=len(hard),replace=False)
        eqs = []
        for s,edges in enumerate(eq):
            selected = edges[np.isin(edges[:,0],pool)&np.isin(edges[:,1],pool)]
            if not (np.all((y[selected[:,0]]==selected[:,2])==bool(s)) and
                    np.all((y[selected[:,1]]==selected[:,2])==bool(s))):
                raise ValueError('wrong equivalence truth')
            eqs.append(rng.permutation(selected))
            if len(eqs[-1]) < (len(hard)+1)//2:
                raise ValueError('insufficient verified speaker pairs')
        def register(i):
            uid = str(ids[i])
            metadata[uid] = dict(id=uid,fold=fold,group=str(g[i]),audio_sha256=source[uid]['audio_sha256'],
                                 intent=labels[y[i]],gold=int(y[i]),rival=int(rivals[i]),source_index=int(i))
            return uid
        reverse = []
        start = len(records)
        for step,i in enumerate(hard):
            cand = choices[i]; weight = p[cand,y[i]].astype(float)**cfg['reverse_power']
            rho = cfg['uniform_partner_fraction']
            q = (1-rho)*weight/weight.sum()+rho/len(cand) if weight.sum() else np.ones(len(cand))/len(cand)
            pos = rng.choice(len(cand),p=q); j = cand[pos]; reverse.append(int(j))
            u,v,card = eqs[step%2][step//2]
            if g[i]==g[j] or ids[u]==ids[v] or source[ids[i]]['audio_sha256']==source[ids[j]]['audio_sha256']:
                raise ValueError('invalid acoustic contrast')
            records.append(dict(fold=fold,role='hard',anchor=register(i),reverse=register(j),
                       cards=[int(y[i]),int(y[j])],guard=register(guards[step]),partner_q=float(q[pos]),
                       equivalent=[register(u),register(v),int(card),step%2]))
        records.extend(dict(fold=fold,role='uniform',anchor=register(i),
                            inclusion_probability=len(replay)/len(pool)) for i in replay)
        # Consumers read the frozen, mixed order instead of learning an all-hard prefix.
        records[start:] = [records[start+i] for i in rng.permutation(len(records)-start)]
        summaries.append(dict(fold=fold,pool=len(pool),strict=len(strict),supported=sum(bool(len(v)) for v in choices.values()),
               hard=len(hard),uniform=len(replay),confusions=len({keys[i] for i in hard}),
               distinct_hard_groups=len(set(g[hard])),unique_reverse=len(set(reverse)),
               uniform_also_hard=len(set(hard)&set(replay)),distinct_recordings=sum(v['fold']==fold for v in metadata.values())))
    output.mkdir(exist_ok=True,parents=True)
    ordered = sorted(metadata)
    arrays = dict(ids=np.array(ordered),frozen_probability=p[[metadata[u]['source_index'] for u in ordered]],
                  gold=np.array([metadata[u]['gold'] for u in ordered]),labels=np.array(labels))
    payloads = {'episodes.jsonl':records,'audio-index.jsonl':[metadata[u] for u in ordered]}
    hashes = {}
    for name,rows in payloads.items():
        content = ''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in rows).encode()
        hashes[name] = hashlib.sha256(content).hexdigest()
        path = output/name
        if path.exists():
            if file_hash(path)!=hashes[name]: raise ValueError('published episode bank differs')
        else:
            commit_file(path,lambda f:f.write(content))
    path = output/'reference.npz'
    if path.exists():
        with np.load(path,allow_pickle=False) as existing:
            if set(existing)!=set(arrays) or any(not np.array_equal(existing[k],v) for k,v in arrays.items()):
                raise ValueError('published references differ')
    else:
        commit_file(path,lambda f:np.savez(f,**arrays))
    hashes[path.name] = file_hash(path)
    receipt = dict(schema=cfg['schema'],template=identity['template_sha256'],seed=cfg['seed'],files=hashes,
             source_policy=audit['policy_id'],source_cards=full['source_cards_sha256'],source_manifest=cfg['full']['sha256'],
             inputs={k:cfg[k]['sha256'] for k in ('full','score','release','factors','factor_receipt','calibration')},
             reserved=[v['sha256'] for v in cfg['reserved_panels']],folds=summaries,episodes=len(records),
             distinct_audio=len(metadata),by_role=dict(Counter(r['role'] for r in records)),npu_executed=False)
    path = output/'manifest.json'
    if path.exists():
        if json.loads(path.read_bytes())!=receipt: raise ValueError('published identity differs')
    else:
        commit_json(path,receipt)
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path); parser.add_argument('local',type=Path)
    args=parser.parse_args()
    print(json.dumps(build(*load_config(args.config,args.local)),indent=2))
