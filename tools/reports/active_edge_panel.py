"""Select disjoint source TRAIN panels and recover the original full-menu probabilities."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.fixed_card_sampling import norm
from multimodal_jev.local_checkpoint import commit_file, commit_json
from tools.reports.audit_card_scoring_benchmark import validate_block
from tools.reports.card_scoring_multihost import block_tasks
from tools.reports.pilot_stage2_business_rewards import key


def checked(pin):
    p = Path(pin['path'])
    if file_hash(p) != pin['sha256']:
        raise ValueError('changed data: ' + str(p))
    return p


def prepare(c):
    old = Path(c['previous'])
    with np.load(checked(c['factors_pin']), allow_pickle=False) as f:
        ids, groups, y, prob, folds = [f[k] for k in ('ids','groups','gold','prob','folds')]
        equiv = [f['pair_exact:different/'+str(s)] for s in (0,1)]
    with np.load(checked(c['previous_panel']), allow_pickle=False) as p:
        exclude = set(p['groups'])
    full = json.loads(checked(c['full_pin']).read_bytes())
    catalog = {row['id']:row for row in full['rows']}
    labels = full['labels']
    def sample(pop, tag, size):
        order = sorted(pop, key=lambda i:(key(c['seed'],tag,str(groups[i])),str(ids[i])))
        if len(order)<size: raise ValueError(f'insufficient population for {tag}')
        return np.array(order[:size])
    pools=[np.flatnonzero((folds==r)&~np.isin(groups,list(exclude))) for r in c['rounds']]
    chosen=[sample(pool,'train',c['train_per_fold']) for pool in pools]
    unused=set(groups[np.concatenate(pools)])-set(groups[np.concatenate(chosen)])
    real=sample(np.flatnonzero(np.isin(groups,list(unused))),'real-confirm',c['real_confirm'])
    first=np.concatenate([*chosen,real])
    edges={}
    for tag,idx in [*[(str(r),ix) for r,ix in zip(c['rounds'],chosen)],('confirm',real)]:
        pos=np.full(len(ids),-1)
        pos[idx]=np.arange(len(idx))
        for sign,es in enumerate(equiv):
            i,j,k=es.T
            valid=(pos[i]>=0)&(pos[j]>=0)
            edges[f'{tag}_{sign}']=np.column_stack([pos[i[valid]],pos[j[valid]],k[valid]])
            if not valid.any(): raise ValueError('empty verified same-word/different-speaker cell '+tag)
    annotations=[json.loads(l) for l in checked(c['train_annotation']).read_bytes().splitlines()]
    real_text={norm(a['sentence']) for a in annotations}
    real_source={a['slurp_id'] for a in annotations}
    real_sha={row['audio_sha256'] for row in full['rows'] if not row['synthetic']}
    synth=json.loads(checked(c['synth_roster']).read_bytes())
    eligible=[a for a in synth if a['role']=='learning' and a['official_split']=='train' and not a['known_pending_source']
              and norm(a['annotation_text']) not in real_text and a['slurp_id'] not in real_source and a['audio_sha256'] not in real_sha]
    # One example per wording, source, and recording hash; selection never reads model scores.
    reserved=[set(),set(),set()]
    selected=[]
    for a in sorted(eligible,key=lambda a:key(c['seed'],'blind',a['id'])):
        identity=[norm(a['annotation_text']),a['slurp_id'],a['audio_sha256']]
        if any(k in pool for pool,k in zip(reserved,identity)): continue
        for pool,k in zip(reserved,identity): pool.add(k)
        selected.append(a)
        if len(selected)==c['blind_confirm']: break
    if len(selected)!=c['blind_confirm']: raise ValueError('insufficient blind groups')
    score=Path(c['full_pin']['path']).parents[1]
    audit=json.loads(checked(c['score_audit']).read_bytes())
    sc=json.loads((score/'entry/score.json').read_bytes())['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    want={a['id'] for a in selected}
    def collect(task):
        if file_hash(task[1])!=task[0]: raise ValueError('score block content changed')
        matrix=validate_block(task[1:])
        return {uid:v for uid,v in zip(task[3],matrix,strict=True) if uid in want}
    jobs=[t for t in block_tasks(score,sc,full,audit) if want.intersection(t[3])]
    score_by_id={}
    with ThreadPoolExecutor(max_workers=c['io_workers']) as ex:
        for block in ex.map(collect,jobs): score_by_id.update(block)
    if set(score_by_id)!=want: raise ValueError('uncovered blind score')
    blind_ids=[a['id'] for a in selected]; order=[*ids[first],*blind_ids]
    rows=[catalog[i] for i in order]
    if len(set(order))!=len(order) or any(catalog[a['id']]['audio_sha256']!=a['audio_sha256'] or catalog[a['id']]['intent']!=a['intent'] for a in selected):
        raise ValueError('source identity mismatch')
    threshold=json.loads(checked(c['previous_metadata']).read_bytes())['threshold']
    root=Path(c['output']); root.mkdir(exist_ok=True,parents=True)
    arrays=dict(baseline=np.vstack([prob[first],np.array([score_by_id[k] for k in blind_ids],dtype=np.float32)]),
                gold=np.r_[y[first],[labels.index(a['intent']) for a in selected]],ids=np.array(order),
                groups=np.array([*groups[first],*['synth:'+str(a['slurp_id']) for a in selected]]),**edges)
    commit_file(root/'panel.npz',lambda f:np.savez(f,**arrays))
    commit_json(root/'panel.json',dict(rows=rows,labels=labels,threshold=threshold))
    return dict(confirm=len(real)+len(selected),fresh_synthetic=len(selected),real=len(real),eligible=len(eligible),
                files={k:file_hash(root/k) for k in ('panel.npz','panel.json')})
