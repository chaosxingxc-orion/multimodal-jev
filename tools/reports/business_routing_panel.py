"""Pre-register a score-blind confirmation roster and load already certified TRAIN episodes."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.fixed_card_sampling import norm
from multimodal_jev.local_checkpoint import commit_json, commit_file
from tools.reports.active_edge_panel import checked
from tools.reports.audit_card_scoring_benchmark import validate_block
from tools.reports.card_scoring_multihost import block_tasks
from tools.reports.pilot_stage2_business_rewards import key


def business_config(c):
    options=json.loads(checked(c['reward_spec']).read_bytes())
    if set(c)&set(options):
        raise ValueError('ambiguous business reward and execution options')
    return dict(c,**options)


def prepare(c):
    view=checked(c['training_view'])
    manifest=json.loads(view.read_bytes())
    def asset(name):
        return checked(dict(path=view.parent/name,sha256=manifest['files'][name]))
    meta=[json.loads(l) for l in asset('audio-index.jsonl').read_bytes().splitlines()]
    episodes=[json.loads(l) for l in asset('episodes.jsonl').read_bytes().splitlines()]
    release=checked(c['release_manifest'])
    release_rows=checked(dict(path=release.parent/'learning.jsonl',sha256=json.loads(release.read_bytes())['files']['learning.jsonl']))
    admitted={r['id']:r for line in release_rows.read_bytes().splitlines() if
              (r:=json.loads(line))['official_split']=='train' and r['role']=='learning' and not r['known_pending_source']}
    with np.load(asset('reference.npz'),allow_pickle=False) as f:
        training,yt,pt,labels=[f[k] for k in ('ids','gold','frozen_probability','labels')]
    if list(training)!=[r['id'] for r in meta]: raise ValueError('unexpected training roster')
    idx={uid:i for i,uid in enumerate(training)}
    order={}
    for r in c['rounds']:
        hard=[e for e in episodes if e['role']=='hard' and e['fold']==r]
        replay=[e for e in episodes if e['role']=='uniform' and e['fold']==r]
        if len(hard)!=c['steps']*c['hard_per_update'] or len(replay)!=c['steps']*c['replay_per_update']:
            raise ValueError('macro budget cannot consume the registered view')
        order['hard_'+str(r)]=np.asarray([[idx[e['anchor']],idx[e['reverse']],idx[e['guard']],
                                      idx[e['equivalent'][0]],idx[e['equivalent'][1]]] for e in hard])
        order['equity_'+str(r)]=np.asarray([e['equivalent'][2] for e in hard])
        order['replay_'+str(r)]=np.asarray([idx[e['anchor']] for e in replay])
    with np.load(checked(c['factors_pin']),allow_pickle=False) as f:
        ids,g,y,folds=[f[k] for k in ('ids','groups','gold','folds')]
        equiv=[f[f'pair_exact:different/{sign}'] for sign in (0,1)]
    blocked=set(r['group'] for r in meta)
    for name in ('prior_arrays','previous_panel'):
        with np.load(checked(c[name]),allow_pickle=False) as f: blocked.update(f['groups'])
    with np.load(checked(c['reserved_calibration']),allow_pickle=False) as f:
        if not np.array_equal(g,f['group']): raise ValueError('wrong calibration index')
        blocked.update(g[f['calibrate']]);blocked.update(g[f['confirm']])
    # Rank groups by an outcome-independent hash; keep same-word recordings together.
    eligible=[i for i in np.flatnonzero(np.isin(folds,c['rounds'])) if g[i] not in blocked and ids[i] in admitted]
    eligible.sort(key=lambda i:(key(c['seed'],'confirm-real',str(g[i])),str(ids[i])))
    real=eligible[:c['real_confirm']]
    if len(real)!=c['real_confirm']:raise ValueError('insufficient independent real records')
    remap=np.full(len(ids),-1,dtype=int);remap[real]=np.arange(len(real))
    for sign, edges in enumerate(equiv):
        a,b,k=edges.T; keep=(remap[a]>=0)&(remap[b]>=0)
        if not keep.any(): raise ValueError('missing speaker contrast')
        order['confirm_'+str(sign)]=np.column_stack([remap[a[keep]],remap[b[keep]],k[keep]])
    full=json.loads(checked(c['full_pin']).read_bytes()); catalog={v['id']:v for v in full['rows']}
    if full['labels']!=labels.tolist() or full['source_cards_sha256']!=c['cards_sha']: raise ValueError('menu mismatch')
    prior=json.loads(checked(c['prior_metadata']).read_bytes())
    old={v['id'] for v in prior['rows'] if v['synthetic']}
    annotations=[json.loads(line) for line in checked(c['train_annotation']).read_bytes().splitlines()]
    texts={norm(row['sentence']) for row in annotations}
    sources={row['slurp_id'] for row in annotations}
    hashes={v['audio_sha256'] for v in full['rows'] if not v['synthetic']}
    synth=json.loads(checked(c['synth_roster']).read_bytes())
    def identity(e):return norm(e['annotation_text']),e['slurp_id'],e['audio_sha256']
    for row in synth:
        if row['id'] in old:
            text,source,sha=identity(row);texts.add(text);sources.add(source);hashes.add(sha)
    fresh=[]
    for row in sorted(synth,key=lambda v:key(c['seed'],'confirm-synth',v['id'])):
        if row['role']!='learning' or row['official_split']!='train' or row['known_pending_source']:continue
        text,source,sha=identity(row)
        if text in texts or source in sources or sha in hashes:continue
        fresh.append(row);texts.add(text);sources.add(source);hashes.add(sha)
        if len(fresh)==c['blind_confirm']:break
    if len(fresh)!=c['blind_confirm']:raise ValueError('insufficient independent synthetic records')
    hold=[*ids[real],*[v['id'] for v in fresh]]
    all_ids=[*training,*hold]; rows=[catalog[i] for i in all_ids]
    if len(set(all_ids))!=len(all_ids) or set(v['audio_sha256'] for v in rows[len(training):])&{v['audio_sha256'] for v in rows[:len(training)]}:
        raise ValueError('overlapping training and confirmation audio')
    for uid in ids[real]:
        if any(admitted[uid][k]!=catalog[uid][k] for k in ('intent','audio_sha256')):raise ValueError('invalid real truth')
    for row in fresh:
        if any(row[k]!=catalog[row['id']][k] for k in ('intent','audio_sha256')):raise ValueError('invalid synthetic truth')
    score_root=Path(c['full_pin']['path']).parents[1]
    audit=json.loads(checked(c['score_audit']).read_bytes())
    if not audit['passed'] or audit['policy_id']!=manifest['source_policy'] or audit['full_sha256']!=c['full_pin']['sha256']:
        raise ValueError('wrong scored endpoint')
    sc=json.loads((score_root/'entry/score.json').read_bytes())['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    wanted=set(hold)
    def read(task):
        if file_hash(task[1])!=task[0]:raise ValueError('changed score block')
        return {uid:p for uid,p in zip(task[3],validate_block(task[1:]),strict=True) if uid in wanted}
    scores={}
    with ThreadPoolExecutor(max_workers=c['io_workers']) as workers:
        for sub in workers.map(read,[t for t in block_tasks(score_root,sc,full,audit) if wanted.intersection(t[3])]):scores.update(sub)
    if set(scores)!=wanted:raise ValueError('incomplete confirmation reference')
    threshold=json.loads(checked(c['previous_metadata']).read_bytes())['threshold']
    out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
    if list(y[real])!=[full['labels'].index(catalog[u]['intent']) for u in ids[real]]: raise ValueError('column truth differs')
    meta_out=dict(rows=rows,threshold=threshold,labels=full['labels'],hold_offset=len(training),source_policy=audit['policy_id'])
    arrays=dict(ids=np.array(all_ids),baseline=np.vstack((pt,np.array([scores[u] for u in hold],dtype=pt.dtype))),
                gold=np.r_[yt,y[real],[full['labels'].index(v['intent']) for v in fresh]],
                groups=np.array([*[r['group'] for r in meta],*g[real],*['synth:'+str(v['slurp_id']) for v in fresh]]),**order)
    if (out/'panel.npz').exists():
        with np.load(out/'panel.npz',allow_pickle=False) as saved:
            if set(saved)!=set(arrays) or any(not np.array_equal(v,saved[k]) for k,v in arrays.items()):raise ValueError('existing panel differs')
    else: commit_file(out/'panel.npz',lambda f:np.savez(f,**arrays))
    if (out/'panel.json').exists():
        if json.loads((out/'panel.json').read_bytes())!=meta_out:raise ValueError('existing metadata differs')
    else:commit_json(out/'panel.json',meta_out)
    if any(file_hash(out/name)!=sha for name,sha in c['panel_pins'].items()):raise ValueError('registered confirmation identity differs')
    return dict(confirm=len(hold),real=len(real),synthetic=len(fresh),real_groups=len(set(g[real])),
                speaker_pairs=[len(arrays[f'confirm_{s}']) for s in (0,1)],train=len(training),
                train_manifest=file_hash(view),files={k:file_hash(out/k) for k in ('panel.npz','panel.json')})
