"""Blind source-TRAIN readout of a previously trained endpoint; never update parameters."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile

import torch
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.source_snapshot import freeze
from multimodal_jev.frozen_probability import reference_logits
from tools.reports.build_membership_tpo import checked, read
from tools.reports.prepare_tpo_windows import macros


def select(rows, plans, counts, seed):
    """Sample by recording without replacement. Condition each later panel on all previous exclusions."""
    old = {s['id'] for plan in plans for b in
           [*(plan['updates'][i] for i in plan['finite']), *plan['membership_readout']]
           for s in b['slots'] if not s['padding']}
    held = set(old)
    panels = {}
    for name, sizes in counts.items():
        groups = {rows[k]['group'] for k in held}
        audio = {rows[k]['audio_sha256'] for k in held}
        words = {rows[k]['wording'] for k in held}
        entries = []
        for st, n in sorted(sizes.items()):
            candidates = [k for k,r in rows.items() if r['stratum']==st and
                          r['group'] not in groups and r['audio_sha256'] not in audio and r['wording'] not in words]
            if not 0 < n <= len(candidates):
                raise ValueError('cannot fill stratum '+st)
            def priority(k):
                return hashlib.sha256(f'{seed}:{name}:{k}'.encode()).digest()
            for k in sorted(candidates,key=priority)[:n]:
                entries.append(dict(id=k,weight=rows[k]['population_weight']*len(candidates)/n))
        held.update(v['id'] for v in entries)
        panels[name] = entries
    return panels


def inputs(c):
    root=Path(c['prior']); ops=root/'ops-admission'; entry=root/'package/entry'
    proof=read(checked(ops/'finite-collected.json',c['receipt_sha']))
    if (not proof['passed'] or proof['window']!='finite' or proof['membership_readout']['readiness']['passed']
            or read(ops/'terminal.json')!={'exit_code':0,'status':'declared_stages_finished'}):
        raise ValueError('expected stopped, audited finite endpoint')
    old=read(checked(Path(c['older_plan']),c['older_sha']))
    bind=proof['binding']
    plan=read(checked(entry/'optimizer-buckets.json',bind['optimizer_sha']))
    data=entry/'targets'
    manifest=read(checked(data/'MANIFEST.json',bind['target_sha']))
    rows=read(checked(data/'rows.json',manifest['files']['rows.json']))
    from tools.reports.build_card_tpo_targets import norm_text
    import json
    anno=c['annotation']; synth=c['synthetic']
    words={}
    with checked(Path(anno['path']),anno['sha256']).open() as f:
        for line in f:
            row=json.loads(line); word=norm_text(row['sentence'])
            for rec in row['recordings']:
                words.setdefault('slurp:'+rec['file'],set()).add(word)
    for row in read(checked(Path(synth['path']),synth['sha256'])):
        words.setdefault(row['id'],set()).add(norm_text(row['annotation_text']))
    for k,r in rows.items():
        if len(words.get(k,()))!=1 or not next(iter(words[k])): raise ValueError('ambiguous or missing TRAIN wording')
        r['wording']=next(iter(words[k]))
    checked(entry/'parent.json',bind['parent_sha'])
    return proof,entry,manifest,rows,[old,plan]


def pack(c):
    from multimodal_jev.card_device_config import physical_devices
    proof,base,m,rows,plans=inputs(c)
    if list(c['sizes'])!=['control','blind'] or any(set(v)!=set(m['strata']) for v in c['sizes'].values()):
        raise ValueError('need complete fixed control and blind strata')
    panels=select(rows,plans,c['sizes'],c['seed'])
    old=read(Path(c['prior'])/'package/admission-local.json')['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
    pkg=Path(c['output']); entry=pkg/'entry'; entry.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parents[2]
    src=freeze(source,entry/'source',patterns=c['source_patterns'],io_workers=c['io_workers'])
    shutil.copyfile(source/'configs/portable/operations/native-seal-container.json',entry/'native-seal-container.json')
    evidence=read(checked(source/c['prior_report'],c['prior_report_sha']))
    if evidence['receipt_sha256']!=c['receipt_sha'] or evidence['endpoint']!=proof['endpoint']:
        raise ValueError('incorrect checkpoint for parity anchors')
    # Mix old parity sentinels into every device's native forward. Not eligible as control or blind.
    archive=Path(c['prior_readout'])
    anchors=[]
    for rank in range(proof['binding']['world_size']):
        key=f'rank-{rank}/membership-readout.json'
        anchors.extend(read(checked(archive/key,evidence['rank_files'][key]))[:1])
    devices=physical_devices(c['devices']); roles=[]
    ids=[v['id'] for vs in panels.values() for v in vs]
    snapshot='/jev-previous/finite/policy'
    common=dict(snapshot=snapshot,endpoint=proof['endpoint'],manifest_sha=proof['manifest_sha256'],
                parent_sha=proof['binding']['parent_sha'],target_sha=proof['binding']['target_sha'],
                max_error=c['max_error'],anchors=anchors)
    commit_json(entry/'panels.json',panels)
    for i,device in enumerate(devices):
        role=f'read-{i}'
        s=dict(common,ids=ids[i::len(devices)],device=device,output='/jev-work/'+role)
        s=dict(phase='membership_control',source=dict(root='/jev-entry/source',sha256=src['manifest_sha256']),
               io_workers=c['io_workers'],probe=s)
        commit_json(entry/(role+'.json'),macros('NATIVE_SEAL_CONTAINER_CONFIG',s))
        roles.append(dict(name=role,devices=[device],visible_ordinal='0',collect=role+'/predictions.json',**c['resources']))
    archive=pkg/'entry.tar'
    with tarfile.open(archive,'x') as out: out.add(entry,arcname='entry')
    pins={str(p.relative_to(entry)):file_hash(p) for p in [entry/'source/FILES.json',*entry.glob('*.json')]}
    ctl={k:old[k] for k in ('host','lease','image','driver_root','shared_root','entrypoint','transfer_timeout')}
    ctl.update(tag=c['tag'],remote_root=str(Path(old['remote_root']).parent/c['tag']),operations=str(pkg/'ops'),
               read_only_mounts=[*old['read_only_mounts'],old['remote_root']+'/entry:/jev-prior-entry',
                                 old['remote_root']+'/finite/policy:'+snapshot],
               archive=str(archive),entry_pins=pins,entry_archive_sha256=file_hash(archive),chains=[[roles]],
               device_group_lease=True,wait_for_lease=True)
    commit_json(pkg/'operations-local.json',macros('NATIVE_SEAL_OPERATIONS_CONFIG',ctl))
    commit_json(pkg/'plan.json',dict(stage='read_only',panels_sha=file_hash(entry/'panels.json'),
                config_sha=file_hash(pkg/'operations-local.json'),rows={k:len(v) for k,v in panels.items()}))


def predict(c):
    from tools.reports.card_tpo_batches import CardTPOBatches,render
    from tools.reports.evaluate_tpo_endpoints import start_model
    t=c['probe']; entry=Path('/jev-prior-entry'); data=entry/'targets'; snap=Path(t['snapshot'])
    p=read(checked(entry/'parent.json',t['parent_sha']))
    m=read(checked(data/'MANIFEST.json',t['target_sha']))
    if read(checked(snap/'MANIFEST.json',t['manifest_sha']))['policy_id']!=t['endpoint']:
        raise ValueError('endpoint identity mismatch')
    rows=read(checked(data/'rows.json',m['files']['rows.json']))
    cards=read(checked(data/'cards.json',m['files']['cards.json']))
    e=p['view_execution']; device=t['device']; pid=t['endpoint']
    out=Path(t['output']); out.mkdir(exist_ok=False)
    args=dict(model=p['model'],base_id=p['base_id'],contract=p['source_contract'],snapshot=str(snap),
              policy_id=pid,physical_devices=[device],max_model_len=e['max_input_tokens'],
              reference_inference=dict(seed=e['actor_seed'],torch_threads=e['actor_threads']),
              process_device_scope=dict(kind='same_container_runtime_visibility_v1',mounted_physical=[device],visible_ordinal='0'))
    if 'model_provider' in p: args['model_provider']=p['model_provider']
    torch.set_num_threads(e['actor_threads'])
    provider,model,dev,_,collate,_=start_model(args,out)
    old=t['anchors']; ids=[a['id'] for a in old]+t['ids']
    if len(set(ids))!=len(ids): raise ValueError('overlap with parity rows')
    batches=[dict(index=i,slots=[dict(id=k,padding=False,weight=1)]) for i,k in enumerate(ids)]
    records=[]; worst_raw=worst_cal=0.
    with CardTPOBatches(batches,rows,cards,m['card_input'],p['card_caches'],e['prefetch'],collate,len(ids)) as src, torch.inference_mode():
        for i,k in enumerate(ids):
            items,_=src.consume(i,pid)
            req=list(render(items[0]['inputs'],src.templates,collate,k,pid))
            logits=provider.forward(model,req,device=dev,dtype=torch.bfloat16,policy_id=pid,**collate).float().cpu().reshape(-1)
            scale=m['membership_objective']['scale']
            if logits.shape!=(len(cards['labels']),) or not torch.isfinite(logits).all(): raise ValueError('invalid logits')
            if i<len(old):
                prev=torch.tensor(old[i]['prob'])
                dz=reference_logits(prev,scale).float()
                worst_raw=max(worst_raw,(logits.sigmoid()-prev).abs().max().item())
                worst_cal=max(worst_cal,((logits*scale['a']+scale['b']).sigmoid()-(dz*scale['a']+scale['b']).sigmoid()).abs().max().item())
                if max(worst_raw,worst_cal)>t['max_error']: raise ValueError(f'old endpoint parity differs: {worst_raw}, {worst_cal}')
            else:
                records.append(dict(id=k,z=logits.tolist()))
    result=dict(endpoint=pid,source=c['source']['sha256'],device=device,anchors=len(old),raw_error=worst_raw,calibrated_error=worst_cal,records=records)
    commit_json(out/'predictions.json',result)
    return dict(device=device,records=len(records))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pack','audit']);p.add_argument('config');p.add_argument('local');a=p.parse_args()
    c=load_config(a.config,a.local)[0]
    if a.action=='pack': pack(c)
    else:
        from tools.reports.membership_control_audit import collect
        collect(c)


if __name__=='__main__': main()
