"""Score frozen probe weights on the archived audio menus and audit paired changes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.equal_coverage import evaluate
from multimodal_jev.probe_transfer_shards import enabled_arms, assemble
from multimodal_jev.evaluation_blocks import content_key
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from tools.reports.audit_transfer_reversals import read_endpoints


def read(path):
    return json.loads(Path(path).read_bytes())


def historical(c):
    return load_config(Path(c['archive_config']), Path(c['archive_local']))[0]


def metrics(ids, groups, y, base, candidate, statistics, repeated):
    ix = np.arange(len(y))
    winners = np.stack([p.argmax(1) for p in (base, candidate)])
    hits = winners == y
    confidence = np.stack([p.max(1) for p in (base, candidate)])
    routing = evaluate(ids, groups, confidence, ~hits, **statistics)
    gold = candidate[ix, y]
    rivals = np.where(np.arange(candidate.shape[1]) == y[:, None], -1, candidate).max(1)
    result = dict(queries=len(ids), correct=int(hits[1].sum()), accuracy=float(hits[1].mean()),
                  top1_probability=float(confidence[1].mean()), gold_probability=float(gold.mean()),
                  rival_probability=float(rivals.mean()), gold_brier=float(((1-gold)**2).mean()),
                  fixed=int((~hits[0] & hits[1]).sum()), lost=int((hits[0] & ~hits[1]).sum()),
                  accepted_accuracy=1-routing['errors'][2]/routing['accepted'], routing=routing)
    if repeated:
        groups = np.array(groups)
        pairs = [(i, j) for i in ix for j in ix[(ix>i) & (groups==groups[i])]]
        if not pairs:
            raise ValueError('no repeated semantic groups')
        i, j = np.array(pairs).T
        if np.any(y[i]!=y[j]):
            raise ValueError('inconsistent equivalent pair gold')
        result['equivalence'] = dict(pairs=len(i), winner_disagrees=int((winners[1,i]!=winners[1,j]).sum()),
                                     true_gap_p90=float(np.quantile(abs(gold[i]-gold[j]), .9)),
                                     both_correct=int((hits[1,i]&hits[1,j]).sum()))
    return result


def endpoint_lanes(frozen):
    fold, = frozen['rounds']
    if ('probe_pairs' in frozen) == ('fold_tasks' in frozen):
        raise ValueError('expected one frozen lane layout')
    if 'fold_tasks' in frozen:
        tasks = frozen['fold_tasks']
        if any(task['fold'] != fold for task in tasks):
            raise ValueError('unexpected probe fold')
        names = [task['arm'] for task in tasks]
    else:
        names = [name for pair in frozen['probe_pairs'] for name in pair]
    if not names or len(set(names)) != len(names) or set(names) != set(frozen['arms']):
        raise ValueError('incomplete or duplicate endpoint assignment')
    return [(lane, name, f'{name}_{fold}') for lane, name in enumerate(names)]


def prepare(c):
    source = Path(c['source'])
    proof = read(c['source_receipt'])['result']
    if (proof['status']!='audited' or not any(e['file']=='audit.json' and e['sha256']==file_hash(source/'audit.json')
                                               for e in proof['evidence'])):
        raise ValueError('shared source screen has no independent receipt')
    audit = read(source/'audit.json')
    fit = read(source/'fit.json')
    if (not audit['audited'] or audit['predictions']!=fit['predictions'] or
            file_hash(source/'weights.pt')!=fit['weights']):
        raise ValueError('invalid source fit')
    import torch
    weights = torch.load(source/'weights.pt',map_location='cpu',weights_only=True)
    arch = historical(c)
    plan = dict(arms={}, panels={}, statistics=c['statistics'])
    frozen = read(Path(c['training_package'])/'run.json')
    lanes = endpoint_lanes(frozen)
    if (file_hash(source/'predictions.npz') != audit['predictions']
            or file_hash(source/'panel.json') != frozen['panel_sha']
            or file_hash(source/'panel.npz') != frozen['arrays_sha']
            or set(weights) != {key for _, _, key in lanes}):
        raise ValueError('source population or endpoint collection differs')
    for lane, arm, key in lanes:
        part = source/f'probe-{lane}'
        if file_hash(part/'weights.pt')!=read(part/'fit.json')['weights']:
            raise ValueError('lane weights differ')
        snapshot = torch.load(part/'weights.pt',map_location='cpu',weights_only=True)
        if set(snapshot) != {key}:
            raise ValueError('wrong checkpoint arm or fold')
        local = snapshot[key]
        if local.keys()!=weights[key].keys() or not all(torch.equal(v,weights[key][k]) for k,v in local.items()):
            raise ValueError('merged and lane weights disagree')
        plan['arms'][arm] = dict(key=key,lane=lane,sha256=file_hash(part/'weights.pt'),
                                 layer_count=frozen['layer_count'])
    if set(plan['arms'])!=set(audit['results'])-{'baseline'}:
        raise ValueError('missing probe policy')
    if 'source_admission' in c:
        names = enabled_arms(audit,c['source_admission'])
        plan['arms'] = {name:plan['arms'][name] for name in names}
        width = c['shards_per_endpoint']
        if type(width) is not int or width < 1 or width > len(c['deployment']['devices']):
            raise ValueError('invalid devices per endpoint')
        plan['shards_per_endpoint'] = width
        plan['source_admission'] = c['source_admission']
        if not names:
            return dict(prepared=True,plan=plan,source_audit=file_hash(source/'audit.json'))
    return transfer_plan(c,arch,plan,file_hash(source/'audit.json'))


def transfer_plan(c,arch,plan,source_digest):
    for spec in arch['panels']:
        name=spec['dataset']
        manifest, targets, labels, _, _, _ = read_endpoints(arch,spec)
        resource=c['resources'][name]
        worker=Path(resource['package'])/'entry/block-worker-0.json'
        if file_hash(worker)!=resource['worker_sha256']:
            raise ValueError('different reference endpoint specification')
        plan['panels'][name]=dict(inputs=manifest['plan']['inputs'][name], ids=[t['id'] for t in targets],
                                  reference=arch['policies']['stage1'], labels=labels,
                                  worker_sha256=resource['worker_sha256'], entry=resource['entry'])
        if 'shards_per_endpoint' in plan:
            spec_at_runtime=read(worker)['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
            plan['panels'][name]['block_width']=spec_at_runtime['batch']*spec_at_runtime['queue']['batches_per_block']
    return dict(prepared=True,plan=plan, source_audit=source_digest)


def measure(c):
    root=Path(c['output'])
    plan=read(root/'prepare.json')['plan']
    if not plan['arms'] and plan.get('source_admission')=='probability_candidates':
        return dict(completed=True,receipts=[],npu_executed=False,reason='no_source_candidate')
    d=c['deployment']
    remote_root=d['remote']
    def remote(*args):
        return subprocess.check_output(['ssh','-o','BatchMode=yes',d['host'],shlex.join(map(str,args))],text=True).strip()
    with tarfile.open(root/'source.tgz','w:gz') as archive:
        for name in ('src','tools'):
            archive.add(name,arcname=name,filter=lambda item:None if '__pycache__' in item.name else item)
    remote('mkdir','-p',remote_root)
    subprocess.run(['scp','-q',str(root/'prepare.json'),str(root/'source.tgz'),d['host']+':'+remote_root+'/'],check=True)
    remote('mkdir','-p',remote_root+'/code')
    remote('tar','-xzf',remote_root+'/source.tgz','-C',remote_root+'/code')
    mounts=list(d['mounts'])
    if 'shards_per_endpoint' in plan:
        # Only the source-audited trainable tensors cross hosts; models and test caches stay put.
        if any(m.split(':')[1]=='/training' for m in mounts):
            raise ValueError('ambiguous transfer checkpoint mount')
        for info in plan['arms'].values():
            relative=f"probe-{info['lane']}/weights.pt"
            path=Path(c['source'])/relative
            target=remote_root+'/checkpoints/'+relative
            if file_hash(path)!=info['sha256']:
                raise ValueError('audited checkpoint changed before staging')
            remote('mkdir','-p',str(Path(target).parent))
            subprocess.run(['scp','-q',str(path),d['host']+':'+target],check=True)
            if remote('sha256sum',target).split()[0]!=info['sha256']:
                raise ValueError('transferred checkpoint differs')
        mounts.append(remote_root+'/checkpoints:/training:ro')
    width=plan.get('shards_per_endpoint',1)
    def one(job):
        arm,shard,dev=job
        part=f'-part-{shard}' if 'shards_per_endpoint' in plan else ''
        name=f"{d['tag']}-{arm}{part}"
        args=['docker','create','--network','none','--name',name,'--cpus',str(d['cpus']),'--memory',d['memory'],
              '--shm-size',d['shm'],'-e','ASCEND_RT_VISIBLE_DEVICES=0','-e','PYTHONPATH=/code/src:/code',
              '-e','PYTHONDONTWRITEBYTECODE=1','-w','/code']
        for node in [f'/dev/davinci{dev}','/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc']:
            args+=['--device',node+':'+node]
        for path in [*mounts,remote_root+':/work',remote_root+'/code:/code:ro']:
            args+=['-v',path]
        cid=remote(*args,d['image'],'python','-u','-m','tools.reports.transfer_probe_worker',arm,dev,shard)
        print(arm,cid,flush=True)
        remote('docker','start',cid)
        if remote('docker','wait',cid)!='0' or remote('docker','inspect','--format','{{.Id}} {{.State.Status}} {{.State.ExitCode}}',cid)!=f'{cid} exited 0':
            raise RuntimeError(f'{name}: '+remote('docker','logs','--tail','10',cid))
        path=arm+part+'.json'
        subprocess.run(['scp','-q',f"{d['host']}:{remote_root}/{path}",str(root)],check=True)
        return dict(arm=arm,cid=cid,sha256=file_hash(root/path))
    with ExitStack() as locks:
        for lease in sorted(d['leases']):
            fcntl.flock(locks.enter_context(open(lease,'a')),fcntl.LOCK_EX)
        devices=d['devices']
        sharded='shards_per_endpoint' in plan
        if (len(set(devices))!=len(devices) or len(devices)%width or
                (not sharded and len(devices)!=len(plan['arms']))):
            raise ValueError('distinct and complete device groups required')
        used=devices[:min(len(devices),width*len(plan['arms']))]
        status=remote('npu-smi','info')
        if any(f'No running processes found in NPU {i} ' not in status for i in used):
            raise RuntimeError('requested inference devices occupied')
        receipts=[]
        arms=list(plan['arms'])
        per_wave=len(used)//width
        with ThreadPoolExecutor(max_workers=len(used)) as pool:
            for start in range(0,len(arms),per_wave):
                wave=arms[start:start+per_wave]
                jobs=[(arm,shard,used[pos*width+shard] if sharded else devices[plan['arms'][arm]['lane']])
                      for pos,arm in enumerate(wave) for shard in range(width)]
                rows=list(pool.map(one,jobs))
                if sharded:
                    for pos,arm in enumerate(wave):
                        parts=[root/f'{arm}-part-{shard}.json' for shard in range(width)]
                        rec=rows[pos*width:(pos+1)*width]
                        if any(file_hash(p)!=r['sha256'] for p,r in zip(parts,rec,strict=True)):
                            raise ValueError('inference partition changed before collection')
                        commit_json(root/(arm+'.json'),assemble(plan,arm,[read(p) for p in parts]))
                        receipts.append(dict(arm=arm,parts=rec,sha256=file_hash(root/(arm+'.json'))))
                else:
                    receipts.extend(rows)
    return dict(completed=True,receipts=receipts)


def audit(c):
    root=Path(c['output'])
    plan=read(root/'prepare.json')['plan']
    arch=historical(c)
    prep=read(root/'prepare.json')
    if 'source_admission' in plan:
        source_audit=Path(c['source'])/'audit.json'
        proof=read(c['source_receipt'])['result']
        if (proof['status']!='audited' or prep['source_audit']!=file_hash(source_audit)
                or {'file':'audit.json','sha256':prep['source_audit']} not in proof['evidence']
                or set(enabled_arms(read(source_audit),plan['source_admission']))!=set(plan['arms'])):
            raise ValueError('transfer plan differs from source admission')
    outputs={}
    for r in read(root/'npu.json')['receipts']:
        name=r['arm']
        path=root/(name+'.json')
        if name in outputs or file_hash(path)!=r['sha256']:
            raise ValueError('changed inference output')
        data=read(path)
        if data['arm']!=name or data['plan']!=content_key(plan) or set(data['panels'])!=set(plan['panels']):
            raise ValueError('wrong transfer endpoints')
        outputs[name]=data
    if set(outputs)!=set(plan['arms']):
        raise ValueError('incomplete transfer screen')
    if not outputs and plan.get('source_admission')=='probability_candidates':
        return dict(audited=True,panels={},source_audit=read(root/'prepare.json')['source_audit'],
                    transfer_evaluated=False,admitted=[],reason='no_source_candidate')
    panels={}
    for spec in arch['panels']:
        name=spec['dataset']
        _,targets,labels,y,(base,_),official=read_endpoints(arch,spec)
        ids=[t['id'] for t in targets]
        group=[t['group'] for t in targets]
        arms={}
        for arm in ['baseline', *outputs]:
            pid=arch['policies']['stage1']
            values=base
            if arm!='baseline':
                payload=outputs[arm]['panels'][name]
                if payload['ids']!=ids or payload['labels']!=labels:
                    raise ValueError('candidate menu or population changed')
                pid=content_key([pid,plan['arms'][arm]['sha256'],plan['arms'][arm]['key']])
                if payload['policy_id']!=pid:
                    raise ValueError('candidate snapshot differs')
                values=np.asarray(payload['prob'])
            if values.shape!=base.shape or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
                raise ValueError('invalid transfer probabilities')
            m=metrics(ids,group,y,base,values,c['statistics'],spec.get('same_semantic_group'))
            if 'top1_macro_f1' in official['arms']['stage1']:
                pred=values.argmax(1)
                m['macro_f1']=float(np.mean([2*np.sum((pred==i)&(y==i))/(np.sum(pred==i)+np.sum(y==i))
                                             for i in range(len(labels)) if np.any((pred==i)|(y==i))]))
                if arm=='baseline' and not np.isclose(m['macro_f1'],official['arms']['stage1']['top1_macro_f1']):
                    raise ValueError('reference macro-F1 differs')
            arms[arm]=dict(m,policy_id=pid)
        panels[name]=arms
    return dict(audited=True,panels=panels,source_audit=prep['source_audit'],
                **(dict(admitted=list(plan['arms']),transfer_evaluated=True) if 'source_admission' in plan else {}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('config','local','phase'):
        parser.add_argument(arg)
    args=parser.parse_args()
    cfg,_=load_config(args.config,args.local)
    root=Path(cfg['output'])
    root.mkdir(parents=True,exist_ok=True)
    commit_json(root/(args.phase+'.json'),{'prepare':prepare,'npu':measure,'audit':audit}[args.phase](cfg))
