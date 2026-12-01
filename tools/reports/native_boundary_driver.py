"""Data, Ascend execution and independent collection for the registered 214 pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from tools.reports.native_boundary_panel import prepare
from tools.reports.native_boundary_audit import audit


def execute(cfg):
    d=cfg['deployment']
    root=Path(cfg['output'])
    work=d['remote']
    devices=d['devices']
    def remote(*args):
        return subprocess.check_output(['ssh','-o','BatchMode=yes',d['host'],shlex.join(map(str,args))],text=True).strip()
    def copy(name,to_remote):
        here=str(root/name)
        there=f"{d['host']}:{work}/{name}"
        subprocess.run(['scp','-q',*([here,there] if to_remote else [there,here])],check=True)
    if len(devices)!=cfg['feature_workers'] or len(devices)!=len(set(devices)):
        raise ValueError('device geometry differs')
    # Check the host path that will be bound to /work before uploading inputs or leasing NPUs.
    storage_check = Path('src/multimodal_jev/local_runtime_storage.py').read_text()
    subprocess.run(['ssh', '-o', 'BatchMode=yes', d['host'], shlex.join(['python3', '-', work])],
                   input=storage_check + "\nimport sys\nprint(check_paths({'NPU output': sys.argv[1]}))\n",
                   text=True, check=True)
    remote('mkdir','-p',work)
    # Only source code from the root driver's committed checkout is deployed.
    with tarfile.open(root/'source.tgz','w:gz') as tar:
        for name in ('src','tools'):
            tar.add(name,arcname=name,filter=lambda item:None if '__pycache__' in item.name else item)
    portable={k:v for k,v in cfg.items() if k not in ('deployment','output','factors','panels','full')}
    portable.update(entry=d['entry'],panel_sha=file_hash(root/'panel.json'),arrays_sha=file_hash(root/'panel.npz'))
    if cfg.get('run_mode')=='business':
        proof=json.loads((root/'prepare.json').read_bytes())
        if ((not cfg.get('screen') and proof['files']!=cfg['panel_pins']) or proof['files']!={'panel.json':portable['panel_sha'],'panel.npz':portable['arrays_sha']}
                or proof['train_manifest']!=cfg['training_view']['sha256']):
            raise ValueError('prepared and NPU inputs differ')
    active = cfg.get('run_mode') in ('active','business')
    tasks = cfg.get('fold_tasks')
    paired = 'probe_pairs' in cfg or tasks is not None
    if paired:
        if tasks is not None:
            assignments = [(task['arm'], task['fold']) for task in tasks]
            if (not active or len(tasks)*cfg.get('confirmation_shards',1)!=len(devices) or 'probe_pairs' in cfg
                    or len(set(assignments))!=len(tasks)
                    or set(assignments)!={(arm, fold) for arm in cfg['arms'] for fold in cfg['rounds']}):
                raise ValueError('each candidate and fold requires a distinct registered assignment')
        elif [a for group in cfg['probe_pairs'] for a in group if a not in cfg['arms']] or len(cfg['probe_pairs']) * 2 != len(devices) or any(len(group)!=2 for group in cfg['probe_pairs']):
            raise ValueError('invalid 2-card group binding')
        portable['features']='/verified-input'
    commit_json(root/'run.json',portable)
    for name in ('panel.json','panel.npz','run.json','source.tgz'):
        copy(name,True)
        if remote('sha256sum',work+'/'+name).split()[0]!=file_hash(root/name):
            raise ValueError('transfer changed: '+name)
    remote('mkdir','-p',work+'/code')
    remote('tar','-xzf',work+'/source.tgz','-C',work+'/code')
    def one(mode,ordinal,dev):
        name=f"{d['tag']}-{mode}-{ordinal}"
        create=['docker','create','--name',name,'--network','none','--memory',d['memory'],'--cpus',str(d['cpus']),'--shm-size',d['shm']]
        for node in [f'/dev/davinci{dev}','/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc']:
            create+=['--device',node+':'+node]
        mounts = [*d['mounts'],work+':/work',work+'/code:/code:ro']
        if paired and not active:
            mounts.append(cfg['feature_source']['remote']+':/verified-input:ro')
        for mount in mounts:
            create+=['-v',mount]
        create+=['-w','/code','-e','PYTHONPATH=/code:/code/src','-e','ASCEND_RT_VISIBLE_DEVICES=0','-e','PYTHONDONTWRITEBYTECODE=1',
                 d['image'],'python','-u','-m','tools.reports.native_boundary_worker',mode,'/work',str(ordinal),str(dev)]
        cid=remote(*create)
        print(name,cid,flush=True)
        remote('docker','start',cid)
        exitcode=remote('docker','wait',cid)
        state=remote('docker','inspect','--format','{{.Id}} {{.State.Status}} {{.State.ExitCode}}',cid)
        if state!=f'{cid} exited 0' or exitcode!='0':
            log=subprocess.run(['ssh',d['host'],shlex.join(['docker','logs','--tail','18',cid])],capture_output=True,text=True)
            raise RuntimeError(state+'\n'+log.stdout+log.stderr)
        return dict(mode=mode,ordinal=ordinal,device=dev,cid=cid,state=state)
    with ExitStack() as locks:
        for lease in sorted(d['leases']):
            fd=locks.enter_context(open(lease,'a'))
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if remote('docker','image','inspect','--format','{{.Id}}',d['image'])!=d['image']:
            raise ValueError('wrong image')
        source_receipts=[]
        if paired and not active:
            original=cfg['feature_source']
            if remote('sha256sum',original['remote']+'/panel.json').split()[0]!=portable['panel_sha']:
                raise ValueError('old extraction is for a different population')
            for lane,cid in enumerate(original['cids']):
                if remote('docker','inspect','--format','{{.Image}}',cid)!=d['image']:
                    raise ValueError('old extraction image differs')
                mounts=json.loads(remote('docker','inspect','--format','{{json .Mounts}}',cid))
                if not any(m['Source']==original['remote'] and m['Destination']=='/work' for m in mounts):
                    raise ValueError('old extraction root differs')
                code=remote('docker','wait',cid)
                if code!='0' or remote('docker','inspect','--format','{{.Id}} {{.State.Status}}',cid)!=f'{cid} exited':
                    raise RuntimeError('incomplete input producer: '+cid)
                receipt=json.loads(remote('cat',original['remote']+f'/lane-{lane}/done.json'))
                source_receipts.extend(receipt['blocks'])
            expected=list(range((len(json.loads((root/'panel.json').read_bytes())['rows'])+cfg['recordings_per_block']-1)//cfg['recordings_per_block']))
            if sorted(v['block'] for v in source_receipts)!=expected or any(v['panel']!=portable['panel_sha'] or v['max_error']>cfg['projection_parity'] for v in source_receipts):
                raise ValueError('feature coverage or native parity differs')
            commit_json(root/'features.json',dict(blocks=source_receipts,containers=original['cids']))
        status=remote('npu-smi','info')
        if any('No running processes found in NPU '+str(i)+' ' not in status for i in devices):
            raise ValueError('requested device occupied')
        with ThreadPoolExecutor(max_workers=cfg['feature_workers']) as pool:
            if 'confirmation_shards' in cfg:
                width=cfg['confirmation_shards']
                if not tasks or cfg['run_mode']!='business' or not isinstance(width,int) or width<1:
                    raise ValueError('invalid confirmation geometry')
                receipts=list(pool.map(lambda lane:one('business-train',lane,devices[lane*width]),range(len(tasks))))
                receipts+=list(pool.map(lambda args:one('business-confirm',*args),enumerate(devices)))
            else:
                receipts=list(pool.map(lambda args:one(cfg['run_mode'] if active else 'paired' if paired else 'extract',*args),enumerate(devices)))
        if not paired:
            receipts.append(one('fit',0,devices[0]))
    if paired:
        lanes = ([(i, task['arm']) for i,task in enumerate(tasks)] if tasks is not None else
                 enumerate(a for group in cfg['probe_pairs'] for a in group))
        collect_lanes(cfg, root, lanes, lambda name: copy(name, False))
    else:
        for name in ('fit.json','weights.pt','predictions.npz'):
            copy(name,False)
    return dict(containers=receipts,image=d['image'],fit=file_hash(root/'fit.json'),completed=True)


def collect_lanes(cfg, root, lanes, fetch):
    import numpy as np
    import torch
    from multimodal_jev.local_checkpoint import commit_file
    preds,weights,traces={}, {}, {}
    reports=[]
    for lane,arm in lanes:
        dest=root/f'probe-{lane}'
        dest.mkdir()
        if 'confirmation_shards' in cfg:
            from tools.reports.business_confirmation_shards import collect
            collect(cfg,root,lane,fetch)
        else:
            for name in ('fit.json','weights.pt','predictions.npz'):
                fetch(f'probe-{lane}/{name}')
        result=json.loads((dest/'fit.json').read_bytes())
        if result['predictions']!=file_hash(dest/'predictions.npz') or result['weights']!=file_hash(dest/'weights.pt') or result['peak_bytes']<=0:
            raise ValueError('invalid NPU output')
        rounds = [cfg['fold_tasks'][lane]['fold']] if cfg.get('fold_tasks') else cfg['rounds']
        if cfg.get('run_mode')=='business':
            expected={f'{arm}_{r}' for r in rounds}|{'initial'}
            native=result['paired_parity']
            if (set(native)!=expected or any(not np.isfinite(x) or x<0 or x>cfg['projection_parity'] for x in native.values())
                    or len(set(result['parity_examples']))!=2*cfg['parity_samples_per_stratum']):
                raise ValueError('missing trained forward parity or mismatched representative menu')
        keys={f'{arm}_{r}' for r in rounds}
        updates=torch.load(dest/'weights.pt',weights_only=True)
        with np.load(dest/'predictions.npz',allow_pickle=False) as values:
            if set(values)!=keys|{'baseline'} or set(updates)!=keys or set(result['trace'])!=keys:
                raise ValueError('wrong arm or fold')
            for k in values:
                if k in preds and not np.array_equal(preds[k],values[k]):
                    raise ValueError('independent duplicate prediction differs: '+k)
                preds[k]=values[k]
            for k in keys:
                if k in weights and any(not torch.equal(t,weights[k][n]) for n,t in updates[k].items()):
                    raise ValueError('replicated projection differs')
                weights[k]=updates[k]
                traces[k]=result['trace'][k]
                if len(traces[k])!=cfg['steps'] or not np.isfinite(traces[k]).all():
                    raise ValueError('incomplete fit')
        reports.append(result)
    commit_file(root/'predictions.npz',lambda f:np.savez(f,**preds))
    commit_file(root/'weights.pt',lambda f:torch.save(weights,f))
    commit_json(root/'fit.json',dict(trace=traces,predictions=file_hash(root/'predictions.npz'),weights=file_hash(root/'weights.pt'),
                replay_max=max(r['replay_max'] for r in reports),initial_head=reports[0]['initial_head'],device=reports[0]['device']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('config',type=Path)
    cli.add_argument('local',type=Path)
    cli.add_argument('phase',choices=('prepare','npu','audit'))
    args=cli.parse_args()
    cfg,_=load_config(args.config,args.local)
    if cfg.get('run_mode')=='business':
        from tools.reports.business_routing_panel import business_config
        cfg=business_config(cfg)
    handler={'prepare':prepare,'npu':execute,'audit':audit}[args.phase]
    if cfg.get('run_mode')=='active' and args.phase=='prepare':
        from tools.reports.active_edge_panel import prepare as handler
    if cfg.get('run_mode')=='business' and args.phase=='prepare':
        from tools.reports.business_routing_panel import prepare as handler
    if cfg.get('screen') and args.phase=='prepare':
        from tools.reports.four_path_screen import prepare as handler
    if cfg.get('reserve') and args.phase=='prepare':
        from tools.reports.prepare_probe_confirmation import prepare as handler
    result=handler(cfg)
    if cfg.get('screen') and args.phase=='audit':
        from tools.reports.four_path_screen import compare
        if cfg.get('screen_reference') == 'baseline':
            cfg = dict(cfg, probe_pairs=[('baseline', arm) for arm in cfg['arms']])
            result['shared_baseline'] = dict(minimum_fewer_errors=cfg['minimum_fewer_errors'])
        elif 'screen_comparisons' in cfg:
            cfg = dict(cfg, probe_pairs=cfg['screen_comparisons'])
        result['exploration']=compare(cfg,result)
        if 'confidence_observation' in cfg:
            baseline=result['results']['baseline'][0]
            result['probability_candidates']=[
                row['candidate'] for row in result['exploration']
                if row['try_three_folds'] and
                (m:=row['pooled']['metrics'])['confident_and_separated']>baseline['confident_and_separated']
                and m['confident_errors']<=baseline['confident_errors'] and m['hard_false']<=baseline['hard_false']]
        result.pop('pass_pilot')
        result['validation_candidates']=[v['candidate'] for v in result['exploration'] if v['try_three_folds']]
    commit_json(Path(cfg['output'])/(args.phase+'.json'),result)
