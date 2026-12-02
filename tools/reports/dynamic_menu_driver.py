"""Registered two-host factorial: four-device training and complete held-out scoring per strategy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tarfile

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from tools.reports.transfer_probe_observation import historical, transfer_plan, measure, audit, read
from tools.reports.audit_transfer_reversals import read_endpoints


def prepare(c):
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    if sorted(a for h in c['hosts'] for a in h['arms'])!=sorted(c['arms']):raise ValueError('incorrect assignment')
    if len({h['train']['host'] for h in c['hosts']})!=len(c['hosts']):raise ValueError('duplicate host')
    for h in c['hosts']:
        devices=h['train']['devices']
        if len(set(devices))!=len(devices) or len(devices)!=c['width']*len(h['arms']) or devices!=h['eval']['devices']:raise ValueError('device geometry')
    if 'formal' in c:
        from tools.reports.full_menu_panel import prepare_full
        pins=prepare_full(c,root)
    else:
        pins=c['panel_pins']
        for name,pin in c['panel_pins'].items():
            p=Path(c['panel'])/name
            if file_hash(p)!=pin:raise ValueError('unverified source population')
            shutil.copyfile(p,root/name)
    control={k:v for k,v in c.items() if k not in ('hosts','output','panel','archive_local','resources','archive_config')}
    if 'boundary_policy' in c:
        spec=c['boundary_policy']; bank=Path(spec['bank_path'])
        if file_hash(bank)!=spec['bank_sha256']:raise ValueError('boundary bank changed')
        control['boundary_policy']=dict(spec,bank=read(bank))
    control.update(panel_sha=pins['panel.json'],arrays_sha=pins['panel.npz'])
    commit_json(root/'config.json',control)
    with tarfile.open(root/'source.tgz','w:gz') as tar:
        for k in ('src','tools'):tar.add(k,arcname=k,filter=lambda x:None if '__pycache__' in x.name else x)
    return dict(prepared=True,config=file_hash(root/'config.json'),source=file_hash(root/'source.tgz'))


def remote(d,*args):
    return subprocess.check_output(['ssh','-o','BatchMode=yes',d['host'],shlex.join(map(str,args))],text=True).strip()


def train_host(c,h,finite=False):
    root=Path(c['output']);d=h['train'];work=d['remote']+('-finite' if finite else '')
    prep=read(root/'prepare.json')
    remote(d,'mkdir','-p',work+'/code')
    for name in ('config.json','panel.npz','panel.json','source.tgz'):
        p=root/name; subprocess.run(['scp','-q',str(p),d['host']+':'+work+'/'],check=True)
        if remote(d,'sha256sum',work+'/'+name).split()[0]!=file_hash(p):raise ValueError('staging mismatch')
    remote(d,'tar','-xzf',work+'/source.tgz','-C',work+'/code')
    def one(entry):
        i,arm=entry;w=c['width'];devs=d['devices'][i*w:(i+1)*w]
        cmd=['docker','create','--name',d['tag']+'-'+arm+('-finite' if finite else ''),'--network','none','--memory',d['memory'],'--cpus',d['cpus'],'--shm-size',d['shm']]
        for node in [*(f'/dev/davinci{dev}' for dev in devs),'/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc']:cmd+=['--device',node+':'+node]
        for mount in [*d['mounts'],work+':/work',work+'/code:/code:ro']:cmd+=['-v',mount]
        cmd+=['-w','/code','-e','PYTHONPATH=/code:/code/src','-e','PYTHONDONTWRITEBYTECODE=1','-e','GLOO_SOCKET_IFNAME=lo',
              d['image'],'python','-u','-m','torch.distributed.run','--master-addr','127.0.0.1','--nproc-per-node',str(w),'--module','tools.reports.dynamic_menu_worker',arm]
        if finite:cmd.append('--finite')
        cid=remote(d,*cmd);remote(d,'docker','start',cid);print(arm,cid,flush=True)
        wait=remote(d,'docker','wait',cid)
        if wait!='0' or remote(d,'docker','inspect','--format','{{.State.Status}} {{.State.ExitCode}} {{.Image}}',cid)!='exited 0 '+d['image']:
            raise RuntimeError(arm+' '+remote(d,'docker','logs','--tail','15',cid))
        if finite:
            from multimodal_jev.bucket_menu_training import check_epoch
            sub=root/(arm+'-finite');sub.mkdir()
            receipt=sub/'finite.json'
            subprocess.run(['scp','-q',d['host']+':'+work+'/'+sub.name+'/finite.json',str(receipt)],check=True)
            result=read(receipt)
            if (result['config']!=prep['config'] or result['source']!=prep['source'] or result['world']!=w
                    or len(result['trace'])!=c['bucket_training']['finite_updates']
                    or not all(np.isfinite(row['loss']) and np.isfinite(row['norm']) and
                               -c['projection_parity']<=row['kl']<=c['max_step_kl'] for row in result['trace'])):
                raise ValueError('invalid finite bucket training')
            check_epoch(result['trace'],read(root/'panel.json')['hold_offset'],w,c['bucket_training']['design'],
                        finite=True, credit='business_credit' in c['reward'])
            return dict(arm=arm,cid=cid,receipt=file_hash(receipt))
        sub=root/arm;sub.mkdir()
        for name in ('fit.json','weights.pt'):
            subprocess.run(['scp','-q',d['host']+':'+work+'/'+arm+'/'+name,str(sub)],check=True)
        fit=read(sub/'fit.json')
        if 'bucket_training' in c:
            from multimodal_jev.bucket_menu_training import check_epoch
            check_epoch(fit['trace'],read(root/'panel.json')['hold_offset'],w,c['bucket_training']['design'],
                        credit='business_credit' in c['reward'])
            steps=len(fit['trace'])
        else:steps=c['steps']
        if (fit['source']!=prep['source'] or fit['config']!=prep['config'] or fit['weights']!=file_hash(sub/'weights.pt') or
            len(fit['trace'])!=steps or len({x['rank'] for x in fit['ranks']})!=w or fit['final']['updates']!=steps+1 or
            fit['initial']['distribution_sha256']==fit['final']['distribution_sha256']):raise ValueError('invalid trained endpoint')
        return dict(arm=arm,cid=cid,devices=devs,weights=fit['weights'])
    with ExitStack() as locks:
        for lease in sorted(d['leases']):fcntl.flock(locks.enter_context(open(lease,'a')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if remote(d,'docker','image','inspect','--format','{{.Id}}',d['image'])!=d['image']:raise ValueError('image mismatch')
        status=remote(d,'npu-smi','info')
        if any(f'No running processes found in NPU {dev} ' not in status for dev in d['devices']):raise ValueError('device already in use')
        with ThreadPoolExecutor(max_workers=len(h['arms'])) as pool:return list(pool.map(one,enumerate(h['arms'])))


def eval_host(c,h):
    root=Path(c['output']);sub=root/h['tag'];sub.mkdir()
    ec=dict(c,source=str(sub),output=str(sub),deployment=h['eval'])
    src=file_hash(root/'train.json')
    plan=dict(arms={},statistics=c['statistics'],panels={},shards_per_endpoint=c['width'])
    for i,arm in enumerate(h['arms']):
        p=root/arm/'weights.pt'
        if file_hash(p)!=read(root/arm/'fit.json')['weights']:raise ValueError('weights differ')
        dest=sub/f'probe-{i}';dest.mkdir();(dest/'weights.pt').hardlink_to(p)
        plan['arms'][arm]=dict(key=arm,lane=i,sha256=file_hash(p),layer_count=c['layer_count'])
    commit_json(sub/'prepare.json',transfer_plan(ec,historical(ec),plan,src))
    commit_json(sub/'npu.json',measure(ec))
    return audit(ec)


def run(c,phase):
    if phase=='prepare':return prepare(c)
    with ThreadPoolExecutor(max_workers=len(c['hosts'])) as pool:
        if phase=='finite':
            return dict(admitted=True,hosts=list(pool.map(lambda h:train_host(c,h,True),c['hosts'])),
                        prepare=file_hash(Path(c['output'])/'prepare.json'))
        if phase=='train':
            if 'bucket_training' in c:
                root=Path(c['output'])
                admission=read(root/'finite.json')
                if not admission['admitted'] or admission['prepare']!=file_hash(root/'prepare.json'):
                    raise ValueError('missing finite admission for this candidate')
            hosts=list(pool.map(lambda h:train_host(c,h),c['hosts']))
            root=Path(c['output'])
            with np.load(root/'panel.npz',allow_pickle=False) as f:
                n=read(root/'panel.json')['hold_offset']
                ix=np.sort(np.random.default_rng(c['validation_seed']).choice(np.arange(n,len(f['gold'])),size=c['validation_queries'],replace=False))
                y=f['gold'][ix];base=f['baseline'][ix]
            def metrics(p):
                if p.shape!=base.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):raise ValueError('invalid source probabilities')
                hit=p.argmax(1)==y;prior=base.argmax(1)==y
                return dict(correct=int(hit.sum()),fixed=int((hit&~prior).sum()),lost=int((prior&~hit).sum()),**select_metrics(p,y,c['reward']))
            source={'baseline':metrics(base)}
            for arm in c['arms']:
                val=read(root/arm/'fit.json')['validation']
                if val['indices']!=ix.tolist():raise ValueError('validation roster differs')
                source[arm]=metrics(np.asarray(val['prob']))
            b=source['baseline']
            recommended=[a for a in c['arms'] if source[a]['correct']>=b['correct'] and source[a]['both_bounds']>b['both_bounds'] and source[a]['same_label_pair_mse']<=b['same_label_pair_mse']]
            return dict(completed=True,hosts=hosts,source_validation=source,source_candidates=recommended)
        results=list(pool.map(lambda h:eval_host(c,h),c['hosts']))
    panels={}; arch=historical(c)
    for spec in arch['panels']:
        ds=spec['dataset'];_,_,_,y,_,_=read_endpoints(arch,spec)
        combined={}
        for h,result in zip(c['hosts'],results,strict=True):
            if not result['audited']:raise ValueError('missing audited transfer result')
            for arm,val in result['panels'][ds].items():
                if arm=='baseline':
                    if arm in combined and combined[arm]!=val:raise ValueError('reference differs')
                elif arm not in h['arms'] or arm in combined:raise ValueError('unexpected endpoint')
                combined[arm]=val
            for arm in h['arms']:
                p=np.array(read(Path(c['output'])/h['tag']/(arm+'.json'))['panels'][ds]['prob'])
                combined[arm].update(select_metrics(p,y,c['reward'],ds!='MMSU_polysemy'))
        _,_,_,_,(base,_),_=read_endpoints(arch,spec)
        combined['baseline'].update(select_metrics(base,y,c['reward'],ds!='MMSU_polysemy'))
        panels[ds]=combined
    return dict(audited=True,panels=panels)


def select_metrics(p,y,r,semantic=True):
    v=p[np.arange(len(y)),y];wrong=np.where(np.arange(p.shape[1])==y[:,None],-1,p).max(1)
    # All distinct positive pairs, fixed rule, equal weight per supported class.
    mse=[2*len(g)/(len(g)-1)*np.var(g) for j in np.unique(y) if len(g:=v[y==j])>1]
    return dict(true_above=int((v>r['positive_floor']).sum()),wrong_below=int((wrong<r['negative_cap']).sum()),
                both_bounds=int(((v>r['positive_floor'])&(wrong<r['negative_cap'])).sum()),**({'same_label_pair_mse':float(np.mean(mse))} if semantic and mse else {}))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    for key in ('config','local','phase'):cli.add_argument(key)
    a=cli.parse_args();c,_=load_config(a.config,a.local)
    commit_json(Path(c['output'])/(a.phase+'.json'),run(c,a.phase))
