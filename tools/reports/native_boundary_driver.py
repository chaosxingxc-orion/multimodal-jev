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
    remote('mkdir','-p',work)
    # Only source code from the root driver's committed checkout is deployed.
    with tarfile.open(root/'source.tgz','w:gz') as tar:
        for name in ('src','tools'):
            tar.add(name,arcname=name,filter=lambda item:None if '__pycache__' in item.name else item)
    portable={k:v for k,v in cfg.items() if k not in ('deployment','output','factors','panels','full')}
    portable.update(entry=d['entry'],panel_sha=file_hash(root/'panel.json'),arrays_sha=file_hash(root/'panel.npz'))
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
        for mount in [*d['mounts'],work+':/work',work+'/code:/code:ro']:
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
        status=remote('npu-smi','info')
        if any('No running processes found in NPU '+str(i)+' ' not in status for i in devices):
            raise ValueError('requested device occupied')
        with ThreadPoolExecutor(max_workers=cfg['feature_workers']) as pool:
            receipts=list(pool.map(lambda args:one('extract',*args),enumerate(devices)))
        receipts.append(one('fit',0,devices[0]))
    for name in ('fit.json','weights.pt','predictions.npz'):
        copy(name,False)
    return dict(containers=receipts,image=d['image'],fit=file_hash(root/'fit.json'),completed=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('config',type=Path)
    cli.add_argument('local',type=Path)
    cli.add_argument('phase',choices=('prepare','npu','audit'))
    args=cli.parse_args()
    cfg,_=load_config(args.config,args.local)
    handler={'prepare':prepare,'npu':execute,'audit':audit}[args.phase]
    result=handler(cfg)
    commit_json(Path(cfg['output'])/(args.phase+'.json'),result)
