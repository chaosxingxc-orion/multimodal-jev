"""Run the paired-objective bucket grid on one authorized host, using its pinned training image."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

from tools.reports.prepare_paired_pool import prepare_pool
from tools.reports.build_stage2_contract_select import load, pinned


def launch(root, bindings, source, design_path, macros, out, tag):
    if not tag.replace('-','').isalnum(): raise ValueError('invalid release tag')
    out.mkdir(parents=True,exist_ok=False)
    design=load(design_path)
    ready=load(source/'prepare.json')
    dual = design.get('recording_topk', {}).get('mode') == 'global_actor_dual'
    names = ['pairs.json','layout.json','support.json','rules.json']
    names += ['menu-order.json'] if dual else ['prior.npz']
    from multimodal_jev.baseline import file_hash
    for name in names:
        if file_hash(source/name) != ready['pins'][name]:
            raise ValueError('probe input changed: '+name)
        (out/name).symlink_to((source/name).resolve())
    if not dual:
        m=load(macros)['macros']
        model_root=Path(m['JEV216_SMALL_ROOT'])
        spec=dict(view=model_root/'stage2-view',text_examples=model_root/'package/entry/sampled-bank.json',
                  sources=dict(synthetic=m['CARD_TPO_SYNTHETIC']))
        prepare_pool(out,design,spec)
        names.extend(['paired-pool.json','paired-design.json'])
    elif (ready['pins']['layout.json'] != design['bucket_training']['layout_sha256'] or
          ready['pins']['support.json'] != design['sampling']['support_sha256']):
        raise ValueError('probe TRAIN bindings differ from trainer')
    (out/'design.json').write_text(json.dumps(design))
    launches = ([load(p) for p in sorted(root.glob('node-*/ops/train-launch.json'))]
                if root.is_dir() else [load(root)])
    geos = {v['host']:v for v in load(bindings).values()}
    files=subprocess.check_output(['git','ls-files','-co','--exclude-standard','--','src','tools'],text=True).splitlines()
    with tarfile.open(out/'worker.tgz','w:gz',dereference=True) as t:
        for f in files:
            if Path(f).is_file(): t.add(f,arcname=f)
        for f in [*names, 'design.json']:
            t.add(out/f,arcname='data/'+f)
    def ssh(host,*args):
        return subprocess.check_output(['ssh','-o','BatchMode=yes',host,shlex.join(args)],text=True)
    def stage(node):
        old=node['argv'];host=node['host'];dst=str(Path(node['remote_root']).parent/tag)
        img=next(x for x in old if x.startswith('sha256:'))
        devices=[s for s in old if s.startswith('/dev/davinci') and ':' in s and 'manager' not in s]
        ssh(host,'mkdir',dst)
        subprocess.run(['scp','-q',str(out/'worker.tgz'),host+':'+dst+'/'],check=True)
        ssh(host,'tar','-xzf',dst+'/worker.tgz','-C',dst)
        if ssh(host,'docker','image','inspect','--format','{{.Id}}',img).strip()!=img:
            raise ValueError('image changed on '+host)
        return host,dst,img,old,devices
    with ThreadPoolExecutor(len(launches)) as staging:
        hosts=list(staging.map(stage,launches))
    lanes=[(h,slot) for h in hosts for slot in range(len(h[-1]))]
    count=sum(map(len,design['microbatch_probe']['probe_candidates']))
    if count!=len(lanes): raise ValueError('probe grid must cover leased devices')
    def run(i):
        (host,dst,img,old,devices),slot=lanes[i]
        dest=dst+f'/lane-{i}'
        (out/f'binding-{i}.json').write_text(json.dumps(dict(host=host, device=devices[slot], image=img)))
        ssh(host,'mkdir','-p',dest+'/out',dest+'/tmp')
        cmd=['docker','run','--pull=never','--network=none','--name',tag+'-'+str(i),
             '--cpus',str(int(old[old.index('--cpus')+1])//len(devices)),
             '--memory',old[old.index('--memory')+1],'--shm-size',old[old.index('--shm-size')+1]]
        for d in [devices[slot],*[x for x in old if x.split(':')[0] in ('/dev/davinci_manager','/dev/devmm_svm','/dev/hisi_hdc')]]:
            cmd+=['--device',d]
        binds=[x for j,x in enumerate(old) if j and old[j-1]=='-v' and x.endswith(':ro')]
        for bind in [*binds,dst+':/probe:ro',dest+'/out:/out',dest+'/tmp:/jev-tmp']: cmd+=['-v',bind]
        for j,x in enumerate(old):
            if j and old[j-1]=='-e' and not x.startswith(('PYTHONPATH=','JEV_STAGE1_')): cmd+=['-e',x]
        cmd+=['-w','/probe','-e','PYTHONPATH=/probe:/probe/src:/probe/tools/jev','--entrypoint',
              old[old.index('--entrypoint')+1],img,'python','-B','-u','-m',('tools.reports.probe_harness_buckets' if dual else 'tools.reports.probe_paired_contract'),
              '/probe/data','/jev-entry','/out',str(i)]
        with (out/f'lane-{i}.log').open('w') as log:
            proc=subprocess.run(['ssh','-o','BatchMode=yes',host,shlex.join(cmd)],stdout=log,stderr=subprocess.STDOUT)
        state=json.loads(ssh(host,'docker','inspect','--format','{{json .State}}',tag+'-'+str(i)))
        if state['Running'] or state['ExitCode']!=proc.returncode: raise ValueError('unconfirmed container exit')
        (out/f'state-{i}.json').write_text(json.dumps(state))
        if proc.returncode==0:
            subprocess.run(['scp','-q',host+':'+dest+'/out/result.json',str(out/f'result-{i}.json')],check=True)
        print('lane',i,'exit',proc.returncode,flush=True)
        return proc.returncode
    with ExitStack() as leases:
        for path in sorted({lock for h, *_ in hosts for lock in geos[h]['leases']}):
            fcntl.flock(leases.enter_context(open(path,'a')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        for host,_,_,_,devices in hosts:
            status=ssh(host,'npu-smi','info')
            if any('No running processes found in NPU '+dev.split(':')[0].split('davinci')[-1]+' ' not in status for dev in devices):
                raise ValueError('target devices busy on '+host)
        with ThreadPoolExecutor(count) as pool: codes=list(pool.map(run,range(count)))
    if any(codes): raise RuntimeError(f'probe exits {codes}')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('root','bindings','source','design_path','macros','out'): ap.add_argument(k,type=Path)
    ap.add_argument('tag')
    launch(**vars(ap.parse_args()))
