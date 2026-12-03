"""Dispatch one independent bucket/microbatch experiment per device on the admitted hosts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

REPO = Path(__file__).resolve().parents[2]


def read(p):
    return json.loads(p.read_bytes())


def put(p, obj):
    p.write_text(json.dumps(obj, indent=2)+'\n')


def run(cluster, bindings, design, layout, pairs, output, tag):
    if not tag.replace('-', '').isalnum():
        raise ValueError('invalid operation name')
    nodes = [read(f) for f in sorted(cluster.glob('node-*/ops/train-launch.json'))]
    hosts = {v['host']:v for v in read(bindings).values()}
    measured = read(design)['microbatch_probe']
    widths = measured['micro_candidates']
    buckets = len(read(layout)['counts'])
    grid = [(b,m) for i,m in enumerate(widths) for b in range(buckets)]
    if len(grid) != len(set(grid)) or len(grid) != sum(n['argv'].count('--device')-3 for n in nodes):
        raise ValueError('need one distinct probe per physical card')
    output.mkdir(parents=True)
    # Seal the full current runtime. Overlaying new modules on an older manifest
    # can silently omit transitive imports even when the worker itself is present.
    files = subprocess.check_output(['git','ls-files','-co','--exclude-standard','--','src','tools'],cwd=REPO,text=True).splitlines()
    with tarfile.open(output/'worker.tgz','w:gz') as t:
        for rel in files:
            t.add(REPO/rel,arcname='source/'+rel)
        t.add(layout,arcname='layout.json')
        t.add(pairs,arcname='pairs.json')
        t.add(pairs.with_name('support.json'),arcname='support.json')
    digest = hashlib.sha256(layout.read_bytes()).hexdigest()

    def dispatch(node_idx, n):
        host, old = n['host'], n['argv']
        remote_root = str(Path(n['remote_root']).parent/tag)
        def ssh(*cmd):
            return subprocess.check_output(['ssh','-o','BatchMode=yes',host,shlex.join(cmd)],text=True).strip()
        devices = [s for s in old if s.startswith('/dev/davinci') and ':' in s and 'manager' not in s]
        status = ssh('npu-smi','info')
        if any(f'No running processes found in NPU {i} ' not in status for i in range(len(devices))):
            raise ValueError('busy NPU on '+host)
        binds = [s for i,s in enumerate(old) if i and old[i-1]=='-v' and s.endswith(':ro')]
        mounts = {s.split(':')[1]:s.split(':')[0] for s in binds}
        image = next(s for s in old if s.startswith('sha256:'))
        if ssh('docker','image','inspect','--format','{{.Id}}',image) != image:
            raise ValueError('fixed image mismatch')
        for mount in mounts.values():
            ssh('test','-d',mount)
        dest = output/f'node-{node_idx}'
        dest.mkdir()
        cmds = ['set -eu','cd '+shlex.quote(remote_root), 'tar -xzf worker.tgz',
               'tar -xf tasks.tar']
        specs=[]
        for i, dev in enumerate(devices):
            b,m = grid[node_idx*len(devices)+i]
            k = f'lane-{i}'
            d = dest/k
            d.mkdir()
            task = {p:measured[p] for p in ('seed','warmup_updates','measured_anchors_per_bucket',
                                             'activation_checkpointing','parity_atol','lr_scale')}
            task.update(bucket=b,micro=m,layout_sha256=digest,objective_weights=read(design)['select']['weights'],
                        negative_loss=read(design)['select']['negative_loss'],
                        **{k:read(design)['sampling'][k] for k in ('support_sha256','context_limit')})
            put(d/'task.json',task)
            cmds += [f'mkdir -p {k}/out {k}/tmp']
            cmd = ['docker','create','--pull=never','--network=none','--name',tag+'-'+k,
                   '--cpus',str(int(old[old.index('--cpus')+1])//len(devices)),
                   '--memory',old[old.index('--memory')+1],'--shm-size',old[old.index('--shm-size')+1]]
            for device in [dev,*[s for s in old if s in ('/dev/davinci_manager:/dev/davinci_manager','/dev/devmm_svm:/dev/devmm_svm','/dev/hisi_hdc:/dev/hisi_hdc')]]:
                cmd+=['--device',device]
            for bind in binds+[f'{remote_root}:/probe:ro',f'{remote_root}/{k}/out:/result',f'{remote_root}/{k}/tmp:/jev-tmp']:
                cmd+=['-v',bind]
            for j,s in enumerate(old):
                if j and old[j-1]=='-e' and not s.startswith(('PYTHONPATH=','JEV_STAGE1_')):
                    cmd+=['-e',s]
            cmd+=['-w','/probe/source','-e','PYTHONPATH=/probe/source:/probe/source/src:/probe/source/tools/jev',
                  '--entrypoint',old[old.index('--entrypoint')+1],image,'python','-u','-m','tools.reports.contract_select_worker',
                  '/probe/'+k+'/task.json','/jev-entry','/probe','/result']
            cmds += [shlex.join(cmd)+f' > {k}/cid']
            specs.append(k)
        for k in specs:
            cmds += [f'(cid=$(cat {k}/cid); docker start "$cid" > /dev/null && docker wait "$cid" > {k}/exit; docker inspect -f \'{{{{json .State}}}}\' "$cid" > {k}/state.json; docker logs "$cid" > {k}/worker.log 2>&1) &']
        cmds += ['wait','tar -czf evidence.tgz lane-*/out lane-*/cid lane-*/exit lane-*/state.json lane-*/worker.log']
        (dest/'run.sh').write_text('\n'.join(cmds)+'\n')
        with tarfile.open(dest/'tasks.tar','w') as t:
            for k in specs:t.add(dest/k/'task.json',arcname=k+'/task.json')
        ssh('mkdir',remote_root)
        subprocess.run(['scp','-q',str(output/'worker.tgz'),str(dest/'run.sh'),str(dest/'tasks.tar'),host+':'+remote_root+'/'],check=True)
        put(dest/'assignment.json',dict(host=host,remote=remote_root,devices=devices,image=image))
        ssh('bash',remote_root+'/run.sh')
        subprocess.run(['scp','-q',host+':'+remote_root+'/evidence.tgz',str(dest)],check=True)
        with tarfile.open(dest/'evidence.tgz') as t:t.extractall(dest,filter='data')
        for k in specs:
            state = read(dest/k/'state.json')
            if state['Running'] or state['ExitCode'] != int((dest/k/'exit').read_text()):
                raise ValueError('unverified terminal state')
        print(host,'collected',flush=True)
    with ExitStack() as leases:
        for path in sorted({p for n in nodes for p in hosts[n['host']]['leases']}):
            fcntl.flock(leases.enter_context(open(path,'a')),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=len(nodes)) as pool:
            list(pool.map(dispatch,range(len(nodes)),nodes))


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('cluster','bindings','design','layout','pairs','output'):
        ap.add_argument(key,type=Path)
    ap.add_argument('tag')
    run(**vars(ap.parse_args()))
