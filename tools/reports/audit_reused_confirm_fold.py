"""Independently collect the finished, previously fitted endpoints on the reserved confirmation fold."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory

import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_config import load_config
from tools.reports.business_routing_panel import business_config
from tools.reports.native_boundary_driver import collect_lanes
from tools.reports.native_boundary_audit import audit


def collect(cfg, source, stage_log, dest):
    run_root = Path(cfg['output'])
    read = lambda path: json.loads(path.read_bytes())
    run = read(run_root/'run.json')
    deploy = cfg['deployment']
    def remote(*args):
        return subprocess.check_output(['ssh','-o','BatchMode=yes',deploy['host'],shlex.join(args)],text=True)
    def fetch(name):
        subprocess.run(['scp','-q',f"{deploy['host']}:{deploy['remote']}/{name}",str(dest/name)],check=True)
    if run['fold_tasks'] != cfg['fold_tasks'] or run['arms'] != cfg['arms']:
        raise ValueError('incompatible dispatched objectives')
    for name,key in [('panel.json','panel_sha'),('panel.npz','arrays_sha')]:
        if cfg['panel_pins'][name] != file_hash(run_root/name) or run[key]!=cfg['panel_pins'][name]:
            raise ValueError('different reserved confirmation roster')
        os.link(run_root/name,dest/name)
    tasks = [(i,t) for i,t in enumerate(run['fold_tasks']) if 'reuse' in t]
    folds = {t['fold'] for _,t in tasks}
    if len(folds)!=1 or len(tasks)!=len(run['arms']) or {t['arm'] for _,t in tasks}!=set(run['arms']):
        raise ValueError('expected all reused endpoints of a single fold')
    fold,=folds
    bindings = {}
    for lane,t in tasks:
        name=f"{deploy['tag']}-business-{lane}"
        cid, = re.findall(r'^'+re.escape(name)+r' ([0-9a-f]{64})$',stage_log.read_text(),re.M)
        info, = json.loads(remote('docker','inspect',cid))
        if (info['Id']!=cid or info['Name']!='/'+name or info['Image']!=deploy['image']
                or info['State']['Status']!='exited' or info['State']['ExitCode']!=0
                or not any(m['Source']==deploy['remote'] and m['Destination']=='/work' for m in info['Mounts'])):
            raise ValueError('incorrect or unfinished lane')
        bindings[t['arm']]=cid
    collect_lanes(dict(cfg,rounds=[fold]),dest,[(i,t['arm']) for i,t in tasks],fetch)
    for lane,t in tasks:
        arm=t['arm']; key=f'{arm}_{fold}'; old=source/Path(t['reuse']['path']).name
        if file_hash(old/'weights.pt')!=t['reuse']['weights'] or file_hash(old/'fit.json')!=t['reuse']['fit']:
            raise ValueError('different historical endpoint')
        src=torch.load(old/'weights.pt',weights_only=True)[key]
        dst=torch.load(dest/f'probe-{lane}'/'weights.pt',weights_only=True)[key]
        if src.keys()!=dst.keys() or not all(torch.equal(v,dst[k]) for k,v in src.items()):
            raise ValueError('first fold not the original fitted weights')
        rec=json.loads(remote('cat',deploy['remote']+f'/probe-{lane}/{key}.json'))
        if rec['restored']!=t['reuse'] or rec['binding']!=dict(panel=run['arrays_sha'],metadata=run['panel_sha'],
                arm=arm,run=file_hash(run_root/'run.json'),source=file_hash(run_root/'source.tgz')):
            raise ValueError('inference receipt changed')
    report=audit(dict(cfg,rounds=[fold],output=str(dest)))
    return dict(scope='reused fold only; full three-fold audit remains authoritative', fold=fold, containers=bindings,
                panel_sha256=run['arrays_sha'], prediction_sha256=report['predictions'],
                panels={k:{key:v[key] for key in ('n','groups','pass_pilot','risk_gates','guards','results','comparisons')}
                        for k,v in [('all',report),*report['strata'].items()]})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('config','local','source','stage_log','scratch'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    cfg=business_config(load_config(a.config,a.local)[0])
    with TemporaryDirectory(dir=a.scratch) as scratch:
        print(json.dumps(collect(cfg,a.source,a.stage_log,Path(scratch)),indent=2,allow_nan=False))
