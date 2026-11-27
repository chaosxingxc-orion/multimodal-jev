"""Collect only the frozen finite membership readout; run the independent CPU reconstruction."""
import argparse
import io
import json
from pathlib import Path
import shlex
import subprocess
import tarfile

import torch
from multimodal_jev.baseline import file_hash
from tools.reports.review_membership_signal import review


def collect(pool, root, dst):
    ops=root/'ops-admission'
    read=lambda p:json.loads(p.read_bytes())
    deployment=read(root/'package/admission-local.json')['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
    terminal=read(ops/'terminal.json');receipt=read(ops/'finite-collected.json')
    if (terminal['exit_code']!=0 or terminal['status']!='declared_stages_finished' or
            receipt['window']!='finite' or not receipt['passed'] or
            any(job['name']=='tpo' for chain in deployment['chains'] for group in chain for job in group)):
        raise ValueError('requires independent terminal finite admission')
    names=['result.json','policy/MANIFEST.json']+[f'update-{i:04d}.json' for i in range(1,receipt['updates']+1)]
    names += [f'rank-{i}/membership-readout.json' for i in range(receipt['binding']['world_size'])]
    host=deployment['host']
    # Use the native launcher's bound host; the same account can also be aliased by the caller's SSH config.
    launch=read(ops/'finite-launch.json')
    if launch['remote_root']!=deployment['remote_root']:
        raise ValueError('launch root differs')
    cmd=shlex.join(['tar','-C',launch['remote_root']+'/finite','-cf','-',*names])
    raw=subprocess.check_output(['ssh','-o','BatchMode=yes',host,cmd])
    dst.mkdir(parents=True,exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        if sorted(t.getnames())!=sorted(names) or any(not v.isfile() for v in t):
            raise ValueError('unexpected files in finite readout')
        for name in names:
            data=t.extractfile(name).read();p=dst/name
            if p.exists() and p.read_bytes()!=data:raise ValueError('existing readout differs')
            p.parent.mkdir(parents=True,exist_ok=True)
            if not p.exists():p.write_bytes(data)
    report=review(pool,root,dst)
    report['rank_files']={v:file_hash(dst/v) for v in names}
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('pool','archive','readout'):p.add_argument(k,type=Path)
    p.add_argument('--threads',required=True,type=int)
    a=p.parse_args();torch.set_num_threads(a.threads)
    print(json.dumps(collect(a.pool,a.archive,a.readout),indent=2,allow_nan=False))
