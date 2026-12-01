"""Audit selected already dispatched NPU lanes without allocating or restarting a device."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from tools.reports.four_path_screen import compare
from tools.reports.native_boundary_audit import audit
from tools.reports.native_boundary_driver import collect_lanes


def shared_reference(c, frozen, src):
    import numpy as np
    h = c['shared_baseline']
    old = Path(h['root'])
    # The panel binds row order, gold, menu, source policy and decision threshold.
    for name, digest in [('panel.json', frozen['panel_sha']), ('panel.npz', frozen['arrays_sha'])]:
        if file_hash(old/name) != digest or file_hash(src/name) != digest:
            raise ValueError('reference population or scoring contract differs')
    if file_hash(old/'audit.json') != h['audit_sha256']:
        raise ValueError('unrecognized historical audit')
    historical = json.loads((old/'audit.json').read_bytes())
    if historical['audited'] is not True or file_hash(old/'predictions.npz') != historical['predictions']:
        raise ValueError('unverified historical predictions')
    offset = json.loads((src/'panel.json').read_bytes())['hold_offset']
    with np.load(src/'panel.npz', allow_pickle=False) as panel, np.load(old/'predictions.npz', allow_pickle=False) as pred:
        if not np.array_equal(panel['baseline'][offset:], pred['baseline']):
            raise ValueError('reference probability matrix differs')
    return historical


def run(c, phase):
    root = Path(c['output'])
    root.mkdir(exist_ok=True, parents=True)
    src = Path(c['source_root'])
    frozen = json.loads((src/'run.json').read_bytes())
    lanes = [(i, arm) for pair in c['pairs'] for i, arm in pair]
    names = [arm for _, arm in lanes]
    pairs = [[arm for _, arm in pair] for pair in c['pairs']]
    original = [arm for group in frozen['probe_pairs'] for arm in group]
    if (len(set(names)) != len(names) or any(original[i] != arm for i, arm in lanes)
            or file_hash(src/'run.json') != c['run_sha256']):
        raise ValueError('selected lanes differ from the frozen dispatch')
    cfg = dict(frozen, output=str(root), arms={name:frozen['arms'][name] for name in names},
               probe_pairs=pairs, candidate=c['candidate'], risk_controls=c['risk_controls'],
               guard_controls=c['risk_controls'])
    if 'shared_baseline' in c:
        if names != original:
            raise ValueError('shared screen requires all dispatched candidates')
        historical = shared_reference(c, frozen, src)
    if phase == 'prepare':
        for name, key in [('panel.npz','arrays_sha'), ('panel.json','panel_sha')]:
            if file_hash(src/name) != frozen[key]:
                raise ValueError('panel differs from original run')
            os.link(src/name, root/name)
        return dict(prepared=True, lanes=lanes, source=c['run_sha256'])
    if phase == 'audit':
        result = audit(cfg)
        if 'shared_baseline' in c:
            if historical['results']['baseline'] != result['results']['baseline']:
                raise ValueError('historical operating point does not reproduce')
            result['shared_baseline'] = dict(audit_sha256=c['shared_baseline']['audit_sha256'],
                                             predictions=historical['predictions'],
                                             minimum_fewer_errors=cfg['minimum_fewer_errors'])
            cfg = dict(cfg, probe_pairs=[('baseline', name) for name in names])
        result['exploration'] = compare(cfg, result)
        result.pop('pass_pilot')
        result['validation_candidates'] = [v['candidate'] for v in result['exploration'] if v['try_three_folds']]
        return result
    d = c['deployment']
    def remote(*args):
        return subprocess.check_output(['ssh','-o','BatchMode=yes',d['host'],shlex.join(args)])
    def fetch(name):
        subprocess.run(['scp','-q',f"{d['host']}:{d['remote']}/{name}",str(root/name)],check=True)
    receipts = []
    for i, arm in lanes:
        cid = c['cids'][str(i)]
        info, = json.loads(remote('docker','inspect',cid))
        if (info['Id'] != cid or info['Image'] != d['image'] or info['Name'] != '/'+d['tag']+'-business-'+str(i)
                or not any(v['Source']==d['remote'] and v['Destination']=='/work' for v in info['Mounts'])
                or info['State']['Status'] != 'exited' or info['State']['ExitCode'] != 0):
            raise ValueError('retained container did not complete the registered lane: '+cid)
        for fold in frozen['rounds']:
            payload = json.loads(remote('cat',f"{d['remote']}/probe-{i}/{arm}_{fold}.json"))
            expected = dict(panel=frozen['arrays_sha'], metadata=frozen['panel_sha'], arm=arm,
                            run=c['run_sha256'], source=file_hash(src/'source.tgz'))
            if payload['binding'] != expected:
                raise ValueError('checkpoint was produced by another dispatch')
        receipts.append(dict(arm=arm, cid=cid, exit_code=0))
    collect_lanes(cfg, root, lanes, fetch)
    return dict(completed=True, containers=receipts, fit=file_hash(root/'fit.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config','local'):
        parser.add_argument(key,type=Path)
    parser.add_argument('phase',choices=('prepare','npu','audit'))
    args=parser.parse_args()
    cfg,_=load_config(args.config,args.local)
    commit_json(Path(cfg['output'])/(args.phase+'.json'),run(cfg,args.phase))
