"""Replay only finite DP windows against the original sealed actor package."""
from hashlib import sha256
import io
import json
from math import gcd
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

from multimodal_jev.baseline import file_hash
from multimodal_jev.card_tpo_schedule import check_batches, geometry
from multimodal_jev.local_checkpoint import commit_json
from tools.reports.native_seal_operations import run


def read(path):
    return json.loads(path.read_bytes())


def replay_plan(plan, widths, indices):
    if len(indices) != 2 or len(set(indices)) != 2 or any(type(i) != int or not 0 <= i < len(plan['updates']) for i in indices):
        raise ValueError('two distinct real optimizer updates required')
    for row, width in zip(plan['design']['buckets'], widths, strict=True):
        row['microbatch_per_rank'] = width
    geometry(plan['design'])
    for row in plan['updates']:
        row['microbatch'] = gcd(widths[row['bucket']], row['local_batch'])
    check_batches(plan['updates'], plan['lengths'], plan['design'], plan['world'], plan['epochs'])
    plan['finite'] = indices
    return plan


def execute(c):
    base = Path(c['package'])
    parent = read(base/'operations-local.json')['macros']['NATIVE_SEAL_OPERATIONS_CONFIG']
    origin = Path(parent['operations'])
    proof = read(origin/'finite-collected.json')
    if (proof['passed'] is not True or not proof['window'] == 'finite' or
            c['baseline_optimizer_sha'] != proof['binding']['optimizer_sha'] or
            c['baseline_optimizer_sha'] != parent['entry_pins']['optimizer-buckets.json'] or
            file_hash(parent['archive']) != parent['entry_archive_sha256']):
        raise ValueError('unverified source package')
    entry = base/'entry'
    for name, digest in parent['entry_pins'].items():
        if file_hash(entry/name) != digest:
            raise ValueError('entry differs from source release: '+name)
    groups = parent['chains'][0][:-1]
    jobs = [job['name'] for group in groups for job in group]
    if len(parent['chains']) != 1 or jobs[-1] != 'finite' or not all(n.startswith('infer-') for n in jobs[:-1]):
        raise ValueError('only parity and finite training allowed')
    out = Path(c['output'])
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for case in c['cases']:
        if not re.fullmatch('[a-z0-9-]+', case['name']):
            raise ValueError('invalid case name')
        tag = parent['tag']+'-probe-'+case['name']
        dst = out/case['name']
        if (dst/'result.json').exists():
            prior = read(dst/'result.json')
            receipt = dst/'ops/finite-collected.json'
            if (prior['case'] != case or prior['outcome'] != 'passed' or file_hash(receipt) != prior['receipt_sha']
                    or read(receipt)['binding']['target_sha'] != proof['binding']['target_sha']
                    or read(receipt)['binding']['source'] != proof['binding']['source']
                    or read(dst/'ops/terminal.json').get('exit_code') != 0):
                raise ValueError('previous case is not a verified successful run')
            results.append(prior)
            continue
        dst.mkdir()
        plan = replay_plan(read(entry/'optimizer-buckets.json'), case['widths'], case['indices'])
        changes = {}
        def encode(name, data):
            changes[name] = (json.dumps(data, separators=(',', ':'))+'\n').encode()
            return sha256(changes[name]).hexdigest()
        source = proof['binding']['source']
        timing = c.get('timing')
        if timing:
            plan['timed_window_steps'] = timing['steps']
            files = read(entry/'source/FILES.json')
            for path in timing['files']:
                if Path(path).is_absolute() or '..' in Path(path).parts:
                    raise ValueError('invalid profiling source')
                raw = subprocess.check_output(['git','show','HEAD:'+path])
                files[path] = sha256(raw).hexdigest()
                changes['source/'+path] = raw
            source = encode('source/FILES.json', files)
        opt_sha = encode('optimizer-buckets.json', plan)
        for job in jobs:
            name = job+'.json'
            cfg = read(entry/name)
            cfg['macros']['NATIVE_SEAL_CONTAINER_CONFIG']['training']['optimizer_sha'] = opt_sha
            cfg['macros']['NATIVE_SEAL_CONTAINER_CONFIG']['source']['sha256'] = source
            encode(name, cfg)
        archive = dst/'entry.tar'
        with tarfile.open(parent['archive']) as src, tarfile.open(archive, 'x') as dest:
            seen = set()
            members = set(src.getnames())
            for member in src:
                local = member.name.removeprefix('entry/')
                seen.add(local)
                body = changes.get(local)
                if body is not None:
                    member.size = len(body)
                    dest.addfile(member, io.BytesIO(body))
                else:
                    dest.addfile(member, src.extractfile(member) if member.isfile() else None)
                if member.isdir():
                    for name, raw in changes.items():
                        target = 'entry/'+name
                        if target not in members and str(Path(target).parent) == member.name:
                            added = tarfile.TarInfo(target)
                            added.size = len(raw)
                            dest.addfile(added, io.BytesIO(raw))
                            seen.add(name)
            if changes.keys()-seen:
                raise ValueError('diagnostic file has no source directory')
        pins = dict(parent['entry_pins'], **{n:sha256(raw).hexdigest() for n,raw in changes.items()})
        ctl = dict(parent, tag=tag, remote_root=str(Path(parent['remote_root']).with_name(tag)),
                   operations=str(dst/'ops'), archive=str(archive), entry_archive_sha256=file_hash(archive),
                   chains=[groups], entry_pins=pins)
        commit_json(dst/'operations.json', ctl)
        try:
            if run(ctl):
                raise RuntimeError('bounded run failed')
        except Exception:
            logs = '\n'.join(p.read_text() for p in (dst/'ops').glob('*.log'))
            if not re.search(r'out of memory|alloc.*memory.*fail|memory.*alloc.*fail', logs, re.I):
                raise
            summary = dict(case=case, outcome='out_of_memory')
        else:
            receipt = read(dst/'ops/finite-collected.json')
            expected = dict(proof['binding'], optimizer_sha=opt_sha, source=source)
            if receipt['passed'] is not True or receipt['binding'] != expected or receipt['window'] != 'finite' or receipt['updates'] != 2:
                raise ValueError('wrong finite receipt')
            paths = [ctl['remote_root']+'/finite/update-%04d.json'%i for i in (1,2)]
            updates = [json.loads(subprocess.check_output(['ssh','-o','BatchMode=yes',ctl['host'],shlex.join(['cat',p])])) for p in paths]
            for i,(r,j) in enumerate(zip(updates,case['indices'],strict=True), 1):
                batch = plan['updates'][j]
                if not (r['step']==i and r['optimizer_sha']==opt_sha and r['real']==batch['real'] and
                        r['bucket']['microbatch']==batch['microbatch'] and r['timing']['train_seconds']>0):
                    raise ValueError('incorrect timing lineage')
            summary = dict(case=case, outcome='passed', updates=updates, receipt_sha=file_hash(dst/'ops/finite-collected.json'))
            if timing:
                paths=[ctl['remote_root']+'/finite/rank-%d/timing-step-%04d.json'%(rank,step+1)
                       for step in timing['steps'] for rank in range(plan['world'])]
                # A single SSH stream, with one JSON value per file in explicit order.
                stream=subprocess.check_output(['ssh','-o','BatchMode=yes',ctl['host'],shlex.join(['cat',*paths])]).decode().strip()
                reports=[]
                while stream:
                    row,n=json.JSONDecoder().raw_decode(stream)
                    reports.append(row)
                    stream=stream[n:].lstrip()
                if len(reports)!=len(paths) or any(abs(sum(r['seconds'].values())-r['train_seconds'])>1 for r in reports):
                    raise ValueError('incomplete exclusive timing breakdown')
                summary['ranks']=reports
        results.append(summary)
        commit_json(dst/'result.json', summary)
    commit_json(out/'completed-results.json', results)
    return results
