"""Recover an existing container's terminal evidence without launching a job."""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

import pytest

from multimodal_jev.local_checkpoint import commit_json
from tools.reports import native_seal_operations as operations
from tools.reports.context_macro_probe_operations import IMAGE


@pytest.mark.parametrize('exit_code', [0, 137])
def test_reattach_collects_exact_exit_without_dispatch(tmp_path, monkeypatch, exit_code):
    monkeypatch.setattr('multimodal_jev.local_checkpoint.check_paths', lambda _: None)
    cid = 'a'*64
    image = IMAGE
    name = 'example-formal'
    remote_root = '/local/example'
    argv = ['docker', 'create', '--name', name, '--entrypoint', '/entrypoint',
            '--memory', str(2**40), '-v', remote_root+':/jev-work', '-e', 'EXAMPLE=1',
            '--device', '/dev/davinci0:/dev/davinci0', image, 'python']
    handle = dict(container_id=cid, argv=argv, host='test', remote_root=remote_root)
    pins = {'formal.json': 'example'}
    for file, value in (
        ('formal-launch.json', handle), ('formal-intent.json', {'argv': argv}),
        ('formal-admission.json', {'entry_pins': pins}), ('finite-wait.json', {'exit_code': 0}),
        ('finite-collected.json', {'passed': True}),
    ):
        commit_json(tmp_path/file, value)
    lease = tmp_path/'lease'
    lease.touch()
    c = dict(chains=[[[dict(name='finite', collect='finite/receipt.json')],
                      [dict(name='formal', devices=[0], collect='formal/receipt.json')]]],
             device_group_lease=True, operations=str(tmp_path), lease=str(lease), tag='example',
             host=handle['host'], remote_root=remote_root, image=image, entry_pins=pins)
    waited = False
    receipt = {'passed': True, 'updates': 150}

    def ssh(command, **_):
        nonlocal waited
        args = shlex.split(command[-1])
        if args == ['docker', 'inspect', cid]:
            state = dict(Status='exited' if waited else 'running', Running=not waited,
                         Pid=0 if waited else 123, ExitCode=exit_code if waited else 0, OOMKilled=False)
            row = dict(Id=cid, Name='/'+name, Image=image, State=state, RestartCount=0,
                       Config=dict(Entrypoint=['/entrypoint'], Cmd=['python'], Env=['EXAMPLE=1']),
                       HostConfig=dict(Privileged=False, NetworkMode='none',
                           Binds=[remote_root+':/jev-work'], Memory=2**40,
                           Devices=[dict(PathOnHost='/dev/davinci0', PathInContainer='/dev/davinci0',
                                         CgroupPermissions='rwm')]))
            output = json.dumps([row])
        elif args == ['docker', 'wait', cid]:
            waited = True
            output = str(exit_code)
        elif args == ['docker', 'logs', cid]:
            output = 'original logs'
        else:
            assert exit_code == 0 and args == ['cat', remote_root+'/formal/receipt.json']
            output = json.dumps(receipt)
        return subprocess.CompletedProcess(command, 0, output, '')

    monkeypatch.setattr(operations.subprocess, 'run', ssh)
    assert operations.collect_existing_final(c) == exit_code
    terminal = json.loads((tmp_path/'terminal.json').read_bytes())
    assert terminal['exit_code'] == exit_code
    if exit_code == 0:
        assert terminal['status'] == 'declared_stages_finished'
        assert json.loads((tmp_path/'formal-collected.json').read_bytes()) == receipt
    else:
        assert not (tmp_path/'formal-collected.json').exists()
        assert terminal['restart'] is False


@pytest.mark.parametrize('cut', ['upload', 'published', 'created', 'started', 'wait', 'collect', 'failure'])
def test_sealed_chain_reconciles_original_container(tmp_path, monkeypatch, cut):
    monkeypatch.setattr(operations, 'check_paths', lambda _: None)
    monkeypatch.setattr('multimodal_jev.local_checkpoint.check_paths', lambda _: None)
    entry = tmp_path / 'entry'
    entry.mkdir()
    roles = ['train', 'score']
    for role in ['native-seal-container', *roles]:
        (entry / (role+'.json')).write_text('{}')
    archive = tmp_path / 'bundle.tar'
    with tarfile.open(archive, 'w') as stream:
        stream.add(entry, arcname='entry')
    remote = tmp_path / 'remote'
    image = 'sha256:' + 'b'*64
    c = dict(host='fixture', tag='fixture', image=image, entrypoint='/entrypoint',
             archive=str(archive), entry_archive_sha256=operations.file_hash(archive),
             entry_pins={p.name: operations.file_hash(p) for p in entry.iterdir()},
             operations=str(tmp_path/'operations'), remote_root=str(remote),
             shared_root=str(tmp_path), driver_root=str(tmp_path), lease=str(tmp_path/'lease'),
             transfer_timeout=30, device_group_lease=True,
             chains=[[[dict(name=role, devices=[], cpus=1, memory='1024g',
                                  shm='1g', collect=role+'.json')] for role in roles]])
    execute = subprocess.run
    containers, creates, starts = {}, [], []
    failed = False

    def ssh(command, **kwargs):
        nonlocal failed
        args = shlex.split(command[-1])

        def result(output='', code=0):
            return subprocess.CompletedProcess(command, code, output, '')

        def interrupt_at(phase, output=''):
            nonlocal failed
            if cut == phase and not failed:
                failed = True
                return result(code=255)
            return result(output)

        if args[:2] in (['sh', '-ec'], ['sh', '-eu']) or args[0] == 'sha256sum':
            return execute(args, capture_output=True, text=True, check=True)
        if args[:2] == ['python3', '-B']:
            if cut == 'upload' and not failed:
                # The remote receiver sees EOF after an incomplete transfer.
                partial = execute([sys.executable, '-B', '-c', 'def check_paths(*a): pass\n'
                                   + operations.PUBLISH_ENTRY, *args[4:]], input=b'partial',
                                  capture_output=True)
                assert partial.returncode != 0 and not remote.exists()
                return interrupt_at('upload')
            execute([sys.executable, '-B', '-c', 'def check_paths(*a): pass\n'
                     + operations.PUBLISH_ENTRY, *args[4:]], stdin=kwargs['stdin'],
                    capture_output=True, check=True)
            return interrupt_at('published')
        if args[:3] == ['docker', 'image', 'inspect']:
            return result(json.dumps([{'Id':image}]))
        if args[:2] == ['docker', 'ps']:
            name = args[-1].removeprefix('name=^/').removesuffix('$')
            return result(next((cid for cid, row in containers.items() if row['Name'] == '/'+name), ''))
        if args[0] == 'flock' and args[1].endswith('-create.lock'):
            argv = args[7:]
            def values(flag):
                return [v for k, v in zip(argv, argv[1:]) if k == flag]
            assert argv[:2] == ['docker', 'create']
            name, = values('--name')
            assert name not in creates
            creates.append(name)
            cid = str(len(creates))*64
            containers[cid] = dict(Id=cid, Image=image, Name='/'+name, RestartCount=0,
                State=dict(Status='created', Running=False, Pid=0, ExitCode=0, OOMKilled=False),
                Config=dict(Entrypoint=values('--entrypoint'), Cmd=argv[argv.index(image)+1:],
                            Env=values('-e'), Labels=dict(l.split('=',1) for l in values('--label'))),
                HostConfig=dict(NetworkMode='none', Privileged=False, Binds=values('-v'),
                                Devices=None, Memory=int(values('--memory')[0])))
            return interrupt_at('created', cid)
        if args[0] == 'flock' and args[1].endswith('-start.lock'):
            cid = args[-1]
            assert cid not in starts
            starts.append(cid)
            containers[cid]['State'].update(Status='running', Running=True, Pid=23)
            return interrupt_at('started')
        if args[:2] == ['docker', 'inspect']:
            return result(json.dumps([containers[args[-1]]]))
        if args[:2] == ['docker', 'wait']:
            assert kwargs['timeout'] is None
            exit_code = 137 if cut == 'failure' else 0
            containers[args[-1]]['State'].update(Status='exited', Running=False, Pid=0, ExitCode=exit_code)
            return interrupt_at('wait', str(exit_code))
        if args[:2] == ['docker', 'logs']:
            return result('log')
        if args[0] == 'cat':
            return interrupt_at('collect', '{"audited": true}')
        pytest.fail(repr(args))

    monkeypatch.setattr(operations.subprocess, 'run', ssh)
    ops = Path(c['operations'])
    if cut == 'failure':
        with pytest.raises(ValueError, match='original container.*137'):
            operations.run(c, resumable_observation=True)
        assert operations.run(c, resume=True) == 1
        assert creates == ['fixture-train'] and len(starts) == 1
        return
    assert operations.run(c, resumable_observation=True) == operations.TEMPORARY_FAILURE
    assert not (ops/'terminal.json').exists()
    with pytest.raises(ValueError, match='evidence differs'):
        operations.run(dict(c, image=IMAGE), resume=True)
    assert operations.run(c, resume=True) == 0
    assert creates == ['fixture-train', 'fixture-score'] and len(starts) == 2
    assert json.loads((ops/'score-collected.json').read_text()) == {'audited':True}
    assert operations.run(c, resume=True) == 0
    assert len(creates) == len(starts) == 2
