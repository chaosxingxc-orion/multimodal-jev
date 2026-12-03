"""Dispatch a single sealed dataset to its assigned host, with exact Docker handles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import time
from uuid import uuid4

from multimodal_jev.baseline import file_hash
from multimodal_jev.container_identity import inspect_runtime, wait_container
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.local_config import load_config
from multimodal_jev.local_runtime_storage import __file__ as storage_source, check_paths


def wait_driver(record, terminal):
    from tools.reports.finalize_context_infonce import wait_exact
    return wait_exact(record, terminal)


RESOURCE_POLICY = Path(__file__).resolve().parents[2]/'configs/portable/operations/experiment-container-resources.json'
TEMPORARY_FAILURE = 75
OWNER_LABEL = 'org.multimodal-jev.operation'

# The private upload directory is never a Docker bind. Only a verified archive
# and its owner marker become visible at the final path, together.
PUBLISH_ENTRY = """
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root, owner, expected = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
check_paths({'sealed deployment': root})
root.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(prefix='.jev-upload-', dir=root.parent) as temp:
    staging = Path(temp)
    archive = staging / 'entry.tar'
    with archive.open('wb') as out:
        shutil.copyfileobj(sys.stdin.buffer, out)
    with archive.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError('transferred entry archive changed')
    subprocess.run(['tar', '-xf', str(archive), '-C', temp], check=True)
    for role in sys.argv[4:]:
        for suffix in ('-tmp', '-home'):
            (staging / (role + suffix)).mkdir()
    staging.chmod(0o755)
    (staging / '.jev-operation').write_text(owner)
    subprocess.run(['mv', '-T', '--no-clobber', temp, str(root)], check=True)
if (root / '.jev-operation').read_text() != owner:
    raise ValueError('remote deployment belongs to a different attempt')
"""

START_CREATED = """
set -eu
case "$(docker inspect --format '{{.State.Status}}' "$1")" in
    created) docker start "$1" ;;
    running|exited) ;;
    *) exit 1 ;;
esac
"""

CREATE_ONCE = """
set -eu
name="$1"
shift
cid="$(docker ps -a --no-trunc -q --filter "name=^/${name}$")"
if test -n "$cid"; then
    printf '%s\n' "$cid"
else
    "$@"
fi
"""


class ObservationInterrupted(ConnectionError):
    """The transport stopped reporting; the remote operation may still exist."""


def read_json(path):
    return json.loads(path.read_bytes())


def save_once(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError('previous operation evidence differs: ' + path.name)
    else:
        commit_json(path, value)


def relative_file(name):
    path = Path(name)
    if not path.parts or path.is_absolute() or '..' in path.parts or str(path) != name:
        raise ValueError('expected a canonical relative file: ' + name)
    return path


def validate_entry(c, roles):
    """Validate the package as sent, before creating a remote run or taking cards."""
    archive_sha = file_hash(c['archive'])
    if c.get('entry_archive_sha256', archive_sha) != archive_sha:
        raise ValueError('frozen entry archive changed')
    with tarfile.open(c['archive'], 'r:*') as tar:
        members = {}
        for member in tar:
            name = relative_file(member.name)
            if name.parts[0] != 'entry' or member.name in members or not (member.isfile() or member.isdir()):
                raise ValueError('unexpected member in sealed entry: ' + member.name)
            members[member.name] = member
        pins = c.get('entry_pins', {})
        required = {'native-seal-container.json', *(role+'.json' for role in roles)}
        for name in required | pins.keys():
            member = members.get('entry/'+str(relative_file(name)))
            if member is None or not member.isfile():
                raise ValueError('missing sealed entry file: ' + name)
            if name in pins:
                with tar.extractfile(member) as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != pins[name]:
                        raise ValueError('frozen entry pin changed: ' + name)
    return archive_sha


def idle_npus(smi):
    return {int(i) for i in re.findall(r'No running processes found in NPU ([0-9]+)\b', smi)}


@contextmanager
def joint_device_lease(deployments):
    """Acquire all declared scheduler locks or release the whole partial set."""
    paths = set()
    for node in deployments:
        paths.add(node['lease'])
        paths.update(node.get('leases', ()))
    if not paths:
        raise ValueError('joint device lease requires configured hosts')
    with ExitStack() as stack:
        for path in sorted(paths):
            check_paths({'accelerator lease': Path(path)})
            lock = stack.enter_context(Path(path).open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ObservationInterrupted('configured resource pool is leased: '+path) from exc
        yield


def run_pool(deployments, *, on_started=None):
    """Run one distributed job per host, with a barrier between job groups."""
    from concurrent.futures import as_completed
    from threading import Barrier, Event

    if not deployments or len({d['host'] for d in deployments}) != len(deployments):
        raise ValueError('distinct hosts are required for a pooled run')
    existing = [Path(d['operations'])/'terminal.json' for d in deployments]
    if any(p.exists() and read_json(p)['exit_code'] != 0 for p in existing):
        raise ValueError('a pooled operation already terminated with a failure')
    active = [(i, d) for i, d in enumerate(deployments) if not existing[i].exists()]
    if not active:
        return
    barrier = Barrier(len(active))
    cancelled = Event()

    def stop_exact(d, handle):
        ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', d['host']]
        cid = handle['container_id']
        state, = json.loads(subprocess.check_output([*ssh, shlex.join(['docker','inspect',cid])], timeout=30))
        inspect_runtime(state, handle, image=d['image'])
        if state['Id'] != cid or handle['host'] != d['host'] or handle['remote_root'] != d['remote_root']:
            raise ValueError('refusing to stop a container outside the failed pool')
        if state['State']['Running']:
            subprocess.run([*ssh, shlex.join(['docker','stop',cid])], check=True, timeout=30,
                           stdout=subprocess.DEVNULL)

    def launch(index, deployment):
        def started(role):
            if cancelled.is_set():
                stop_exact(deployment, read_json(Path(deployment['operations'])/(role+'-launch.json')))
            elif on_started is not None:
                on_started(index, role)

        code = run(deployment, on_started=started, resume=True, joint_lease=True,
                   before_group=barrier.wait)
        if code:
            raise ValueError(f"{deployment['host']}: pooled job exit {code}")

    with joint_device_lease(deployments):
        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            pending = {pool.submit(launch, index, deployment) for index, deployment in active}
            for future in as_completed(pending):
                try:
                    future.result()
                except Exception:
                    cancelled.set()
                    barrier.abort()
                    for _, deployment in active:
                        for path in Path(deployment['operations']).glob('*-launch.json'):
                            stop_exact(deployment, read_json(path))
                    raise


def container_memory(requested, minimum_gib):
    match = re.fullmatch(r'([1-9][0-9]*)([bkmg]?)', requested)
    if not match or type(minimum_gib) is not int or minimum_gib < 1:
        raise ValueError('explicit positive container memory configuration required')
    units = {'': 1, 'b': 1, 'k': 2**10, 'm': 2**20, 'g': 2**30}
    return max(int(match[1])*units[match[2]], minimum_gib*2**30)


def verify_memory(observed, argv):
    expected = int(argv[argv.index('--memory')+1])
    if observed['HostConfig']['Memory'] != expected:
        raise ValueError('actual Docker memory limit differs from the deployment')


def run_group(group, launch, failed):
    """A failed lane blocks only its own dependent phases."""
    ready = [job for job in group if job.get('lane') not in failed]
    if not ready:
        return
    with ThreadPoolExecutor(max_workers=len(ready)) as pool:
        pending = [(job, pool.submit(launch, job)) for job in ready]
        for job, future in pending:
            try:
                future.result()
            except ObservationInterrupted:
                raise
            except Exception as exc:
                if 'lane' not in job:
                    raise
                failed[job['lane']] = dict(stage=job['name'], error=repr(exc))


def wait_for_devices(predecessors, checked, record):
    """Wait for declared Docker owners before taking the evaluation lease."""
    ids = [job['container_id'] for job in predecessors]
    if (len(set(ids)) != len(ids) or any(
            set(job) != {'container_id', 'name', 'image', 'devices'}
            or not re.fullmatch('[a-f0-9]{64}', job['container_id'])
            or not job['devices'] or len(set(job['devices'])) != len(job['devices'])
            or any(type(i) is not int or i < 0 for i in job['devices'])
            for job in predecessors)):
        raise ValueError('exact predecessor containers and device bindings required')

    def wait(job):
        cid = job['container_id']
        def inspect():
            obj, = json.loads(checked(['docker', 'inspect', cid]))
            devices = {d['PathOnHost'] for d in obj['HostConfig']['Devices'] or []
                       if re.fullmatch(r'/dev/davinci[0-9]+', d['PathOnHost'])}
            if (obj['Id'] != cid or obj['Name'] != job['name'] or obj['Image'] != job['image']
                    or devices != {f'/dev/davinci{i}' for i in job['devices']}):
                raise ValueError('predecessor container identity or device mapping differs')
            return obj['State']
        initial = inspect()
        if initial['Status'] not in ('running', 'exited'):
            raise ValueError('predecessor must be running or exited')
        record(cid+'-waiting.json', job)
        code = int(checked(['docker', 'wait', cid], bounded=False).strip())
        state = inspect()
        if state['Status'] != 'exited' or state['Running'] or state['ExitCode'] != code:
            raise ValueError('predecessor has not released its devices')
        record(cid+'-released.json', dict(container_id=cid, state=state))

    with ThreadPoolExecutor(max_workers=len(predecessors)) as pool:
        for result in pool.map(wait, predecessors):
            pass


def run(c, on_started=None, *, resume=False, resumable_observation=False, joint_lease=False,
        before_group=None):
    memory_policy = json.loads(RESOURCE_POLICY.read_bytes())
    minimum_memory = memory_policy['minimum_memory_gib']
    limits = {job['name']: container_memory(job['memory'], minimum_memory)
              for chain in c['chains'] for group in chain for job in group}
    root = Path(c['operations'])
    check_paths({'evaluation operations': root})
    host, remote_root = c['host'], c['remote_root']
    if (not re.fullmatch(r'[\w.@-]+', host) or host.startswith('-')
            or not Path(c['operations']).is_absolute()
            or not re.fullmatch(r'[a-z0-9][a-z0-9_.-]*', c['tag'])
            or not re.fullmatch(r'/[\w./-]+', remote_root) or str(Path(remote_root)) != remote_root
            or '..' in Path(remote_root).parts):
        raise ValueError('explicit host and isolated absolute destination required')
    cache_store = c.get('evaluation_cache_store')
    if cache_store is not None and (not re.fullmatch(r'/[\w./-]+', cache_store)
            or '..' in Path(cache_store).parts or Path(cache_store) in (Path('/'), Path(c['shared_root']))
            or Path(cache_store).is_relative_to(c['shared_root'])
            or Path(c['shared_root']).is_relative_to(cache_store)
            or Path(cache_store).is_relative_to(remote_root)
            or Path(remote_root).is_relative_to(cache_store)):
        raise ValueError('isolated local evaluation cache store required')
    group_lease = c.get('device_group_lease', False)
    wait = c.get('wait_for_lease', False)
    predecessors = c.get('device_predecessors', [])
    if type(group_lease) is not bool or type(wait) is not bool:
        raise ValueError('explicit Boolean lease options required')
    if not isinstance(predecessors, list) or (predecessors and not group_lease):
        raise ValueError('container waits require device group leasing')
    if group_lease:
        if len(c['chains']) != 1:
            raise ValueError('device group leasing requires one ordered chain')
        for group in c['chains'][0]:
            scope = [i for job in group for i in job['devices']]
            lanes = [job['lane'] for job in group if 'lane' in job]
            if (not group or len(scope) != len(set(scope)) or
                    len(lanes) != len(set(lanes)) or len(lanes) not in (0, len(group)) or
                    any(bool(job['devices']) != bool(scope) or 'wait_for' in job or 'after_driver' in job
                        for job in group)):
                raise ValueError('device groups must be disjoint; CPU phases and waits must be separate')
    elif any('lane' in job for chain in c['chains'] for group in chain for job in group):
        raise ValueError('independent failure lanes require device group leasing')
    roles = [j['name'] for chain in c['chains'] for group in chain for j in group]
    if not roles or len(set(roles)) != len(roles) or any(not re.fullmatch(r'[a-z0-9][a-z0-9-]*', r) for r in roles):
        raise ValueError('sealed job roles must be nonempty and unique')
    if not re.fullmatch(r'sha256:[a-f0-9]{64}', c['image']):
        raise ValueError('an immutable Docker image ID is required')
    for chain in c['chains']:
        for group in chain:
            for job in group:
                if 'collect' in job:
                    relative_file(job['collect'])
    archive_sha = validate_entry(c, roles)
    root.mkdir(parents=True, exist_ok=resume)
    with (root/'owner.lock').open('a') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = root/'attempt.json'
        if not journal.exists() and any(p.name != 'owner.lock' and not p.name.startswith('.attempt.json-')
                                       for p in root.iterdir()):
            raise ValueError('existing operation has no recovery journal')
        attempt = dict(schema='jev-native-seal-operation-v1', archive_sha256=archive_sha,
                       binding_sha256=hashlib.sha256(json.dumps(c, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                       memory=limits, owner=read_json(journal)['owner'] if journal.exists() else uuid4().hex)
        save_once(journal, attempt)
        return run_attempt(c, root, roles, attempt, group_lease, wait, predecessors, cache_store,
                           on_started, resumable_observation or resume, joint_lease, before_group)


def run_attempt(c, root, roles, attempt, group_lease, wait, predecessors, cache_store,
                on_started, resumable_observation, joint_lease=False, before_group=None):
    host, remote_root = c['host'], c['remote_root']
    limits = attempt['memory']
    archive_sha = attempt['archive_sha256']
    terminal_path = root/'terminal.json'
    if terminal_path.is_file():
        return read_json(terminal_path)['exit_code']

    @contextmanager
    def lease():
        with Path(c['lease']).open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise ObservationInterrupted('device lease is occupied; resume after release') from exc
            yield

    def remote(args, bounded=True, *, timeout=None, **kwargs):
        return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',host,shlex.join(args)],
                              text=True, capture_output=True, timeout=55 if bounded else timeout, **kwargs)

    def checked(args, *, bounded=True, **kwargs):
        try:
            r = remote(args, bounded=bounded, **kwargs)
        except subprocess.TimeoutExpired as exc:
            raise ObservationInterrupted(f'timed out during {args[0]} observation') from exc
        if r.returncode == 255:
            raise ObservationInterrupted(f'SSH interrupted during {args[0]} observation')
        if r.returncode:
            raise RuntimeError(r.stderr or r.stdout)
        return r.stdout

    def deploy():
        # A failed SSH command or an empty marker is not a missing destination.
        owner = checked(['sh','-ec','if test -e "$1" || test -L "$1"; then test ! -L "$1"; '
                         'test -s "$1/.jev-operation"; cat "$1/.jev-operation"; fi',
                         'sh',remote_root])
        if owner and owner != attempt['owner']:
            raise ValueError('remote deployment belongs to a different attempt')
        if not owner:
            with Path(c['archive']).open('rb') as archive:
                # The remote script publishes with an atomic rename. Interrupted
                # transfers never expose an entry directory to a container.
                checked(['python3','-B','-c',Path(storage_source).read_text()+PUBLISH_ENTRY,
                         remote_root,attempt['owner'],archive_sha,*roles],
                        bounded=False, timeout=c['transfer_timeout'], stdin=archive)
        image, = json.loads(checked(['docker','image','inspect',c['image']]))
        if image['Id'] != c['image']:
            raise ValueError('fixed deployment image differs')
        if c.get('entry_pins'):
            paths = {remote_root+'/entry/'+p:h for p,h in c['entry_pins'].items()}
            remote_pins = {path:sha for sha,path in (
                line.split(maxsplit=1) for line in checked(['sha256sum',*paths]).splitlines())}
            if remote_pins != paths:
                raise ValueError('remote frozen entry changed')
        if cache_store:
            checked(['python3','-B','-c',Path(storage_source).read_text()+
                     '\ncheck_paths({"evaluation cache": Path(__import__("sys").argv[1])})',cache_store])
            checked(['mkdir','-p',cache_store])

    def await_idle(group):
        policy = c.get('idle_wait')
        if not policy:
            return
        devices = {i for job in group for i in job['devices']}
        interval, timeout = policy['interval_seconds'], policy['timeout_seconds']
        if not 0 < interval <= timeout:
            raise ValueError('invalid idle wait policy')
        deadline = time.monotonic() + timeout
        while True:
            smi = checked(['npu-smi','info'])
            active = checked(['docker','ps','-q']).split()
            mapped = {d['PathOnHost'] for obj in (json.loads(checked(['docker','inspect',*active])) if active else [])
                      for d in (obj['HostConfig']['Devices'] or [])}
            if devices <= idle_npus(smi) and not mapped.intersection(f'/dev/davinci{i}' for i in devices):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ObservationInterrupted(f'evaluation devices still occupied: {sorted(devices)}')
            time.sleep(min(interval, remaining))

    def admit_job(job, argv):
        role, devices = job['name'], job['devices']
        if 'after_driver' in job:
            prior = job['after_driver']
            wait_driver(prior['driver'], Path(prior['terminal']))
        if 'wait_for' in job:
            prerequisite = job['wait_for']
            deadline = time.monotonic()+c['dependency_timeout']
            while not Path(prerequisite).is_file():
                terminal = Path(c['predecessor_terminal'])
                if terminal.is_file() or time.monotonic() >= deadline:
                    raise ValueError('prerequisite did not produce '+prerequisite)
                time.sleep(c['dependency_check_seconds'])
            if json.loads(Path(prerequisite).read_text()) != {'exit_code':0}:
                raise ValueError('prerequisite failed: '+prerequisite)
        if devices:
            required_idle = c.get('idle_devices',devices)
            smi = checked(['npu-smi','info'])
            if not set(required_idle) <= idle_npus(smi):
                raise ObservationInterrupted('assigned devices are busy: '+str(required_idle))
            active = checked(['docker','ps','-q']).split()
            if active:
                for obj in json.loads(checked(['docker','inspect',*active])):
                    occupied = {d['PathOnHost'] for d in obj['HostConfig']['Devices'] or []}
                    if occupied & {f'/dev/davinci{i}' for i in required_idle}:
                        raise ObservationInterrupted('assigned devices are mapped by '+obj['Name'])
        if c.get('entry_pins'):
            save_once(root/(role+'-admission.json'),dict(entry_pins=c['entry_pins'],
                                                        idle_devices=c.get('idle_devices',devices) if devices else []))
        binds = [value.split(':',1)[0] for flag,value in zip(argv,argv[1:]) if flag == '-v']
        checked(['sh','-eu','-c','for bind do test -e "$bind" || { echo "Missing bind: $bind" >&2; exit 1; }; done',
                 'sh',*binds])

    def command(job):
        role, devices = job['name'], job['devices']
        cluster = c.get('static_torchrun')
        if cluster and (not devices or not joint_lease):
            raise ValueError('static torchrun requires an externally held joint device lease')
        network = 'host' if cluster else 'none'
        argv = ['docker','create','--pull=never','--network='+network,'--name',c['tag']+'-'+role,
                '--label', OWNER_LABEL+'='+attempt['owner'],
                '--cpus',str(job['cpus']),'--memory',str(limits[role]),'--shm-size',job['shm'],
                '--log-driver=json-file','--log-opt','max-size=100m','--log-opt','max-file=3']
        if devices:
            for name in [*(f'davinci{i}' for i in devices), 'davinci_manager','devmm_svm','hisi_hdc']:
                argv += ['--device','/dev/'+name+':/dev/'+name]
        for mount in (remote_root+':/jev-work',remote_root+'/entry:/jev-entry:ro',
                      remote_root+'/'+role+'-tmp:/jev-tmp',remote_root+'/'+role+'-home:/root',
                      c['shared_root']+':'+c['shared_root']+':ro',c['driver_root']+':/usr/local/Ascend/driver:ro'):
            argv += ['-v',mount]
        for mount in c.get('read_only_mounts', []):
            argv += ['-v',mount+':ro']
        publisher = job.get('publish_eval_cache', False)
        if type(publisher) is not bool or (publisher and (devices or not cache_store)):
            raise ValueError('only an isolated CPU cache publisher may write the cache store')
        if cache_store:
            argv += ['-v',cache_store+':'+cache_store+('' if publisher else ':ro')]
        env = dict(PYTHONPATH='/jev-entry/source/src:/jev-entry/source:/jev-entry/source/tools/jev',
                   PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',HCCL_DETERMINISTIC='true',
                   HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_WORKER_MULTIPROC_METHOD='spawn')
        if cluster:
            address, _, port = cluster['rendezvous'].rpartition(':')
            if (not re.fullmatch(r'[\w.-]+', address) or not port.isdecimal() or not 1 <= int(port) <= 65535
                    or type(cluster['rank']) is not int or cluster['rank'] < 0
                    or not re.fullmatch(r'[\w.-]+', cluster['interface'])):
                raise ValueError('an explicit static torchrun binding is required')
            env.update(JEV_STAGE1_NODE_RANK=str(cluster['rank']),
                       JEV_STAGE1_RENDEZVOUS=cluster['rendezvous'],
                       GLOO_SOCKET_IFNAME=cluster['interface'])
        if 'visible_ordinal' in job:
            if len(devices) != 1 or job['visible_ordinal'] != '0':
                raise ValueError('isolated single-device visibility requires container ordinal 0')
            env['ASCEND_RT_VISIBLE_DEVICES'] = job['visible_ordinal']
        for key in ('TMPDIR','HF_HOME','XDG_CACHE_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR',
                    'ASCEND_WORK_PATH','ASCEND_CACHE_PATH','VLLM_RPC_BASE_PATH'):
            env[key] = '/jev-tmp'
        for k,v in env.items():
            argv += ['-e',k+'='+v]
        argv += ['--entrypoint',c['entrypoint'],c['image'],'python','-B','-m','tools.reports.native_seal_container',
                 '--config','/jev-entry/native-seal-container.json','--local','/jev-entry/'+role+'.json']
        return argv

    def launch(job):
        role = job['name']
        launch_path, intent_path = (root/(role+'-'+suffix+'.json') for suffix in ('launch', 'intent'))
        name = c['tag']+'-'+role
        argv = command(job)
        obj = None
        if launch_path.exists() or intent_path.exists():
            if read_json(intent_path) != {'argv': argv}:
                raise ValueError('original container intent differs: '+role)
            if launch_path.exists():
                query = read_json(launch_path)['container_id']
            else:
                # Docker names are unique, including for stopped containers.
                query = checked(['docker','ps','-a','--no-trunc','-q','--filter','name=^/'+name+'$']).strip()
            if query:
                obj, = json.loads(checked(['docker','inspect',query]))
                if obj['Id'] != query:
                    raise ValueError('recorded container ID differs: '+role)
        admitted = obj is None
        if admitted:
            admit_job(job, argv)
            save_once(intent_path, dict(argv=argv))
            # Reconcile name and create under a target-side lock, so an
            # outstanding request from a lost SSH session cannot race recovery.
            cid = checked(['flock',remote_root+'/'+role+'-create.lock','sh','-c',CREATE_ONCE,
                           'sh',name,*argv]).strip()
            obj, = json.loads(checked(['docker','inspect',cid]))
            if obj['Id'] != cid:
                raise ValueError('created container ID differs: '+role)
        cid = obj['Id']
        if (not re.fullmatch('[a-f0-9]{64}', cid) or obj['Name'] != '/'+name
                or (obj['Config']['Labels'] or {}).get(OWNER_LABEL) != attempt['owner']
                or obj['RestartCount'] != 0):
            raise ValueError('exact container identity missing: '+role)
        h = dict(container_id=cid, argv=argv, host=host, remote_root=remote_root)
        inspect_runtime(obj, h, image=c['image'])
        verify_memory(obj, argv)
        save_once(launch_path, h)
        state = obj['State']['Status']
        if state == 'created':
            if not admitted:
                admit_job(job, argv)
            # Serialize the state check and start on the target, including when
            # the previous request lost its local observer.
            checked(['flock',remote_root+'/'+role+'-start.lock','sh','-c',START_CREATED,'sh',cid])
        elif state not in ('running', 'exited'):
            raise ValueError('original container in unexpected state: '+state)
        if on_started is not None:
            on_started(role)
        if state == 'exited':
            code = obj['State']['ExitCode']
        elif resumable_observation:
            code = int(checked(['docker','wait',cid], bounded=False).strip())
        else:
            # Legacy in-process controllers have no command-level resume
            # protocol. Keep observing under their existing lease.
            code = wait_container(remote, cid)
        observation = obj if state == 'exited' else json.loads(checked(['docker','inspect',cid]))[0]
        if (observation['State']['Status'] != 'exited' or observation['State']['ExitCode'] != code
                or observation['State']['Running'] or observation['State']['Pid'] != 0
                or observation['RestartCount'] != 0):
            raise ValueError('exact terminal observation differs: '+role)
        save_once(root/(role+'-inspect.json'), observation)
        logs = remote(['docker','logs',cid])
        if logs.returncode == 0:
            (root/(role+'.log')).write_text(logs.stdout+logs.stderr)
        save_once(root/(role+'-wait.json'), dict(exit_code=code))
        if code or observation['State']['OOMKilled']:
            raise ValueError(f'{role}: original container {cid} exited with code {code}, '
                             f'OOMKilled={observation["State"]["OOMKilled"]}')
        inspect_runtime(observation, h, terminal=True, image=c['image'])
        verify_memory(observation, argv)
        if 'collect' in job:
            source = remote_root+'/'+job['collect']
            raw = checked(['cat',source])
            payload = json.loads(raw)
            save_once(root/(role+'-collected.json'),payload)

    try:
        if 'predecessor' in c:
            p = c['predecessor']
            status = p.get('required_status', 'declared_stages_finished')
            if not isinstance(status, str) or not status:
                raise ValueError('explicit predecessor success status required')
            save_once(root/'waiting.json', p)
            input_path = Path(p['terminal'])
            if 'driver' in p:
                wait_driver(p['driver'], input_path)
            elif file_hash(input_path) != p['terminal_sha256']:
                raise ValueError('collected predecessor terminal changed')
            terminal = read_json(input_path)
            if (type(terminal.get('exit_code')) is not int or terminal['exit_code'] != 0
                    or terminal.get('status') != status):
                raise ValueError('exact prerequisite preparation did not finish successfully')
        deploy()
        with nullcontext() if group_lease or joint_lease else lease():
            if predecessors:
                wait_for_devices(predecessors, checked,
                                 lambda name, value: save_once(root/name, value))
            def sequence(chain):
                failed = {}
                for group in chain:
                    if before_group is not None:
                        before_group()
                    needs_cards = group_lease and any(j['devices'] and j.get('lane') not in failed for j in group)
                    with lease() if needs_cards and not joint_lease else nullcontext():
                        if needs_cards and not any((root/(j['name']+'-intent.json')).exists() for j in group):
                            await_idle(group)
                        run_group(group, launch, failed)
                return failed
            with ThreadPoolExecutor(max_workers=len(c['chains'])) as pool:
                failures = [future.result() for future in [pool.submit(sequence, chain) for chain in c['chains']]]
        if any(failures):
            commit_json(root/'terminal.json', dict(exit_code=1, status='evaluation_lanes_failed',
                                                 failures=failures[0], restart=False))
            return 1
        commit_json(root/'terminal.json', dict(exit_code=0, status='declared_stages_finished'))
        return 0
    except ObservationInterrupted as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return TEMPORARY_FAILURE
    except Exception as exc:
        commit_json(terminal_path,dict(exit_code=1,error=repr(exc),restart=False))
        raise


def collect_existing_final(c):
    """Reattach to a dispatched final container after the local observer exits."""
    root = Path(c['operations'])
    chains = c['chains']
    if c.get('device_group_lease') is not True or len(chains) != 1 or len(chains[0][-1]) != 1:
        raise ValueError('collection requires a single final job under a group lease')
    final = chains[0][-1][0]
    role = final['name']
    if not final['devices'] or not final.get('collect'):
        raise ValueError('collection requires a device job and declared receipt')
    def read(name):
        return json.loads((root/name).read_bytes())
    def save(name, value):
        path = root/name
        if path.exists():
            if read(name) != value:
                raise ValueError('collected evidence changed: '+name)
        else:
            commit_json(path, value)
    with Path(c['lease']).open('r') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for group in chains[0][:-1]:
            for job in group:
                if not job.get('collect') or read(job['name']+'-wait.json') != {'exit_code': 0}:
                    raise ValueError('all predecessor jobs must have collected success')
                read(job['name']+'-collected.json')
        handle = read(role+'-launch.json')
        cid = handle['container_id']
        argv = handle['argv']
        name = c['tag']+'-'+role
        if (handle['host'] != c['host'] or handle['remote_root'] != c['remote_root']
                or re.fullmatch('[a-f0-9]{64}', cid) is None or argv[argv.index('--name')+1] != name
                or read(role+'-intent.json') != {'argv': argv}
                or read(role+'-admission.json')['entry_pins'] != c['entry_pins']):
            raise ValueError('existing launch does not match the frozen final job')
        def remote(args, bounded=True):
            return subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
                                   c['host'], shlex.join(args)], text=True, capture_output=True,
                                  timeout=55 if bounded else None)
        def checked(*args):
            result = remote(args)
            result.check_returncode()
            return result.stdout
        def inspect():
            obj, = json.loads(checked('docker', 'inspect', cid))
            inspect_runtime(obj, handle, image=c['image'])
            verify_memory(obj, argv)
            devices = {d['PathOnHost'] for d in obj['HostConfig']['Devices']
                       if re.fullmatch(r'/dev/davinci[0-9]+', d['PathOnHost'])}
            if (obj['Name'] != '/'+name or obj['Image'] != c['image']
                    or devices != {f'/dev/davinci{i}' for i in final['devices']}):
                raise ValueError('existing container identity differs')
            return obj
        first = inspect()
        if first['State']['Status'] not in ('running', 'exited'):
            raise ValueError('existing final container has not started')
        print('Observing existing final container '+cid, flush=True)
        code = wait_container(remote, cid)
        observed = inspect()
        status = observed['State']
        if (status['Status'] != 'exited' or status['Running'] or status['Pid'] != 0
                or status['ExitCode'] != code or observed['RestartCount'] != first['RestartCount']):
            raise ValueError('could not verify the exact final exit')
        if (root/(role+'-inspect.json')).exists():
            before = read(role+'-inspect.json')
            if before['Id'] != cid or before['State'] != status:
                raise ValueError('prior terminal observation differs')
        else:
            save(role+'-inspect.json', observed)
        with (root/(role+'.log')).open('a') as log:
            logs = remote(['docker', 'logs', cid])
            log.write(logs.stdout+logs.stderr)
        save(role+'-wait.json', dict(exit_code=code))
        if code != 0 or status['OOMKilled']:
            save('terminal.json', dict(exit_code=code or 1, status='existing_final_failed', restart=False))
            return code or 1
        inspect_runtime(observed, handle, terminal=True, image=c['image'])
        receipt = json.loads(checked('cat', c['remote_root']+'/'+final['collect']))
        save(role+'-collected.json', receipt)
        save('terminal.json', dict(exit_code=0, status='declared_stages_finished'))
        return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--local', required=True)
    p.add_argument('--detach', action='store_true')
    recovery = p.add_mutually_exclusive_group()
    recovery.add_argument('--collect-existing-final', action='store_true')
    recovery.add_argument('--resume-existing', action='store_true')
    p.add_argument('--observe-tpo-package', type=Path)
    p.add_argument('--observe-card-stage1-package', type=Path)
    a = p.parse_args()
    c, _ = load_config(a.config, a.local)
    if a.resume_existing and a.detach:
        p.error('resume the sealed attempt in the foreground')
    if a.collect_existing_final:
        if a.detach or a.observe_tpo_package is not None or a.observe_card_stage1_package is not None:
            p.error('existing final collection is a foreground observation only')
        return collect_existing_final(c)
    if a.observe_tpo_package is not None or a.observe_card_stage1_package is not None:
        if a.detach or (a.observe_tpo_package is not None and a.observe_card_stage1_package is not None):
            p.error('select one observer inside the persistent experiment driver')
        package = a.observe_tpo_package or a.observe_card_stage1_package
        role_name = 'tpo' if a.observe_tpo_package is not None else 'formal'
        if (a.local != str(package/'operations-local.json') or
                not (package/'entry'/f'{role_name}.json').is_file()):
            p.error('the observer requires the dispatched training package')
        if role_name == 'tpo':
            from tools.reports.collect_tpo_first_updates import collect
            options = ()
        else:
            from tools.reports.collect_card_first_updates import collect
            from multimodal_jev.card_experiment_config import settings
            startup = settings('startup_audit', {})
            options = (startup['updates'], startup['timeout_seconds'])
        root = Path(c['operations'])
        proof = root / ('first-three.json' if role_name == 'tpo' else 'first-updates.json')
        with ThreadPoolExecutor(max_workers=1) as pool:
            milestone = None

            def started(role):
                nonlocal milestone
                if role == role_name and not proof.exists():
                    milestone = pool.submit(collect, package, *options)

            exit_code = run(c, on_started=started, resume=a.resume_existing, resumable_observation=True)
            if exit_code == 0:
                try:
                    if milestone is not None:
                        milestone.result()
                    elif not proof.exists():
                        collect(package, *options)
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                    if not (isinstance(exc, subprocess.TimeoutExpired) or exc.returncode == 255):
                        raise
                    return TEMPORARY_FAILURE
                if read_json(proof)['container_id'] != read_json(root/(role_name+'-launch.json'))['container_id']:
                    raise ValueError('first-update receipt belongs to another container')
            return exit_code
    if a.detach:
        root = Path(c['operations'])
        argv = [sys.executable,'-B','-m',__spec__.name,'--config',a.config,'--local',a.local]
        with root.with_suffix('.log').open('x') as log:
            child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        record = dict(pid=child.pid, argv=argv, started_unix=time.time(),
                      process_start_ticks=Path(f'/proc/{child.pid}/stat').read_text().split(') ',1)[1].split()[19])
        commit_json(root.with_suffix('.started.json'), record)
        print(json.dumps(record))
    else:
        return run(c, resume=a.resume_existing, resumable_observation=True)


if __name__ == '__main__':
    sys.exit(main())
