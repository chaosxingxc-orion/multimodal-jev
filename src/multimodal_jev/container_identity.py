"""Verify Docker runtime scope against a frozen launch command."""
import time


def inspect_runtime(observed, handle, *, terminal=False, image=None):
    argv = handle['argv']

    def values(flag):
        return [value for key, value in zip(argv, argv[1:]) if key == flag]

    # Legacy launch receipts can put resource flags after --entrypoint.
    # Docker image IDs are separate arguments; tags and observed IDs are
    # never used as substitutes for the frozen intent.
    if image is None:
        image, = (arg for arg in argv if arg.startswith('sha256:') and len(arg) == 71)
    image_index = argv.index(image)
    network, = [arg.split('=', 1)[1] for arg in argv if arg.startswith('--network=')] or ['none']
    cfg, host, state = (observed[key] for key in ('Config', 'HostConfig', 'State'))
    if (observed['Id'] != handle['container_id'] or observed['Image'] != image
            or host['Privileged'] or network not in ('none', 'host') or host['NetworkMode'] != network
            or sorted(host['Binds'] or []) != sorted(values('-v'))
            or cfg['Entrypoint'] != values('--entrypoint') or cfg['Cmd'] != argv[image_index+1:]):
        raise ValueError('actual container scope differs')
    expected = sorted((*value.split(':'), 'rwm') for value in values('--device'))
    actual = sorted((d['PathOnHost'], d['PathInContainer'], d['CgroupPermissions'])
                    for d in host['Devices'] or [])
    env = dict(value.split('=', 1) for value in cfg['Env'] or [])
    if actual != expected or any(env.get(k) != v for k, v in (e.split('=', 1) for e in values('-e'))):
        raise ValueError('actual devices or environment differs')
    if terminal and (state['Status'] != 'exited' or state['ExitCode'] != 0 or state['OOMKilled']):
        raise ValueError('successful exact terminal required')


def wait_container(ssh, cid):
    """Keep the existing lease when a legacy foreground observer loses transport."""
    while True:
        result = ssh(['docker', 'wait', cid], bounded=False)
        if result.returncode == 0 and result.stdout.strip().isdigit():
            return int(result.stdout.strip())
        print('Observation failed; keeping exact container and lease: '+cid, flush=True)
        time.sleep(900)
