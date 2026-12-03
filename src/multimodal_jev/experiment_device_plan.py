"""Resolve the accelerator allocation for each phase of an experiment."""
import json
import re
from pathlib import Path

from .baseline import file_hash
from .card_device_config import physical_devices


PHASES = {'stage1', 'stage2', 'train_scoring', 'evaluation'}


def device_pool(config, phase):
    """Return ordered (logical node, physical device IDs) pairs, or legacy mode."""
    pin = config.get('execution_design')
    if pin is None:
        return None
    path = Path(pin['path'])
    if file_hash(path) != pin['sha256']:
        raise ValueError('experiment execution design changed')
    execution = json.loads(path.read_bytes())['execution']
    if set(execution['stage_pools']) != PHASES or phase not in PHASES:
        raise ValueError('declare pools for Stage1, Stage2, TRAIN scoring and evaluation')
    pools = execution['device_pools']
    if set(execution['stage_pools'].values()) - pools.keys():
        raise ValueError('unknown experiment device pool')
    pool = pools[execution['stage_pools'][phase]]
    if (not isinstance(pool, dict) or set(pool) != {'nodes'}
            or not isinstance(pool['nodes'], list) or not pool['nodes']):
        raise ValueError('a device pool needs an ordered list of nodes')
    nodes = []
    for member in pool['nodes']:
        if (not isinstance(member, dict) or set(member) != {'node', 'devices'} or not isinstance(member['node'], str)
                or not member['node'] or member['node'] in dict(nodes)):
            raise ValueError('device pool node must be explicit and unique')
        nodes.append((member['node'], physical_devices(member['devices'])))
    return nodes


def bind_pool(config, phase):
    pool = device_pool(config, phase)
    if pool is None:
        return None
    hosts = config['node_bindings']
    bound = [(node, dict(hosts[node], devices=devices)) for node, devices in pool]
    if len({binding['host'] for _, binding in bound}) != len(bound):
        raise ValueError('the same physical host cannot supply two pool members')
    return bound


def equal_node_width(pool):
    widths = {len(devices) for _, devices in pool}
    if len(widths) != 1:
        raise ValueError('this distributed runtime requires equal accelerator counts per node')
    return widths.pop()


def deployments(config, phase):
    """Apply local host bindings to a stage-specific deployment template."""
    bound = bind_pool(config, phase)
    if bound is None:
        return None
    template = config['deployment']
    pool = [(node, dict(template, **binding)) for node, binding in bound]
    if 'deployment_namespace' in config:
        suffix = config['deployment_namespace']
        if not isinstance(suffix, str) or not re.fullmatch(r'[a-z0-9][a-z0-9-]*', suffix):
            raise ValueError('invalid deployment namespace')
        for _, deployment in pool:
            for key in ('remote_root', 'tag'):
                deployment[key] += '-' + suffix
    return pool
