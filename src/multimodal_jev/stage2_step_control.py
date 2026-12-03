"""Transfer the conservative accepted Adam step from finite admission to training."""
from math import isfinite

PROBE_SCALED_ADAM = 'probe_scaled_adam'
CONTROL_FILE = 'formal-optimizer.json'


def enabled(config):
    return config.get('bucket_training', {}).get('formal_step_control') == PROBE_SCALED_ADAM


def number(value):
    return type(value) in (int, float) and isfinite(value)


def probe_scale(config, trace):
    count = config['bucket_training']['finite_updates']
    limit, tol = config['max_step_kl'], config['projection_parity']
    if type(count) is not int or count < 1 or len(trace) != count:
        raise ValueError('incomplete KL probe')
    halvings = []
    for step, row in enumerate(trace, 1):
        h, start = row['step_halvings'], row['kl_search_start']
        checks, rejected = row['kl_trace'], row['kl_prefix_rejections']
        if (row['step'] != step or type(h) is not int or type(start) is not int
                or not 0 <= start <= h <= config['max_backtracks'] or row['backtracks'] != h
                or not checks or row['kl_checks'] != len(checks)
                or len(checks) + len(rejected) != h - start + 1
                or not all(number(k) for k in checks) or row['kl'] != checks[-1]
                or not -tol <= checks[-1] <= limit or any(-tol <= k <= limit for k in checks[:-1])
                or any(not number(v['kl_lower_bound']) or v['kl_lower_bound'] <= limit + tol for v in rejected)
                or len({v['step_halvings'] for v in rejected}) != len(rejected)
                or any(type(v['step_halvings']) is not int or not start <= v['step_halvings'] < h for v in rejected)):
            raise ValueError('invalid accepted KL probe step')
        halvings.append(h)
    return 2. ** -max(halvings)


def audit_updates(config, trace, scale=None):
    for row in trace:
        if not number(row['loss']) or not number(row['norm']):
            raise ValueError('nonfinite Stage2 update')
        if scale is None:
            if not number(row['kl']) or not -config['projection_parity'] <= row['kl'] <= config['max_step_kl']:
                raise ValueError('invalid measured KL')
        elif (row['kl'] is not None or row['step_scale'] != scale
              or row['effective_lr'] != config['lr'] * scale
              or any(row[k] != 0 for k in ('kl_checks', 'backtracks', 'rank_kl_scored_rows',
                                             'rank_kl_padded_tokens', 'kl_seconds'))):
            raise ValueError('formal update differs from the probe-scaled optimizer')


def worker_scale(control, config, config_sha, source_sha):
    scale = control['step_scale']
    if (control['mode'] != PROBE_SCALED_ADAM or control['config'] != config_sha
            or control['source'] != source_sha or control['base_lr'] != config['lr']
            or not number(scale) or not 0 < scale <= 1
            or not number(control['effective_lr']) or not 0 < control['effective_lr'] == config['lr'] * scale):
        raise ValueError('formal optimizer is incompatible with the pinned training config')
    return scale
