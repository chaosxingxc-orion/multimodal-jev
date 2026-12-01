"""Inspect direct logit credit on the exact source TRAIN batches of a registered probe."""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_config import load_config
from tools.reports.business_routing_batch import macro, objective, selected_cells
from tools.reports.business_routing_panel import business_config


def audit(config, arm):
    root = Path(config['output'])
    prepared = json.loads((root/'prepare.json').read_bytes())
    for name, digest in prepared['files'].items():
        if file_hash(root/name) != digest:
            raise ValueError('prepared panel differs')
    registered = json.loads((root/'run.json').read_bytes())
    for key in ('arms','steps','rounds','false_accept_probability','probability_margin','reward_spec'):
        if config[key] != registered[key]:
            raise ValueError('probe definition differs')
    hold = json.loads((root/'panel.json').read_bytes())['hold_offset']
    fold, = config['rounds']
    with np.load(root/'panel.npz', allow_pickle=False) as f:
        data = {k: f[k][:hold] for k in ('gold', 'baseline')}
        data.update({k:f[k] for k in (f'hard_{fold}', f'equity_{fold}', f'replay_{fold}')})
    torch.set_num_threads(config['threads'])
    option = config['arms'][arm]
    if not option['crossed']['false_accept_cost']:
        raise ValueError('requires a registered crossed negative cost')
    counters = {}
    for scope in ('crossed_cells', 'menu_exceedances'):
        options = dict(option, crossed=dict(option['crossed'], false_accept_scope=scope))
        cfg = dict(config, arms={arm:options})
        count = Counter()
        role_derivatives = Counter()
        for step in range(config['steps']):
            h, eq, replay = macro(data, cfg, fold, step)
            if any(np.any((v < 0) | (v >= hold)) for v in (h, replay)):
                raise ValueError('training rows outside permitted population')
            keys = selected_cells(data, h, eq, replay)
            row, label = np.asarray(keys).T
            p = data['baseline'][row,label].astype(float)
            logits = torch.as_tensor(p).logit().requires_grad_()
            loss, terms = objective(logits, keys, data, h, eq, replay, cfg, arm)
            for name, term in terms.items():
                term_grad, = torch.autograd.grad(term, logits, retain_graph=True)
                role_derivatives[name] += float(term_grad.sum())
            grad, = torch.autograd.grad(loss, logits)
            if not torch.isfinite(grad).all():
                raise ValueError('non-finite gradient')
            paired = np.isin(row, h[:,:2])
            wrong = data['gold'][row] != label
            over = paired & wrong & (p > cfg['false_accept_probability'])
            low_gap = paired & wrong & (data['baseline'][row,data['gold'][row]].astype(float)-p < cfg['probability_margin'])
            g = grad.numpy()
            for name, mask in [('over_cap',over), ('below_margin',low_gap)]:
                count[name] += int(mask.sum())
                count[name+'_down'] += int(np.count_nonzero(mask & (g>0)))
                count[name+'_up'] += int(np.count_nonzero(mask & (g<0)))
            count['macro_common_logit_up'] += int(g.sum() < 0)
            count['macro_common_logit_down'] += int(g.sum() > 0)
        counters[scope] = dict(count, mean_common_offset_derivative={
            name:val/config['steps'] for name,val in role_derivatives.items()})
    return dict(panel_sha256=prepared['files']['panel.npz'], macros=config['steps'], arm=arm,
                scope='unique audio/rule cell within each TRAIN update, counted again if reused across updates',
                statistics=counters)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'local'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--arm', required=True)
    args = parser.parse_args()
    config, _ = load_config(args.config, args.local)
    print(json.dumps(audit(business_config(config), args.arm), indent=2))
