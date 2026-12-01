"""Independently recount primary business decisions and evaluate frozen heads on historical groups."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tools.reports.extend_business_reward_pilot import make_population
from tools.reports.confirm_stage2_business_rewards import BoundedActor
from tools.reports.pilot_stage2_business_rewards import assemble, load


def recount(prob, truth, panel, index, threshold):
    ix = np.asarray([index[u] for u in panel['ids']])
    p = prob[ix].astype(np.float64)
    winner = p.argmax(1)
    y = truth[ix]
    matches = y == winner
    f1 = []
    for c in np.unique(y):
        f1.append(2*((y==c)&matches).sum()/((y==c).sum()+(winner==c).sum()))
    accepted = p >= threshold
    true_accepted = accepted[np.arange(len(ix)),y]
    cells = {}
    for cell, edges in panel['pairs'].items():
        a, b, c = np.array([(index[u],index[v],card) for u,v,card in edges]).T
        pa, pb = prob[a,c].astype('d'), prob[b,c].astype('d')
        ca, cb = pa >= threshold, pb >= threshold
        cells[cell] = dict(n=len(edges), both_correct=int(((ca==(truth[a]==c)) & (cb==(truth[b]==c))).sum()),
                           disagree=int((ca!=cb).sum()), gap_p90=float(np.quantile(abs(pa-pb),.9,method='inverted_cdf')))
    return dict(n=len(ix), supported=len(f1), f1=float(np.mean(f1)), correct=int(matches.sum()),
                true_accepts=int(true_accepted.sum()), false_accepts=int(accepted.sum()-true_accepted.sum()),
                negative_trials=p.size-len(ix), cells=cells)


def run(args):
    cfg = load(args.config)
    primary = load(args.report)
    assert hashlib.sha256(args.config.read_bytes()).hexdigest() == primary['config_sha256']
    params = load(Path(cfg['pilot_config']))
    torch.set_num_threads(params['threads'])
    artifact = args.artifacts/'outputs.npz'
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == primary['output_sha256']
    panels = load(args.artifacts/'panels.json')
    primary_rates = {}
    with np.load(artifact,allow_pickle=False) as raw:
        index = {u:i for i,u in enumerate(raw['ids'])}
        cal = [index[u] for u in panels['calibrate']['ids']]
        for arm, reference in primary['arms'].items():
            # Independently sort all negative-card scores and reconstruct each calibrated operating point.
            p = raw[arm][cal].astype('d')
            y = raw['gold'][cal]
            mask = np.arange(p.shape[1])!=y[:,None]
            neg = np.sort(p[mask])[::-1]
            t = np.nextafter(neg[int(len(neg)*cfg['negative_card_false_accept_budget'])], np.inf)
            assert t == reference['calibration']['threshold']
            stats = recount(raw[arm],raw['gold'],panels['confirm'],index,t)
            assert abs(stats['f1']-reference['choice_f1']) < 1e-12
            for key in ('true_accepts','false_accepts','negative_trials'):
                assert stats[key] == reference['operating'][key]
            for cell,values in stats['cells'].items():
                record = reference['operating']['cells'][cell]
                target = record['pairs_accepting_0_1_2'][2 if cell.endswith('/1') else 0] if '/' in cell else record['both_correct']
                assert values['both_correct']==target
            primary_rates[arm] = stats
    secondary,counts,groups,labels,rows,bank = make_population(args, cfg, supplemental=True)
    for phase in ('train', 'calibrate'):
        assert json.dumps(secondary[phase], sort_keys=True) == json.dumps(panels[phase], sort_keys=True)
    fresh = {groups[u] for phase in panels.values() for u in phase['ids']}
    assert not fresh.intersection(groups[u] for u in secondary['confirm']['ids'])
    data,gold,_,ids,_ = assemble(args.package,args.speech,params,secondary,labels,bank,rows)
    index = {u:i for i,u in enumerate(ids)}
    hist = {}
    pins = {}
    with torch.no_grad():
        for arm in cfg['arms']:
            if arm == 'baseline':
                p = data[0]
            else:
                model = BoundedActor(data[1].shape[1],data[2].shape[1], load(Path(cfg['actor_config'])))
                path = args.artifacts/(arm+'.pt')
                pins[arm] = hashlib.sha256(path.read_bytes()).hexdigest()
                model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                p = model(data[0].logit(),data[1],data[2]).sigmoid()
            hist[arm] = recount(p.numpy(),gold.numpy(),secondary['confirm'],index,primary['arms'][arm]['calibration']['threshold'])
    result = dict(primary=primary_rates, historical_groups=counts['confirm'], historical=hist, heads_sha256=pins)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('package','speech','annotation','speakers','cards','release','previous','config','artifacts','report','output'):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
