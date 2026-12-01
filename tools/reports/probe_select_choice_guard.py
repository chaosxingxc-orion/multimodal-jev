"""Train matched readout probes and measure conditional forgetting on frozen source panels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from tools.reports.check_business_reward_extension import recount
from tools.reports.confirm_stage2_business_rewards import protected_fit
from tools.reports.extend_business_reward_pilot import make_population, operating_point, reward
from tools.reports.pilot_stage2_business_rewards import assemble, key, load


def prepare(args, cfg, ext, pilot):
    panels, _, groups, labels, rows, bank = make_population(args, ext)
    secondary, _, _, _, _, _ = make_population(args, ext, supplemental=True)
    panels['historical'] = secondary['confirm']
    group_sets = [{groups[u] for u in panel['ids']} for panel in panels.values()]
    assert sum(map(len, group_sets)) == len(set.union(*group_sets))
    data, gold, ix, ids, proof = assemble(args.package, args.speech, pilot, panels, labels, bank, rows)
    assigned = {group: int(key(cfg['seed'], group), 16) % cfg['rounds'] for group in group_sets[0]}
    folds = np.array([assigned.get(groups[u], -1) for u in ids])
    return data, gold, ix, panels, ids, np.array([groups[u] for u in ids]), folds, labels, proof


def local_panel(selected, pairs, n):
    lookup = torch.full((n,), -1, dtype=torch.long)
    lookup[selected] = torch.arange(len(selected))
    out = {}
    for name, edges in pairs.items():
        first, second = lookup[edges[:,0]], lookup[edges[:,1]]
        keep = (first >= 0) & (second >= 0)
        if keep.any():
            out[name] = torch.stack((first[keep], second[keep], edges[keep,2]), dim=1)
    return dict(member=lookup[selected], choice=lookup[selected], pairs=out)


class RankingRepair:
    def __init__(self, baseline, truth, tolerance):
        self.truth = truth
        self.previously_right = baseline.argmax(1) == truth
        self.tolerance = tolerance
        self.trajectory = []

    def enabled(self, prob):
        lost = self.previously_right & (prob.argmax(1) != self.truth)
        rate = lost.sum().item() / self.previously_right.sum().item()
        enabled = rate > self.tolerance
        self.trajectory.append(dict(lost=int(lost.sum()), rate=rate, enabled=enabled))
        return enabled

    def cost(self, prob, gold, panel, tol, weights, revision, branch):
        if branch != 'choice':
            return reward(prob, gold, panel, tol, weights, revision, branch)
        rival = prob.detach().argmax(1)
        ix, = torch.where(self.previously_right & (rival != gold))
        assert len(ix)
        # Applied only on misranked rows. A linear probability gap has a corrective
        # derivative even when deterministic argmax breaks an exact tie against gold.
        mass = torch.zeros_like(prob)
        mass[ix,gold[ix]] = mass[ix,rival[ix]] = 1 / len(ix)
        return (prob[ix,rival[ix]]-prob[ix,gold[ix]]).mean(), mass


def transitions(base, prob, y, margins, labels):
    keep0 = base.argmax(1) == y
    keep1 = prob.argmax(1) == y
    lost = keep0 & ~keep1
    fixed = ~keep0 & keep1
    delta = base[np.arange(len(y)),y] - np.where(np.arange(base.shape[1])==y[:,None], -1, base).max(1)
    bins = np.searchsorted(margins,delta,side='right')
    def counts(mask):
        return dict(n=int(mask.sum()), initially_correct=int((mask&keep0).sum()),
                    lost=int((mask&lost).sum()), fixed=int((mask&fixed).sum()))
    return dict(total=counts(np.ones(len(y),bool)),
                by_gap=[counts(bins==i) for i in range(len(margins)+1)],
                by_label={labels[c]:counts(y==c) for c in np.unique(y)})


def evaluate(pred, data, truth, ix, panels, index, labels, config):
    work = operating_point(pred,truth,ix['calibrate']['member'].numpy(),config['negative_card_false_accept_budget'])
    result = {'calibration':work}
    for panel in ('confirm','historical'):
        sel = ix[panel]['member'].numpy()
        stats = recount(pred,truth,panels[panel],index,work['threshold'])
        result[panel] = dict(**stats, transitions=transitions(
            data[sel],pred[sel],truth[sel],config['margin_bin_edges'],labels))
    return result


def bootstrap(winners, truth, group_ids, config):
    prior = winners['baseline'][0] == truth
    group_names, g = np.unique(group_ids, return_inverse=True)
    n = len(group_names)
    prior_count = np.bincount(g,weights=prior,minlength=n)
    select = np.array(winners['select']) == truth
    # Reuse one multiplicity for each group across arms and all fitted heads.
    arrays = [prior_count]
    keys = []
    for arm in ('guard','repair','choice'):
        scores = np.array(winners[arm]) == truth
        change = ((~scores).mean(0) - (~select).mean(0)) * prior
        keys.append(arm)
        arrays.append(np.bincount(g, weights=change, minlength=n))
    values = np.stack(arrays, axis=1)
    rng = np.random.default_rng(config['seed'])
    samples = []
    for _ in range(config['interval_draws']):
        totals = values[rng.integers(n,size=n)].sum(0)
        samples.append(totals[1:]/totals[0])
    ci = np.quantile(samples,[.025,.975],axis=0).T
    return {k:dict(mean=float(values[:,i+1].sum()/prior.sum()), ci95=ci[i].tolist()) for i,k in enumerate(keys)}


def run(args):
    cfg = load(args.config)
    ext = load(Path(cfg['population']))
    pilot = load(Path(ext['pilot_config']))
    rev = load(Path(ext['actor_config']))
    assignment = load(Path(ext['credit_config']))
    weights = dict(load(Path(ext['reward_config'])), select_member_share=ext['select_member_share'])
    torch.set_num_threads(pilot['threads'])
    data,gold,ix,panels,ids,groups,folds,labels,proof = prepare(args,cfg,ext,pilot)
    index = {uid:i for i,uid in enumerate(ids)}
    base = data[0].numpy()
    truth = gold.numpy()
    output = dict(policy=proof,config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  baseline=evaluate(base,base,truth,ix,panels,index,labels,cfg),rounds=[])
    args.artifacts.mkdir(parents=True,exist_ok=True)
    local = {'gold':truth,'group':groups,'baseline':base,'calibrate':ix['calibrate']['member'].numpy(),
             'confirm':ix['confirm']['member'].numpy(),'historical':ix['historical']['member'].numpy()}
    for phase in ('confirm','historical'):
        for cell, edges in ix[phase]['pairs'].items():
            local[phase+'_'+cell] = edges.numpy()
    conf = ix['confirm']['choice'].numpy()
    winners = {arm:[] for arm in cfg['arms']}
    winners['baseline'] = [base[conf].argmax(1)]
    for r in range(cfg['rounds']):
        selected = torch.from_numpy(np.flatnonzero(folds==r))
        assert len(selected) and set(selected.tolist()).issubset(ix['train']['member'].tolist())
        panel = local_panel(selected, ix['train']['pairs'], len(gold))
        train_data = [data[0][selected],data[1][selected],data[2]]
        current = dict(n=len(selected),groups=len(set(groups[selected.numpy()])),
                       train_roster_sha256=key([ids[i] for i in selected]), arms={})
        for arm in cfg['arms']:
            fn = reward
            gate = None
            trace = None
            if arm in ('guard','repair'):
                repair = RankingRepair(train_data[0],gold[selected],cfg['trigger_forgetting_rate'] if arm=='guard' else 0.)
                gate, fn, trace = repair.enabled, repair.cost, repair.trajectory
            _, _, model, history = protected_fit(train_data,gold[selected],panel,weights,pilot,rev,assignment,
                'select' if arm=='select' else 'joint',{},reward_fn=fn,choice_enabled=gate)
            with torch.no_grad():
                prob = model(data[0].logit(),data[1],data[2]).sigmoid().numpy()
            current['arms'][arm] = evaluate(prob,base,truth,ix,panels,index,labels,cfg)
            current['arms'][arm]['additional_updates'] = len(history)
            if trace is not None:
                assert sum(row['enabled'] for row in trace)==len(history)
                current['arms'][arm]['training_trace'] = trace
            local[f'{arm}_{r}'] = prob
            winners[arm].append(prob[conf].argmax(1))
        output['rounds'].append(current)
        print('finished round',r+1,len(selected),flush=True)
    output['forgetting_delta_vs_select'] = bootstrap(winners,truth[conf],groups[conf],cfg)
    artifact = args.artifacts/'predictions.npz'
    np.savez(artifact,**local)
    output['prediction_sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('package','speech','annotation','speakers','cards','release','previous','config','artifacts','output'):
        parser.add_argument(name,type=Path)
    run(parser.parse_args())
