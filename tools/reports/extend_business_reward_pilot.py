"""Evaluate proper Choice, representative membership and weak-side pair credit on source TRAIN."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from multimodal_jev.fixed_card_sampling import alternatives, identify, norm
from tools.reports.audit_business_reward_operating_points import summarize
from tools.reports.audit_choice_select_credit import read
from tools.reports.confirm_stage2_business_rewards import protected_fit
from tools.reports.pilot_stage2_business_rewards import assemble, intervals, key, load, metrics


def make_population(args, config, *, supplemental=False):
    receipt = load(args.package / 'actor/ops/tpo-collected.json')
    assert receipt['passed']
    target = args.package / 'targets'
    manifest = load(target / 'MANIFEST.json', receipt['binding']['target_sha'])
    bank = load(target / 'cards.json', manifest['files']['cards.json'])
    pool = load(args.package / 'pool/MANIFEST.json', manifest['fixed_card_select']['pool_sha256'])
    pins = pool['sources']
    source = load(args.release / 'MANIFEST.json', pins['release'])
    annotations = [json.loads(line) for line in read(args.annotation, pins['annotation']).splitlines()]
    speakers = load(args.speakers, pins['speaker_metadata'])
    cards = load(args.cards, pins['business_cards'])
    labels = manifest['candidate_ids']
    assert labels == bank['labels'] == pool['labels']
    words = defaultdict(set)
    for annotation in annotations:
        for audio in annotation['recordings']:
            words['slurp:' + audio['file']].add(norm(annotation['sentence']))
    rows = {}
    parents = {}

    def root(k):
        parents.setdefault(k, k)
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for line in read(args.release / 'learning.jsonl', source['files']['learning.jsonl']).splitlines():
        row = json.loads(line)
        uid = row['id']
        assert row['official_split'] == 'train' and row['role'] == 'learning' and uid not in rows
        nodes = [('audio', row['audio_sha256']), ('source', row['source_group'])]
        nodes.extend(('word', word) for word in sorted(words[uid]))
        roots = sorted({root(node) for node in nodes})
        for other in roots[1:]:
            parents[other] = roots[0]
        rows[uid] = row
    groups = {u: str(root(('source', row['source_group']))) for u, row in rows.items()}
    seen = set()
    for name, field, sha in config['prior_predictions']:
        previous = args.previous / name
        read(previous, sha)
        with np.load(previous, allow_pickle=False) as data:
            seen.update(data[field].tolist())
    prior_groups = {groups[u] for u in seen}
    score = args.package / 'train-score'
    scored = load(score / 'entry/full.json', load(score / 'audit.json')['full_sha256'])
    approved = {}
    for audio in scored['rows']:
        if audio['synthetic']:
            continue
        uid = audio['id']
        row = rows[uid]
        assert row['audio_sha256'] == audio['audio_sha256'] and row['intent'] == audio['intent']
        if not row['known_pending_source'] and len(words[uid]) == 1:
            approved[uid] = dict(row, text=next(iter(words[uid])), synthetic=False)
    peers = {c: card['active_peers'] for c, card in cards['cards'].items()}
    panels = {}
    counts = {}
    folds = {group: int(key(config['seed'], group), 16) % config['fold_count'] for group in set(groups.values())}
    for phase, fold_key in [('train','fit_folds'), ('calibrate','calibrate_folds'), ('confirm','confirm_folds')]:
        eligible = {u:r for u, r in approved.items() if folds[groups[u]] in config[fold_key]
                    and (phase == 'train' or groups[u] not in prior_groups)}
        if supplemental and phase == 'confirm':
            # Historical groups excluded from *all* primary roles and never used to fit this head.
            eligible = {u:r for u,r in approved.items() if groups[u] in prior_groups
                        and folds[groups[u]] not in config['fit_folds']}
        uids = sorted(eligible)
        assert uids
        pairs = defaultdict(set)
        if phase != 'calibrate':
            verified, _ = identify(eligible, annotations, speakers, pool['rules'])
            sampled, _ = alternatives(verified, peers, pool['rules'])
            for a, links in sampled.items():
                for link in links:
                    b, cell, peer = link['id'], link['cell'], link['peer']
                    label = eligible[a]['intent']
                    left, right = sorted((a, b))
                    if cell.startswith('boundary'):
                        assert peer == eligible[b]['intent'] and peer != label
                        for card in (label, peer):
                            pairs[cell].add((left, right, labels.index(card)))
                    else:
                        assert label == eligible[b]['intent']
                        pairs[cell+'/1'].add((left, right, labels.index(label)))
                        if peer and cell.startswith('exact'):
                            assert label != peer
                            pairs[cell+'/0'].add((left, right, labels.index(peer)))
        pairs = {k:sorted(v) for k,v in sorted(pairs.items())}
        panels[phase] = dict(ids=uids, choice=uids, member=uids, pairs=pairs)
        counts[phase] = dict(recordings=len(uids), groups=len({groups[u] for u in uids}),
                             roster_sha256=key(uids), relation_sha256=key(pairs), pairs={k:len(v) for k,v in pairs.items()})
    sets = [{groups[u] for u in p['ids']} for p in panels.values()]
    assert not (sets[0]&sets[1] or sets[1]&sets[2] or sets[0]&sets[2] or sets[1]&prior_groups)
    assert sets[2].issubset(prior_groups) if supplemental else sets[2].isdisjoint(prior_groups)
    counts.update(previous_recordings=len(seen), approved_recordings=len(approved), previous_groups=len(prior_groups))
    return panels, counts, groups, labels, rows, bank


def reward(prob, gold, panel, tol, weights, revision, branch):
    mass = torch.zeros_like(prob)
    if branch == 'choice':
        ix = panel['choice']
        p = prob[ix]
        row = torch.arange(len(ix))
        mass[ix] = 1 / p.numel()
        return (p.sum(1).log() - p[row, gold[ix]].log()).mean(), mass
    ix = panel['member']
    targets = torch.arange(prob.shape[1])[None, :] == gold[ix, None]
    share = weights['select_member_share']
    cost = share * (prob[ix] - targets.float()).square().mean()
    mass[ix] = share / prob[ix].numel()
    for cell, edges in panel['pairs'].items():
        i, j, c = edges.T
        weight = (1-share) * weights['pair_mass'][cell]
        p = torch.stack((prob[i,c], prob[j,c]), dim=1)
        y = torch.stack((gold[i] == c, gold[j] == c), dim=1)
        s = torch.where(y, p, 1-p)
        if cell.startswith('boundary'):
            cost = cost + weight * (1-s).square().mean()
            for end in (i, j):
                mass.index_put_((end, c), torch.full_like(p[:,0], weight/(2*len(i))), accumulate=True)
        else:
            weak = s.detach().argmin(1)
            row = torch.arange(len(i))
            cost = cost + weight * (s[row,weak] - s[row,1-weak].detach()).square().mean()
            mass.index_put_((torch.where(weak == 0, i, j), c), torch.full_like(p[:,0], weight/len(i)), accumulate=True)
    return cost, mass


def operating_point(prob, gold, ix, budget):
    mask = gold[ix, None] != np.arange(prob.shape[1])
    neg = prob[ix][mask]
    allowed = int(np.floor(len(neg) * budget))
    # The (allowed + 1)-th largest value must be rejected, also in the presence of ties.
    limit = np.partition(neg, len(neg)-1-allowed)[len(neg)-1-allowed]
    threshold = float(np.nextafter(np.float64(limit), np.inf))
    false_accepts = int(np.count_nonzero(neg.astype('d') >= threshold))
    assert false_accepts <= allowed
    return dict(threshold=threshold, negative_trials=len(neg), false_accepts=false_accepts)


def score(prob, gold, ix, config):
    truth = gold.numpy()
    calibration = operating_point(prob, truth, ix['calibrate']['member'].numpy(),
                                  config['negative_card_false_accept_budget'])
    hold = ix['confirm']
    members = hold['member'].numpy()
    p = prob.astype('d')
    threshold = calibration['threshold']
    nonmember = truth[members,None] != np.arange(p.shape[1])
    accepted = p[members] >= threshold
    edges = {key: value.numpy() for key,value in hold['pairs'].items() if not key.startswith('boundary')}
    operating = summarize(p, truth, members, edges, config['reliability_bins'], threshold)
    operating.update(false_accepts=int((accepted & nonmember).sum()), negative_trials=int(nonmember.sum()),
                     true_accepts=int((accepted & ~nonmember).sum()))
    for cell, values in hold['pairs'].items():
        if cell.startswith('boundary'):
            i, j, c = values.numpy().T
            correct = ((p[i,c] >= threshold) == (truth[i] == c)) & ((p[j,c] >= threshold) == (truth[j] == c))
            operating['cells'][cell] = dict(pairs=len(c), both_correct=int(correct.sum()))
    result = metrics(prob, gold, hold)
    result.update(calibration=calibration, operating=operating)
    return result


def decide(arms, interval, budget):
    joint, select = arms['joint'], arms['select']
    def rate(arm, cell, count):
        values = arm['operating']['cells'].get(cell)
        if not values:
            return None
        n = values['both_correct'] if count is None else values['pairs_accepting_0_1_2'][count]
        return n/values['pairs']
    pos, neg, boundary = 'exact:different/1', 'exact:different/0', 'boundary:different'
    op = joint['operating']
    return dict(choice=interval['percentile95'][0][0] > 0, positive_pair=rate(joint,pos,2)>rate(select,pos,2),
                negative_pair=rate(joint,neg,0)>=rate(select,neg,0),
                negative_gap=joint['cells'][neg]['p90']<=select['cells'][neg]['p90'],
                false_accept=op['false_accepts']/op['negative_trials']<=budget,
                boundary=rate(joint,boundary,None) is not None and rate(joint,boundary,None)>=rate(select,boundary,None))


def run(args):
    start = time.monotonic()
    config = load(args.config)
    pilot = load(Path(config['pilot_config']))
    rev = load(Path(config['actor_config']))
    assignment = load(Path(config['credit_config']))
    weights = dict(load(Path(config['reward_config'])), select_member_share=config['select_member_share'])
    torch.set_num_threads(pilot['threads'])
    panels, counts, groups, labels, rows, bank = make_population(args, config)
    print('populations', counts, flush=True)
    data, gold, ix, ids, proof = assemble(args.package, args.speech, pilot, panels, labels, bank, rows)
    train = ix['train']['member']
    remap = torch.full((len(ids),), -1, dtype=torch.long)
    remap[train] = torch.arange(len(train))
    train_panel = {k:remap[ix['train'][k]] for k in ('member', 'choice')}
    train_panel['pairs'] = {k:torch.column_stack((remap[v[:,0]], remap[v[:,1]], v[:,2]))
                            for k,v in ix['train']['pairs'].items()}
    train_data = [data[0][train], data[1][train], data[2]]
    pred = {'baseline':data[0].numpy()}
    args.artifacts.mkdir(parents=True, exist_ok=True)
    for arm in config['arms']:
        if arm == 'baseline':
            continue
        _, scale, model, history = protected_fit(train_data, gold[train], train_panel, weights, pilot, rev,
                                                  assignment, arm, {}, reward_fn=reward)
        assert np.isfinite(scale)
        with torch.no_grad():
            pred[arm] = model(data[0].logit(), data[1], data[2]).sigmoid().numpy()
        torch.save(model.state_dict(), args.artifacts / (arm+'.pt'))
        if arm == 'joint':
            credit = history
        print('fit complete',arm, flush=True)
    arms = {arm:score(prob, gold, ix, config) for arm,prob in pred.items()}
    interval = intervals(pred['select'], pred['joint'], gold, ix['confirm'], [groups[u] for u in ids], pilot)
    gates = decide(arms, interval, config['negative_card_false_accept_budget'])
    counts['confirm']['supported_labels'] = len(torch.unique(gold[ix['confirm']['choice']]))
    artifact = args.artifacts / 'outputs.npz'
    np.savez(artifact, ids=ids, gold=gold.numpy(), groups=[groups[u] for u in ids], **pred)
    (args.artifacts / 'panels.json').write_text(json.dumps(panels))
    result = dict(config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(), policies=proof,
                  population=counts, arms=arms, joint_minus_select=interval, gates=gates,
                  joint_credit=credit, output_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                  elapsed_seconds=time.monotonic()-start)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('package','speech','annotation','speakers','cards','release','previous','config','artifacts','output'):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
