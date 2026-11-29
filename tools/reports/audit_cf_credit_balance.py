"""Replay per-anchor output gradients at initialization on a scored rule panel and the ordinary TRAIN view."""
import argparse
import json
from pathlib import Path

import torch

from multimodal_jev.context_counterfactual_rl import PairReward, expected_pair_reward
from multimodal_jev.context_tpo_probability_gap import probability_gap
from multimodal_jev.context_tpo_rewards import projection
from tools.reports.measure_cf_train_credit import load, sha


def ordinary(c, root):
    manifest = load(root/'MANIFEST.json', c['ordinary_manifest_sha256'])
    files = manifest['files']
    rows = sorted(load(root/'rows.json', files['rows.json']).values(), key=lambda r: r['index'])
    for name in ('targets.pt','reference.pt'):
        if sha(root/name) != files[name]:
            raise ValueError('ordinary targets or reference changed')
    reference = torch.load(root/'reference.pt', weights_only=True, map_location='cpu')
    targets, = torch.load(root/'targets.pt', weights_only=True, map_location='cpu').unbind()
    if (list(range(len(rows))) != [r['index'] for r in rows] or reference.shape != targets.shape
            or reference.shape != (manifest['recordings'], len(manifest['candidate_ids']))):
        raise ValueError('ordinary row binding differs')
    gold = torch.tensor([r['gold'] for r in rows])
    rival = torch.tensor([r['competitor'] for r in rows])
    index = torch.arange(len(rows))
    gap = reference[index,gold] - reference[index,rival]
    if not torch.allclose(gap,torch.tensor([r['ref_gap'] for r in rows]),rtol=0,atol=1e-6):
        raise ValueError('ordinary stored probabilities differ from anchor identity')
    z = reference.logit().requires_grad_()
    real = torch.ones(len(rows), dtype=torch.bool)
    penalty,_,_ = probability_gap(z,targets,gold,rival,real,manifest['probability_gap'])
    loss = projection(z,targets) + penalty
    grad, = torch.autograd.grad(loss.sum(), z)
    return dict(policy_id=manifest['source_policy'], view_sha256=c['ordinary_manifest_sha256'],
                recordings=len(rows), decisions=reference.numel(), mean_loss=loss.mean().item(),
                mean_anchor_l1=grad.abs().sum(-1).mean().item(),
                strata={label:sum(r['stratum']==label for r in rows) for label in sorted({r['stratum'] for r in rows})})


def checked_scores(c, config_path, panel_path, scores_path):
    panel = json.loads(panel_path.read_bytes())
    scores = json.loads(scores_path.read_bytes())
    if (scores['config_sha256'] != sha(config_path) or scores['panel_sha256'] != sha(panel_path)
            or panel['config_sha256'] != scores['config_sha256'] or scores['policy_id'] != c['policy_id']
            or not scores['cpu_fp32_eager']):
        raise ValueError('scores are not bound to this TRAIN panel and checkpoint')
    expected = {r['id']:(r,g) for g in panel['groups'] for r in g['rows']}
    records = scores['records']
    if len(records)!=len(expected) or {r['id'] for r in records}!=set(expected):
        raise ValueError('incomplete or repeated audio')
    for v in records:
        r,g = expected[v['id']]
        if (v['group']!=r['group'] or v['edge']!=g['edge'] or v['role']!=r['role']
                or v['y']!=[r['role'] in world for world in c['worlds']]
                or len(v['z'])!=len(c['worlds']) or len(set(v['tokens']))!=len(c['worlds'])):
            raise ValueError('invalid score group')
    z = torch.tensor([v['z'] for v in records],dtype=torch.float64)
    y = torch.tensor([v['y'] for v in records])
    if not torch.isfinite(z).all(): raise ValueError('nonfinite policy scores')
    return z,y


def analyze(c, z, y, weights):
    # One fixed number of groups per anchor in this CPU panel.
    pairs = torch.tensor(c['pairs'])
    paired = z[:,pairs].clone().requires_grad_()
    labels = y[:,pairs]
    flat = paired.reshape(-1,2)
    spec = PairReward(member=weights['member'],both=weights['both'],reference_kl=c['reference_kl'],
                      brier=weights['brier'])
    loss, terms = expected_pair_reward(flat, flat.detach(), labels.reshape(-1,2), spec)
    grad, = torch.autograd.grad(loss.sum(), paired)
    s = torch.where(labels, paired.detach(), -paired.detach()).sigmoid()
    correct = s > 0.5  # fixed diagnostic cut, never a harness calibration
    member = spec.member * s*(1-s)/2
    brier = spec.brier * (1-s)*s*(1-s)
    joint = spec.both * s.flip([-1])*s*(1-s)
    if not torch.allclose(grad, (member+brier+joint)*(1-2*labels.double())):
        raise ValueError('component credits do not reproduce autograd')
    # Repeated worlds share the same policy output, sum their adjoints before measuring L1.
    grad_world = torch.zeros_like(z)
    for j,(left,right) in enumerate(c['pairs']):
        grad_world[:,left] += grad[:,j,0]/len(pairs)
        grad_world[:,right] += grad[:,j,1]/len(pairs)
    total=grad.abs().sum()
    reward=terms['expected_reward'].reshape(grad.shape[:2])
    masks={'both':correct.all(-1),'one':correct.sum(-1)==1,'neither':~correct.any(-1)}
    flip=labels[:,:,0]!=labels[:,:,1]
    right_order = ((paired.detach()[:,:,1]-paired.detach()[:,:,0])*(labels[:,:,1].double()-labels[:,:,0].double()))>0
    def bucket(mask):
        return dict(n=int(mask.sum()),reward=float(reward[mask].mean()) if mask.any() else None,
                    l1=float(grad.abs().sum(-1)[mask].mean()) if mask.any() else None)
    n_correct = correct.sum(-1).flatten()
    ordered = n_correct[:, None] > n_correct[None, :]
    delta = reward.flatten()[:, None] - reward.flatten()[None, :]
    concordance = float(((delta[ordered] > 0).double() + .5*(delta[ordered] == 0)).mean()) if ordered.any() else None
    # Regime where a more reliable partner or a higher common probability can inflate the reward.
    # Max attainable utility for this grid differs; normalized mean scores are only within-policy descriptives.
    return dict(name=weights['name'],mean_anchor_l1=grad_world.abs().sum(-1).mean().item(),
                mean_reward=reward.mean().item(),term_credit={k:float(v.sum()/total) for k,v in
                [('member',member),('both',joint),('brier',brier)]},
                weight_of_wrong_sides=float(grad.abs()[~correct].sum()/total),
                reward_concordance_with_number_correct=concordance,
                comparable_group_pairs=int(ordered.sum()),
                by_correctness={k:bucket(mask) for k,mask in masks.items()},
                by_direction={k:bucket(mask) for k,mask in [('flip_fail',flip & ~right_order),
                    ('flip_pass',flip & right_order),('hold_true',~flip & labels[:,:,0]),('hold_false',~flip & ~labels[:,:,0])]},
                min_signed_credit=grad.abs().min().item())


def report(c,a, fixed=None):
    base = ordinary(c,a.view)
    z,y=checked_scores(c,a.config,a.panel,a.scores)
    candidates = [analyze(c,z,y,w) for w in c['reward_grid']]
    # Eliminate a reward for a different deployment utility, then maximize secondary proper-score
    # weight under the registered primary credit floor. This is selection on training data only.
    valid=[(w,r) for w,r in zip(c['reward_grid'],candidates,strict=True)
           if w['both']==0 and r['term_credit']['member']>=c['minimum_member_credit']]
    weights,selected=(max(valid,key=lambda wr:wr[0]['brier']) if fixed is None
                      else next(wr for wr in valid if wr[0]['name']==fixed[0]))
    def shares(r):
        return {str(v):v*r['mean_anchor_l1']/(base['mean_anchor_l1']+v*r['mean_anchor_l1'])
                for v in c['loss_weight_grid']}
    mixture=shares(selected)
    chosen=(max(float(v) for v,s in mixture.items() if s<=c['cf_gradient_share_budget'])
            if fixed is None else fixed[1])
    by_family={}
    n=c['recordings_per_class']*3
    # Panel order is verified explicitly before family diagnostics.
    records=json.loads(a.scores.read_bytes())['records']
    for edge in sorted({tuple(row['edge']) for row in records}):
        ix=[i for i,row in enumerate(records) if tuple(row['edge'])==edge]
        if len(ix)!=n: raise ValueError('unexpected family population')
        r=analyze(c,z[ix],y[ix],weights)
        by_family[' / '.join(edge)]={'mean_anchor_l1':r['mean_anchor_l1'],'member_credit':r['term_credit']['member'],
                                    'cf_share':shares(r)[str(chosen)]}
    return dict(schema='source-train-credit-evidence-v2',policy_id=c['policy_id'],ordinary=base,
                source_panel=dict(recordings=len(z),worlds=z.numel(),groups=len(z)*len(c['pairs']),panels_sha256=sha(a.panel),
                    scores_sha256=sha(a.scores),config_sha256=sha(a.config),
                    score_range=[float(z.sigmoid().min()),float(z.sigmoid().max())]),
                candidates=candidates,selected=weights,mixture_grid=mixture,by_family=by_family,
                cf_weight=chosen,cf_gradient_share=mixture[str(chosen)],previous_cf_share=shares(candidates[0])['0.2'])


def replicated_report(primary, other):
    runs=[(json.loads(a.config.read_bytes()),a) for a in (primary,other)]
    first,second=[report(c,a) for c,a in runs]
    c=runs[0][0]
    if any(c[k]!=runs[1][0][k] for k in ('reward_grid','minimum_member_credit','loss_weight_grid',
            'cf_gradient_share_budget','reference_kl','policy_id','ordinary_manifest_sha256','pairs','worlds')):
        raise ValueError('incompatible replication protocol')
    ids=[{r['id'] for r in json.loads(a.scores.read_bytes())['records']} for _,a in runs]
    if ids[0]&ids[1]: raise ValueError('recording repeated across panels')
    valid=[]
    for w,l,r in zip(c['reward_grid'],first['candidates'],second['candidates'],strict=True):
        if w['both']==0 and min(l['term_credit']['member'],r['term_credit']['member'])>=c['minimum_member_credit']:
            valid.append((w,l,r))
    w,l,r=max(valid,key=lambda wr:wr[0]['brier'])
    a_norm=first['ordinary']['mean_anchor_l1']
    cf_norm=max(l['mean_anchor_l1'],r['mean_anchor_l1'])
    weight=max(v for v in c['loss_weight_grid'] if v*cf_norm/(a_norm+v*cf_norm)<=c['cf_gradient_share_budget'])
    first,second=[report(s,a,(w['name'],weight)) for s,a in runs]
    first['human_replication']=second
    return first


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('config','view','panel','scores','output'):p.add_argument('--'+k,type=Path,required=True)
    for k in ('config','panel','scores'):p.add_argument('--replication-'+k,type=Path)
    a=p.parse_args()
    c=json.loads(a.config.read_bytes());torch.set_num_threads(c['cpu_threads'])
    replication=[a.replication_config,a.replication_panel,a.replication_scores]
    if any(replication) and not all(replication):
        p.error('replication requires config, panel and scores')
    result=(replicated_report(a,argparse.Namespace(config=replication[0],panel=replication[1],
             scores=replication[2],view=a.view)) if all(replication) else report(c,a))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
