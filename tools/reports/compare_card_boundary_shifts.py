"""Measure probability changes on wrong cards that explicitly contrast the gold intent."""
import argparse
from pathlib import Path

import numpy as np

from multimodal_jev.evaluation_holdout import selected
from tools.reports.build_transfer_holdouts import write
from tools.reports.compare_stage1_card_runs import observations
from tools.reports.report_card_overlay_errors import load


def measure(labels, truth, old, new, peers):
    """For each recording compare fixed inbound peers to other wrong cards, without ranking either set."""
    population = {r['id'] for r in truth}
    if (not labels or len(set(labels)) != len(labels) or set(peers) != set(labels)
            or any(k in v or set(v)-set(labels) for k,v in peers.items())
            or not population or len(population) != len(truth) or not population <= old.keys()
            or population != new.keys() or any(r['gold'] not in labels for r in truth)):
        raise ValueError('mismatched frozen menu or recording IDs')
    by_class = {}
    for label in labels:
        rows = [r['id'] for r in truth if r['gold']==label]
        if not rows:
            continue
        inbound = [i for i,k in enumerate(labels) if label in peers[k]]
        other = [i for i,k in enumerate(labels) if k!=label and i not in inbound]
        if not inbound or not other:
            continue
        left = np.array([old[k] for k in rows], dtype=float)
        right = np.array([new[k] for k in rows], dtype=float)
        if (left.shape != (len(rows),len(labels)) or right.shape != left.shape
                or any(not np.isfinite(a).all() or np.min(a)<0 or np.max(a)>1 for a in (left,right))):
            raise ValueError('incomplete raw probabilities')
        dif = right-left
        def stats(cols):
            return dict(before=float(left[:,cols].mean()), after=float(right[:,cols].mean()),
                        change=float(dif[:,cols].mean()))
        exposed = stats(inbound)
        control = stats(other)
        by_class[label] = dict(recordings=len(rows), inbound=len(inbound), other=len(other),
                               mention=exposed, other_wrong=control, gold=stats([labels.index(label)]),
                               difference=exposed['change']-control['change'])
    if not by_class:
        raise ValueError('no class with both wrong-card groups')
    entries=list(by_class.values())
    def summary(weights):
        def mean(values):
            return float(np.average(values,weights=weights))
        return {**{k:{field:mean([r[k][field] for r in entries]) for field in ('before','after','change')}
                   for k in ('mention','other_wrong','gold')}, 'difference':mean([r['difference'] for r in entries])}
    return dict(population=len(truth),eligible_recordings=sum(x['recordings'] for x in entries),
                eligible_classes=len(entries),positive_class_contrasts=sum(x['difference']>0 for x in entries),
                recording_average=summary([r['recordings'] for r in entries]), class_average=summary(None),
                classes=by_class)


def run(config, spec, panel, peer_config, side):
    """Use the paired study's score and plan pins. Admission rules must be independent of predicted winners."""
    if side not in ('left','right'):
        raise ValueError('expected left or right arm of the registered comparison')
    panel_spec = spec['panels'][panel]
    index = ('left','right').index(side)
    arm, base = spec['runs'][panel_spec['runs'][index]], spec['originals'][index]
    where=Path(arm['run'])
    score=load(where/'ops/score-collected.json',arm['score_sha256'])
    archive=load(Path(base['metrics']['path']),base['metrics']['sha256'])
    endpoint=score['datasets'][panel]['arms']['stage1']['policy_id']
    seal=score['seals'][panel]
    if endpoint!=arm['policy_id'] or archive['datasets'][panel]['arms']['stage1']['policy_id']!=endpoint or archive['seals'][panel]!=seal:
        raise ValueError('not a same-policy same-seal comparison')
    root=Path(panel_spec['seal_root'])
    manifest=load(root/'MANIFEST.json',seal)
    def sealed(rel):
        return load(root/rel,manifest['files'][rel])
    labels=sealed('inference/'+panel+'/panel.json')['candidate_ids']
    truth=selected(sealed('scoring/'+panel+'/targets.json'),panel_spec.get('roster'),key=lambda t:t['id'])
    provenance=load(Path(peer_config['path']),peer_config['sha256'])
    if peer_config['kind']=='slurp_train_bank':
        peers={k:[x for x in provenance['cards'][k]['active_peers'] if x in labels] for k in labels}
    elif peer_config['kind']=='minds_train_rules':
        peers={k:[r['peer'] for r in provenance[k]['boundaries']] for k in labels}
    else:
        raise ValueError('unknown directional peer source')
    newplan=score['replica_audit']['plan_sha256']
    identity,new=observations(Path(arm['archive']),panel,newplan,endpoint,seal,config['io_workers'])
    _,old=observations(Path(base['archive']),panel,base['plan_sha256'],endpoint,seal,config['io_workers'])
    if identity.get('test_roster_sha256') != (panel_spec.get('roster') or {}).get('sha256'):
        raise ValueError('wrong held-out roster')
    return dict(metrics=measure(labels,truth,old,new,peers),endpoint=endpoint,peer_sha256=peer_config['sha256'],
                score_sha256=arm['score_sha256'],new_plan=newplan,old_plan=base['plan_sha256'],seal=seal)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    parser.add_argument('study',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    config,spec=load(args.config),load(args.study)
    write(args.output,{p:{side:run(config,spec,p,peers,side) for side in config['sides']}
                       for p,peers in config['panels'].items()})
