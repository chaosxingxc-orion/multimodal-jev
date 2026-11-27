"""Classify every strict source error, and reconstruct all paired evaluation outcomes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import ceil
from tempfile import NamedTemporaryFile
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from multimodal_jev.local_runtime_storage import LOCAL_FILESYSTEMS, mount_for
from multimodal_jev.frozen_probability import reference_logits, transform
from multimodal_jev.local_config import load_config
from tools.reports.build_membership_tpo import checked, read
from tools.reports.decision_source_evidence import annotations, components
from tools.reports.review_stage2_gap import roster


def outcomes(config, policy):
    receipt=read(checked(Path(config['formal_b_score']), config['formal_b_score_sha']))
    result={}
    for name, dataset in receipt['datasets'].items():
        if 'stage1' not in dataset.get('paired',{}):
            result[name]={'paired_transition_available':False}
            continue
        parent, endpoint=(dataset['arms'][arm] for arm in ('stage1','tpo'))
        if parent['policy_id']!=policy or endpoint['queries']!=parent['queries']:
            raise ValueError('different endpoint or population')
        n=parent['queries']
        wrong=[n-round(a['top1_accuracy']*n) for a in (parent,endpoint)]
        transitions=dataset['paired']['stage1']
        fixed, lost=transitions['fixed'],transitions['regressed']
        if wrong[0]-fixed+lost!=wrong[1]:
            raise ValueError('incomplete paired evaluation transitions')
        result[name]=dict(population=n,reference_errors=wrong[0],endpoint_errors=wrong[1],fixed=fixed,
                          persistent=wrong[0]-fixed,new_errors=lost, endpoint_policy=endpoint['policy_id'])
    return result


def target_fit(scores, gold, hard, spec, config):
    """Gold-aware score-space calculation on every original error."""
    rho = (1 + config['minimum_target_probability_gap']) / 2
    mask = F.one_hot(gold, scores.shape[1]).bool()
    q = transform(reference_logits(scores, spec), spec).sigmoid()
    deficit = q.masked_fill(mask, -torch.inf).amax(1) - q.gather(1, gold[:, None])[:, 0]
    if not torch.equal(deficit > 0, hard):
        raise ValueError('calibrated scores change the frozen error population')
    g = deficit[hard]
    thresholds = (g / (rho * (1 + g))).sort().values
    count = ceil(config['strict_repair_goal'] * len(g))
    critical = thresholds[count - 1]
    return dict(required_fixes=count, allowed_failures=len(g)-count, rho=rho,
                path='q(t)=(1-t)*q0+t*((1-rho)*q0+rho*Y), float64',
                median_strictly_above=float(thresholds.median()),
                goal_strictly_above=float(critical), hardest_strictly_above=float(thresholds[-1]),
                below_goal_threshold=int((thresholds < critical).sum()),
                equal_goal_threshold=int((thresholds == critical).sum()),
                min_target_gap=float((rho-(1-rho)*g).min()))


def publish_graph(lines, path):
    mount = mount_for(path, Path('/proc/self/mountinfo').read_text())
    if mount['filesystem'] not in LOCAL_FILESYSTEMS:
        raise ValueError('private graph requires local persistent storage')
    if path.exists():
        if path.read_bytes() == b''.join(lines):
            return
        raise FileExistsError('refusing to replace different graph: ' + str(path))
    with NamedTemporaryFile(mode='wb', dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            tmp.writelines(lines)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def monotone_calibration_bound(rows, errors, scores, components, component_labels):
    """Disjoint impossibility witnesses for arbitrary nondecreasing per-card readouts."""
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    groups = defaultdict(list)
    for key in errors:
        row = rows[key]
        if len(component_labels[components[key]]) == 1:
            groups[row['gold'],row['competitor'],row['synthetic']].append(key)
    # One designated rival per strict error: disjoint label-pair and source-type buckets.
    table = scores.numpy()
    matched, pair_count, used = 0, 0, set()
    signature = hashlib.sha256()
    for (a,b,synth), left in sorted(groups.items()):
        if a >= b or (b,a,synth) not in groups:
            continue
        right = groups[b,a,synth]
        x = np.array([rows[k]['index'] for k in left])
        y = np.array([rows[k]['index'] for k in right])
        # On card a, wrong audio y is at least as high as x, and conversely on b.
        bad = ((table[x,a,None] <= table[y,a]) & (table[x,b,None] >= table[y,b]))
        pair_count += int(bad.sum())
        assignment = maximum_bipartite_matching(csr_matrix(bad),perm_type='column')
        for ix, j in enumerate(assignment):
            if j < 0:
                continue
            l,r = left[ix],right[j]
            if (not bad[ix,j] or l in used or r in used or components[l]==components[r]):
                raise ValueError('invalid disjoint obstruction')
            used.update((l,r))
            signature.update((l+'\t'+r+'\n').encode())
            matched += 1
    return dict(disjoint_pairs=matched, eligible_contradictory_pairs=pair_count,
                strict_errors=len(errors), per_card_monotone_max_strict_repairs=len(errors)-matched,
                matched_pair_sha256=signature.hexdigest())


def census(c, source, graph_path=None, cohort_path=None):
    torch.set_num_threads(c['cpu_threads'])
    root,man,rows=roster(c,'pool')
    _,vm,view=roster(c,'view')
    if vm['pool_manifest_sha256']!=c['pool_sha256'] or vm['candidate_ids']!=man['candidate_ids'] or not view.keys() <= rows.keys() or vm['source_policy']!=man['source_policy']:
        raise ValueError('different source or menu')
    cal=read(checked(root/'calibration.json',man['files']['calibration.json']))
    if len({r['id'] for r in cal}) != len(cal) or any(r['id'] in rows for r in cal):
        raise ValueError('duplicate calibration identity')
    universe=dict(rows)
    universe.update({r['id']:dict(intent=r['intent'],group=r['source_group'],audio_sha256=r['audio_sha256']) for r in cal})
    ann=annotations(source['annotations'],universe.keys())
    comp=components(universe,ann)
    if {comp[k] for k in rows} & {comp[r['id']] for r in cal}:
        raise ValueError('calibration overlap in source components')
    order=sorted(rows,key=lambda k:rows[k]['index'])
    labels=man['candidate_ids']
    scores=torch.load(checked(root/'reference.pt',man['files']['reference.pt']),map_location='cpu',weights_only=True)
    if scores.shape != (len(order),len(labels)) or not ((scores>0)&(scores<1)).all():
        raise ValueError('incomplete source scores')
    gold=torch.tensor([rows[k]['gold'] for k in order])
    mark=F.one_hot(gold,len(labels)).bool()
    correct=scores.gather(1,gold[:,None])
    top, rival=scores.masked_fill(mark,-torch.inf).max(1)
    gap=correct[:,0]-top
    strict=gap<0
    num_above=(scores>correct).sum(1).tolist()
    num_tied=((scores==correct)&~mark).sum(1).tolist()
    status=gap.sign().tolist()
    rivals=rival.tolist()
    text={}
    twins=defaultdict(list)
    intents=defaultdict(set)
    for k in order:
        forms={a[0] for a in ann[k]}
        if len(forms)!=1:
            raise ValueError('ambiguous official text for one recording')
        text[k]=forms.pop()
        r=rows[k]
        twins[text[k],r['gold']].append(k)
        intents[comp[k]].add(r['gold'])
        if r['intent']!=labels[r['gold']] or r['competitor']!=rivals[r['index']]:
            raise ValueError('card or row ordering differs')
    errors=[order[idx] for idx in torch.where(strict)[0].tolist()]
    if set(errors)!={k for k,r in view.items() if r['stratum']=='rank_error'}:
        raise ValueError('missed reference errors')
    partners=defaultdict(list)
    reverse=defaultdict(list)
    for k in sorted(view):
        r=rows[k]
        if len(intents[comp[k]])==1:
            partners[r['synthetic'],r['gold']].append(k)
            if status[r['index']]<0:
                reverse[r['synthetic'],r['gold'],r['competitor']].append(k)
    by_rank=defaultdict(Counter)
    profiles=Counter()
    dirs=Counter()
    edges=Counter()
    degrees=Counter()
    distinct_components=defaultdict(set)
    label_errors=Counter()
    cross=Counter()
    graph_lines = []
    cohort_lines = []
    paired_signs = defaultdict(Counter)
    for k in errors:
        r=rows[k]
        a,b=r['gold'],r['competitor']
        i=r['index']
        level='one_above' if num_above[i]==1 else 'two_above' if num_above[i]==2 else 'three_or_more_above'
        row=by_rank[level]
        row['all']+=1
        row['additional_tied_rivals']+=bool(num_tied[i])
        row['synthetic' if r['synthetic'] else 'real']+=1
        mixed=len(intents[comp[k]])>1
        peers=[j for j in twins[text[k],a] if rows[j]['audio_sha256']!=r['audio_sha256']]
        evidence=('mixed_component' if mixed else 'no_replica' if not peers else 'replica_correct'
                  if any(status[rows[j]['index']]>0 for j in peers) else 'replicas_never_strict_correct')
        row[evidence]+=1
        profiles[evidence]+=1
        dirs[a,b]+=1
        label_errors[labels[a]]+=1
        distinct_components[level].add(comp[k])
        if mixed:
            edge='mixed_component'
        else:
            candidates=reverse.get((r['synthetic'],b,a),[])
            edge='reciprocal' if candidates else 'other_rival'
            candidates=candidates or partners.get((r['synthetic'],b),[])
            if not candidates:
                edge='no_in_view_rival'
            else:
                # Equal chance per source, then per recording, via frozen hash.
                # Lists contain pure components of b, hence exclude the anchor component of a.
                def key(*parts):
                    return hashlib.sha256((':'.join(map(str,(c['graph_seed'],k,*parts)))).encode()).digest()
                groups=defaultdict(list)
                for j in candidates:
                    groups[comp[j]].append(j)
                group=min(groups,key=lambda g:key(*g))
                partner=min(groups[group],key=lambda j:key(j))
                if comp[k]==comp[partner] or rows[partner]['gold']!=b or rows[partner]['synthetic']!=r['synthetic']:
                    raise ValueError('invalid partner')
                graph_lines.append((k+'\t'+partner+'\n').encode())
                j = rows[partner]['index']
                margins = (float(scores[i, a] - scores[j, a]), float(scores[j, b] - scores[i, b]))
                signs = tuple('wrong' if v < 0 else 'tied' if v == 0 else 'correct' for v in margins)
                paired_signs[edge]['/'.join(signs)] += 1
                degrees[partner]+=1
        row[edge+'_edge']+=1
        edges[edge]+=1
        cross[evidence+'/'+edge]+=1
        cohort_lines.append(('\t'.join([k,level,evidence,edge,'synthetic' if r['synthetic'] else 'real'])+'\n').encode())
    errors_total=len(errors)
    if sum(profiles.values())!=errors_total or sum(edges.values())!=errors_total:
        raise ValueError('incomplete census')
    bias_lower=sum(min(n,dirs[b,a]) for (a,b),n in dirs.items() if a<b)
    def collisions(identities):
        # Each id class admits at most one winning label for any deterministic head.
        groups = defaultdict(Counter)
        for k, identity in zip(errors, identities, strict=True):
            groups[identity][rows[k]['gold']] += 1
        return dict(distinct_input_keys=len(groups), conflicting_keys=sum(len(v)>1 for v in groups.values()),
                    must_leave=sum(sum(v.values()) - max(v.values()) for v in groups.values()))
    hard_keys = dict(audio_hash=collisions(rows[k]['audio_sha256'] for k in errors),
                     full_reference_vector=collisions(scores[rows[k]['index']].numpy().tobytes() for k in errors))
    proof = target_fit(scores, gold, strict, vm['membership_objective']['scale'], c)
    evaluation = outcomes(c, man['source_policy'])
    graph_sha = hashlib.sha256(b''.join(graph_lines)).hexdigest()
    if graph_sha != c['graph_sha256']:
        raise ValueError('partner graph differs from the reviewed design')
    if cohort_path is not None:
        publish_graph(cohort_lines, cohort_path)
    if graph_path is not None:
        publish_graph(graph_lines, graph_path)
    return dict(cohort_sha256=hashlib.sha256(b''.join(cohort_lines)).hexdigest(),monotone_calibration_bound=monotone_calibration_bound(rows,errors,scores,comp,intents),
                original_error_input_collisions=hard_keys,pool=c['pool_sha256'],view=c['view_sha256'],annotation_shas=[a['sha256'] for a in source['annotations']],
                rows=len(rows), strict_errors=errors_total,ties=status.count(0),strict_correct=status.count(1),
                ranks=by_rank,replica_evidence=profiles,graph=edges,source_components_per_rank={k:len(v) for k,v in distinct_components.items()},
                distinct_error_sources=len({comp[k] for k in errors}),labels_with_errors=len(label_errors),
                gold_label_frequencies=dict(label_errors.most_common()),directed_label_pairs=len(dirs),
                per_class_bias_must_leave_at_least=bias_lower,confusion_pairs={labels[a]+' -> '+labels[b]:n for (a,b),n in dirs.most_common()},
                target_fit_geometry=proof,graph_reference_directions=paired_signs,graph_sha256=graph_sha,unique_partners=len(degrees),max_partner_degree=max(degrees.values()),
                replica_by_partner=cross,formal_b_score_sha=c['formal_b_score_sha'],datasets=evaluation)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('config','source','local'):
        p.add_argument(name)
    p.add_argument('--edges-out', type=Path, help='private anchor/partner TSV on local storage')
    p.add_argument('--cohorts-out', type=Path, help='private strict-error cohorts on local storage')
    a=p.parse_args()
    get=lambda f:load_config(f,a.local)[0]
    print(json.dumps(census(get(a.config),get(a.source),a.edges_out,a.cohorts_out),indent=2,allow_nan=False))
