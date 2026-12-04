"""Score paired raw candidate probabilities against a frozen audio roster."""
import math
from pathlib import Path

import numpy as np

from multimodal_jev.paired_event_decisions import compare
from multimodal_jev.evaluation_holdout import selected
from tools.reports.run_native_seal_endpoint import bound


def boundary_metrics(ids, gold, probabilities, peers):
    """Count ties separately; only peers present in this evaluation panel can compete."""
    if not set(ids) <= peers.keys():
        raise ValueError('evaluation labels absent from the frozen boundary catalog')
    eligible = strict_wins = ties = 0
    gap_sum = 0.
    for i, label in enumerate(ids):
        competitors = [j for j, other in enumerate(ids) if other in peers[label]]
        if not competitors:
            continue
        rows = probabilities[gold == i]
        if not len(rows):
            continue
        gaps = rows[:, i] - rows[:, competitors].max(1)
        eligible += len(rows)
        strict_wins += int((gaps > 0).sum())
        ties += int((gaps == 0).sum())
        gap_sum += float(gaps.sum())
    return dict(population=len(gold), eligible=eligible, strict_wins=strict_wins, ties=ties,
                losses=eligible-strict_wins-ties, mean_raw_probability_gap=gap_sum/eligible if eligible else None)


def score_panel(cache, jobs, predictions, protocol, *, thresholds=None):
    root = Path(cache["seal"]["root"])
    seal = bound(dict(path=root / "MANIFEST.json", sha256=cache["seal"]["sha256"]))
    dataset = cache["dataset"]
    rel = f"scoring/{dataset}/targets.json"
    targets = bound(dict(path=root / rel, sha256=seal["files"][rel]))
    ids = [q.id for q in jobs[0][2].questions]
    if (seal["target_tuning_allowed"] is not False or len(targets) != seal["datasets"][dataset]["recordings"]
            or len(ids) != seal["datasets"][dataset]["candidates"]):
        raise ValueError("complete sealed scoring panel required")
    targets = selected(targets, cache.get("test_roster"), key=lambda t:t["id"])
    for (name, row, request), target in zip(jobs, targets, strict=True):
        if (name != dataset or any(row[k] != target[k] for k in ("id", "audio_sha256"))
                or [q.id for q in request.questions] != ids or target["gold"] not in ids):
            raise ValueError("scoring identity differs")
    gold = np.array([ids.index(row["gold"]) for row in targets])
    rows = {}
    values = {}
    winners = {}
    for arm, (records, policy) in predictions.items():
        if set(records) != {row["id"] for row in targets}:
            raise ValueError("prediction population differs from the seal")
        probs = np.array([records[t["id"]]["prob"] for t in targets], dtype=float)
        if probs.shape != (len(targets), len(ids)) or not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any():
            raise ValueError("complete finite probability matrix required")
        winner, confidence = probs.argmax(axis=1), probs.max(axis=1)
        actual = np.arange(len(ids)) == gold[:, None]
        hit = winner == gold
        nll = -np.log(np.maximum(np.where(actual, probs, 1-probs), np.finfo(float).tiny))
        brier = (probs-actual)**2
        sample = np.arange(len(targets))
        wrong = np.where(actual, -1, probs).max(axis=1)
        bins = []
        bounds = protocol["confidence_bins"]
        if bounds != sorted(set(bounds)) or bounds[0] != 0 or bounds[-1] != 1:
            raise ValueError("frozen confidence bounds required")
        for index, (lower, upper) in enumerate(zip(bounds, bounds[1:])):
            mask = (confidence >= lower) & ((confidence <= upper) if index == len(bounds)-2 else (confidence < upper))
            bins.append(dict(lower=lower, upper=upper, recordings=int(mask.sum()),
                             accuracy=float(hit[mask].mean()) if mask.any() else None))
        metric = dict(policy_id=policy, queries=len(targets), top1_accuracy=float(hit.mean()),
                      mean_top1_probability=float(confidence.mean()), candidate_nll=float(nll.mean()),
                      positive_nll=float(nll[actual].mean()), negative_nll=float(nll[~actual].mean()),
                      candidate_brier=float(brier.mean()), positive_brier=float(brier[actual].mean()),
                      negative_brier=float(brier[~actual].mean()),
                      mean_gold_probability=float(probs[sample, gold].mean()),
                      mean_strongest_wrong_probability=float(wrong.mean()),
                      mean_gold_minus_strongest_wrong=float((probs[sample, gold]-wrong).mean()), confidence_bins=bins)
        if 'select_thresholds' in protocol:
            cfg = protocol['select_thresholds']
            hi, lo, gap = cfg['positive'],cfg['negative'],cfg['margin']
            if not (0 < lo < hi < 1 and 0 < gap < 1):
                raise ValueError('invalid fixed Select thresholds')
            pg = probs[sample,gold]
            metric.update(true_accepted=float((pg>hi).mean()), all_wrong_rejected=float((wrong<lo).mean()),
                          joint_select=float(((pg>hi)&(wrong<lo)).mean()),
                          false_accepts_per_recording=float(((probs>lo)&~actual).sum()/len(pg)),
                          probability_gap_violation=float((pg-wrong<gap).mean()))
        if protocol["primary"] == "top1_macro_f1":
            support = np.bincount(gold, minlength=len(ids))
            returned = np.bincount(winner, minlength=len(ids))
            correct = np.bincount(gold[hit], minlength=len(ids))
            metric["top1_macro_f1"] = math.fsum(2*a/b if b else 0 for a,b in zip(correct, support+returned))/len(ids)
        if thresholds is not None:
            from tools.reports.calibrate_tpo_probabilities import routing
            locked = thresholds[arm]
            if locked["policy_id"] != policy or not 0 <= locked["threshold"] <= 1:
                raise ValueError("frozen threshold does not belong to this policy")
            if 'decision_rule' in protocol:
                from multimodal_jev.harness_decision import RULE, decide
                if protocol['decision_rule'] != RULE or locked.get('decision_rule') != RULE:
                    raise ValueError('two-sided evaluation requires matching calibration')
                decision = decide(probs, locked['threshold'])
                accepted = decision >= 0
                errors = accepted & ~hit
                metric['harness'] = dict(decision_rule=RULE, threshold=locked['threshold'],
                    queries=len(gold), accepted=int(accepted.sum()), uncertain=int((~accepted).sum()),
                    accepted_errors=int(errors.sum()), coverage=float(accepted.mean()),
                    accepted_error_rate=float(errors.sum()/accepted.sum()) if accepted.any() else None,
                    joint_success_rate=float((decision == gold).mean()))
            else:
                metric["harness"] = routing(confidence, hit, locked["threshold"])
        elif 'decision_rule' in protocol:
            raise ValueError('missing held-out TRAIN threshold for formal harness evaluation')
        if 'boundary_peers' in protocol:
            metric['declared_boundaries'] = boundary_metrics(ids, gold, probs, protocol['boundary_peers'])
        rows[arm] = metric
        winners[arm] = hit
        values[arm] = {t["id"]: dict(zip(ids, p.tolist(), strict=True))
                       for t,p in zip(targets, probs, strict=True)}
    paired = {}
    for arm in protocol["comparisons"]:
        left, right = winners[arm], winners["tpo"]
        result = dict(fixed=int((~left & right).sum()), regressed=int((left & ~right).sum()))
        if protocol["primary"] == "top1_macro_f1":
            proof = compare(ids, targets, values[arm], values["tpo"], interval=protocol["interval"],
                            cluster=protocol["cluster"])
            result.update(delta=proof["macro_f1_delta"], interval=proof["macro_f1_delta_ci95"])
        else:
            diff = right.astype(int)-left.astype(int)
            boot = protocol["interval"]
            if protocol["cluster"] != "id" or boot["method"] != "paired_cluster_percentile_bootstrap" or boot["confidence"] != .95:
                raise ValueError("paired per-question accuracy interval required")
            rng = np.random.default_rng(boot["seed"])
            samples = rng.choice(diff, (boot["samples"], len(diff))).mean(axis=1)
            result.update(delta=float(diff.mean()), interval=np.quantile(samples,[.025,.975]).tolist())
        paired[arm] = result
    result = dict(arms=rows, paired=paired)
    if 'routing_comparison' in protocol:
        from multimodal_jev.equal_coverage import evaluate
        settings = protocol['routing_comparison']
        arms = settings['arms']
        if len(set(arms)) != 2 or set(arms) != set(predictions):
            raise ValueError('routing comparison needs the registered pair')
        uids = [t['id'] for t in targets]
        groups = [t[protocol['cluster']] for t in targets]
        scores = np.array([[max(predictions[a][0][u]['prob']) for u in uids] for a in arms])
        errors = ~np.stack([winners[a] for a in arms])
        routing = evaluate(uids, groups, scores, errors, **settings['statistics'])
        if routing != evaluate(uids, groups, scores, errors, explicit=True, **settings['statistics']):
            raise ValueError('paired routing recount differs')
        result['routing'] = dict(routing, arms=arms, cluster=protocol['cluster'], audited=True)
    return result


def compare_history(history, cache, jobs, predictions, protocol, workers):
    """Use historical recording-level scores, with the same seal, arms and cluster intervals."""
    from functools import partial
    from multimodal_jev import evaluation_blocks as blocks
    from multimodal_jev.context_execution import map_io
    from tools.reports.evaluate_tpo_endpoints import collect_predictions

    root = Path(history['archive_root'])
    snapshot = blocks.read(root/'plan.json')
    manifest = blocks.checked_plan(root, snapshot['plan']['namespace'])
    dataset = cache['dataset']
    archived = bound(history['metrics'])
    if (manifest['sha256'] != history['plan_digest']
            or archived['seals'][dataset] != cache['seal']['sha256']
            or manifest['plan']['inputs'][dataset]['seal_sha256'] != cache['seal']['sha256']):
        raise ValueError('historical archive or evaluation seal differs')
    base = Path(cache['seal']['root'])
    seal = bound(dict(path=base/'MANIFEST.json',sha256=cache['seal']['sha256']))
    rel = f'scoring/{dataset}/targets.json'
    targets = bound(dict(path=base/rel, sha256=seal['files'][rel]))
    ids = [q.id for q in jobs[0][2].questions]
    full_targets = targets
    targets = selected(targets, cache.get('test_roster'), key=lambda t:t['id'])
    if any((name,row['id'],row['audio_sha256']) != (dataset,t['id'],t['audio_sha256'])
           or [q.id for q in request.questions] != ids
           for (name,row,request),t in zip(jobs,targets,strict=True)):
        raise ValueError('historical panel population or candidate order differs')
    results = {}
    for arm in predictions:
        chosen = [b for b in manifest['plan']['blocks'] if (b['dataset'],b['arm']) == (dataset,arm)]
        payloads, _ = map_io(partial(blocks.read_block,root,manifest),chosen,workers=workers)
        old, old_policy = collect_predictions((),'',full_targets,publications=(v['prob'] for v in payloads))
        prior = archived['datasets'][dataset]['arms'][arm]
        new, new_policy = predictions[arm]
        if old_policy != prior['policy_id'] or prior['queries'] != len(full_targets):
            raise ValueError('historical policy or population differs from the audited result')
        def aligned(records):
            return {uid:dict(zip(ids,row['prob'],strict=True)) for uid,row in records.items()}
        if cache.get('test_roster'):
            full = aligned(old)
            checked = compare(ids, full_targets, full, full, interval=protocol['interval'], cluster=protocol['cluster'])
            if any(abs(checked['left'][k]-prior[k]) > 1e-12 for k in ('top1_accuracy','top1_macro_f1')):
                raise ValueError('full historical baseline does not reproduce audited scores')
            old = {t['id']:old[t['id']] for t in targets}
        old_aligned, new_aligned = aligned(old), aligned(new)
        proof = compare(ids, targets, old_aligned, new_aligned, interval=protocol['interval'],
                        cluster=protocol['cluster'])
        if cache.get('test_roster'):
            for side, records, policy in (('left',old,old_policy),('right',new,new_policy)):
                metric = score_panel(cache,jobs,{arm:(records,policy)},dict(protocol,comparisons=[]))['arms'][arm]
                proof[side].update({k:metric[k] for k in ('queries','policy_id','mean_top1_probability',
                                                   'mean_gold_probability','mean_strongest_wrong_probability')})
        if not cache.get('test_roster') and any(not math.isclose(proof['left'][k],prior[k],abs_tol=1e-12,rel_tol=0)
               for k in ('top1_macro_f1','top1_accuracy')):
            raise ValueError('historical winners do not reproduce audited metrics')
        lo,hi = proof['macro_f1_delta_ci95']
        results[arm] = dict(proof, baseline=history['experiment'], baseline_policy=old_policy,
                            target_policy=new_policy, archive_digest=manifest['sha256'],
                            metrics_sha256=history['metrics']['sha256'],
                            direction='改善' if lo > 0 else '退化' if hi < 0 else '不确定')
    return results
