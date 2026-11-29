"""Re-score fixed TEST memberships from already-audited probabilities; no model calls."""
import argparse
import json
from pathlib import Path

from multimodal_jev import evaluation_blocks as blocks
from multimodal_jev.evaluation_holdout import selected
from multimodal_jev.paired_event_decisions import compare
from tools.reports.build_transfer_holdouts import norm, parquet, write
from tools.reports.prepare_native_seal_cache import plan
from tools.reports.report_card_overlay_errors import breakdown, load
from tools.reports.score_probability_panels import score_panel


def collect(archive, ds, pin, policy, seal):
    manifest = blocks.checked_plan(archive, blocks.read(archive/'plan.json')['plan']['namespace'])
    if (manifest['sha256'], manifest['plan']['policies']['stage1'], manifest['plan']['inputs'][ds]['seal_sha256']) != (pin,policy,seal):
        raise ValueError('prediction archive identity changed')
    by_id = {}
    for b in manifest['plan']['blocks']:
        if (b['dataset'],b['arm']) != (ds,'stage1'):
            continue
        for row in blocks.read_block(archive,manifest,b)['prob']['records']:
            if row['id'] in by_id:
                raise ValueError('duplicate prediction')
            by_id[row['id']] = row
    return by_id


def source_overlap(data, population):
    groups = {}
    members = set(population['rows'])
    used = set()
    for part in ('train','train_synthetic','test'):
        rows = []
        for line in (data/'slurp/metadata'/(part+'.jsonl')).read_text().splitlines():
            src = json.loads(line)
            for rec in src['recordings']:
                uid = 'slurp:'+rec['file']
                if part == 'test' or uid in members:
                    rows.append((uid,src['slurp_id'],norm(src['sentence'])))
                    if part != 'test':
                        used.add(uid)
        groups[part] = set(rows)
    if used != members:
        raise ValueError('incomplete actual Stage1 population')
    test = groups.pop('test')
    def overlap(rows):
        files,groups,texts = map(set,zip(*rows))
        return dict(used_recordings=len(files),shared_recording_ids=len(files & {f for f,_,_ in test}),
                    shared_slurp_ids=len(groups & {g for _,g,_ in test}),
                    shared_normalized_sentences=len(texts & {t for _,_,t in test}),
                    test_recordings_with_train_text=sum(t in texts for _,_,t in test))
    return {k:overlap(v) for k,v in dict(groups,combined=set.union(*groups.values())).items()}


def report(spec, final=False):
    paths = {k:Path(v) for k,v in spec['paths'].items()}
    evidence = spec['pins']
    src = load(paths['metrics'],evidence['metrics'])
    entry = load(paths['score_config'],evidence['score_config'])['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    split = load(paths['holdout']/'splits.json',evidence['splits'])
    result = {}
    for ds in ('MINDS_native14','MMSU_polysemy'):
        cache = entry['endpoints'][ds]['cache']
        if cache['seal']['sha256'] != src['seals'][ds]:
            raise ValueError('changed original seal')
        policy = src['datasets'][ds]['arms']['stage1']['policy_id']
        prob = collect(paths['archive'],ds,evidence['plan'],policy,cache['seal']['sha256'])
        pin = dict(path=paths['holdout']/(ds+'-test.json'),sha256=split[ds]['rosters']['test'])
        jobs = plan(cache)
        proto = dict(entry['probability_panels'][ds],comparisons=[])
        metrics = score_panel(cache,jobs,{'stage1':(prob,policy)},proto)['arms']['stage1']
        if any(abs(metrics[k]-src['datasets'][ds]['arms']['stage1'][k])>1e-12 for k in
               ('queries',proto['primary'],'top1_accuracy','candidate_brier','mean_top1_probability')):
            raise ValueError('archived predictions do not reproduce original result')
        jobs = selected(jobs,pin,key=lambda row:row[1]['id'])
        cache = dict(cache,test_roster=pin)
        def take(rows):
            return {j[1]['id']:rows[j[1]['id']] for j in jobs}
        def score(rows):
            metrics = score_panel(cache,jobs,{'stage1':(rows,policy)},proto)['arms']['stage1']
            return {k:v for k,v in metrics.items() if k!='confidence_bins'}
        baseline = take(prob)
        result[ds] = dict(original=score(baseline),test_sha256=pin['sha256'])
        if ds != 'MINDS_native14':
            continue
        previous = collect(paths['old_cards'],ds,evidence['old_card_plan'],policy,cache['seal']['sha256'])
        old_full = load(paths['old_metrics'],evidence['old_metrics'])['datasets'][ds]['arms']['stage1']
        old_check = score_panel(dict(cache,test_roster=None),plan(cache),{'stage1':(previous,policy)},proto)['arms']['stage1']
        if any(abs(old_full[k]-old_check[k])>1e-12 for k in ('top1_accuracy','top1_macro_f1','candidate_brier')):
            raise ValueError('old card scores differ from audited history')
        previous = take(previous)
        result[ds]['prior_card'] = score(previous)
        if final:
            receipt = load(paths['new_metrics'],evidence['new_metrics'])
            new = collect(paths['new_cards'],ds,receipt['replica_audit']['plan_sha256'],policy,cache['seal']['sha256'])
            if set(new) != set(baseline):
                raise ValueError('new score population was not exactly TEST')
            seal = Path(cache['seal']['root'])
            rel = 'scoring/'+ds+'/targets.json'
            truth = selected(load(seal/rel,load(seal/'MANIFEST.json',cache['seal']['sha256'])['files'][rel]),pin,key=lambda r:r['id'])
            labels = [q.id for q in jobs[0][2].questions]
            proof = load(paths['holdout']/'rule-support.json',evidence['rule_support'])
            peers = {k:[x['peer'] for x in v['boundaries']] for k,v in proof.items()}
            result[ds]['new_rules'] = summary = score(new)
            if any(abs(summary[k]-receipt['datasets'][ds]['arms']['stage1'][k])>1e-12
                   for k in ('top1_accuracy','top1_macro_f1','candidate_brier')):
                raise ValueError('new scores not reproduced')
            def aligned(rows):return {k:dict(zip(labels,r['prob'],strict=True)) for k,r in rows.items()}
            # Fixed, directional pairs: compare native probabilities directly.
            def direction(rows):
                counters = {}
                for own,others in peers.items():
                    for other in others:
                        a,b = labels.index(own),labels.index(other)
                        subset = [t['id'] for t in truth if t['gold']==own]
                        delta = [rows[u]['prob'][a]-rows[u]['prob'][b] for u in subset]
                        counters[own+'>'+other] = dict(support=len(delta),wins=sum(x>0 for x in delta),
                            ties=delta.count(0),mean_gap=sum(delta)/len(delta))
                return counters
            result[ds]['directional_comparisons'] = {k:direction(v) for k,v in (
                ('original',baseline),('prior_card',previous),('new_rules',new))}
            result[ds]['vs_prior_card'] = compare(labels,truth,aligned(previous),aligned(new),
                                                   interval=proto['interval'],cluster=proto['cluster'])
            result[ds]['vs_original'] = receipt['datasets'][ds]['versus_212']['stage1']
            result[ds]['boundaries'] = {k:breakdown(labels,truth,{i:r['prob'] for i,r in v.items()},peers)
                                        for k,v in [('original',baseline),('prior_card',previous),('new_rules',new)]}
    for ds in ('SLURP_clean_TEST60','SLURP_clean_SELECTION60','SLURP_official_TEST60','SIB_FLEURS_eng_topic7'):
        score = src['datasets'][ds]['arms']['stage1']
        result[ds] = {k:score[k] for k in ('queries','top1_accuracy','top1_macro_f1') if k in score}
    result['SLURP_train_vs_test'] = source_overlap(paths['data'],load(paths['train_population'],evidence['train_population']))
    result['SIB_official_groups'] = {}
    for part in ('train','validation','test'):
        rs = [r for p in sorted((paths['data']/'sib-fleurs/data/eng_Latn').glob(part+'-*.parquet'))
              for r in parquet(p,['id','sentence','filename'])[0]]
        uids = sorted(str(r['id'])+':'+f for r in rs for f in r['filename'])
        expected = load(paths['holdout']/('SIB_FLEURS_eng_topic7-'+part+'.json'),
                        split['SIB_FLEURS_eng_topic7'][part]['roster_sha256'])
        if uids != expected:raise ValueError('SIB roster changed')
        result['SIB_official_groups'][part] = dict(rows=len(rs),text_groups=len({norm(r['sentence']) for r in rs}),
                                                   raw_id_groups=len({r['id'] for r in rs}),recordings=len(uids))
    return result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--final',action='store_true')
    args = p.parse_args()
    write(args.output,report(load(args.config),args.final))
