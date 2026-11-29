"""Freeze actual replacement candidates before endpoint scoring, using only admitted TRAIN."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from multimodal_jev.baseline import file_hash
from multimodal_jev.fixed_card_sampling import alternatives, identify
from multimodal_jev.local_checkpoint import commit_json, sync_directory
from multimodal_jev.local_config import load_config
from tools.reports.build_card_tpo_targets import checked_file, eligible, jsonl, score_spec
from tools.reports.card_scoring_benchmark import pinned


def build(c):
    entry=Path(c['score_entry']); spec=score_spec(entry/'score.json')
    proof=json.loads(Path(c['endpoint']).read_bytes())
    if (proof['passed'] is not True or proof['container_exited'] is not True or
        any(proof[k]!=spec['formal'][k] for k in ('checkpoint_sha256','policy_id')) or
        proof['manifest_sha256']!=spec['policy_sha256']):
        raise ValueError('incorrect TRAIN endpoint')
    full=pinned(dict(spec['full'],path=entry/'full.json'))
    cards=pinned(dict(spec['cards'],path=entry/'cards.json'))
    if cards['labels']!=full['labels'] or full['source_cards_sha256']!=spec['cards']['sha256']:
        raise ValueError('roster/card identity differs')
    clean,_,excluded=eligible(c,full)
    bank=pinned(c['business_cards'])
    people=pinned(c['speaker_metadata'])
    records,rejected=identify(clean,jsonl(Path(c['annotation']['path'])),people,c['rules'])
    pools,stats=alternatives(records,{k:v['active_peers'] for k,v in bank['cards'].items()},c['rules'])
    if not pools or any(not stats.get(cell, {}).get('sampled') for cell in c['required_nonempty']):
        raise ValueError('missing required replacement evidence')
    ids=set(pools) | {q['id'] for qs in pools.values() for q in qs}
    meta={k:{f:records[k][f] for f in ('label','speaker','channel','audio_sha256')} for k in sorted(ids)}
    dst=Path(c['output']);dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage=Path(tmp)/'pool'; stage.mkdir()
        commit_json(stage/'pool.json',dict(candidates=pools,recordings=meta))
        m=dict(schema='jev-fixed-card-replacement-pool-v1',policy_id=proof['policy_id'],
               checkpoint_sha256=proof['checkpoint_sha256'],roster_sha256=spec['full']['sha256'],
               cards_sha256=spec['cards']['sha256'],arm=full['card_arm'],labels=full['labels'],
               sources={k:c[k]['sha256'] for k in ('annotation','speaker_metadata','business_cards','native','release','synthetic','calibration')},
               rules=c['rules'],population=len(full['rows']),clean=len(clean),eligible=len(records),
               speakers=len({r['speaker'] for r in records.values()}),anchors=len(pools),excluded=excluded,
               rejected=rejected,cells=stats,files={'pool.json':file_hash(stage/'pool.json')})
        commit_json(stage/'MANIFEST.json',m)
        if dst.exists():
            for f in stage.iterdir(): checked_file(dst/f.name,file_hash(f))
        else: stage.rename(dst);sync_directory(dst.parent)
    return m


if __name__=='__main__':
    result=build(load_config(*sys.argv[1:])[0])
    print(json.dumps({k:result[k] for k in ('eligible','anchors','cells')}))
