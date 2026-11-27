"""Freeze an 8:2 membership view from the complete, audited source population."""
from collections import Counter
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import torch
from multimodal_jev.baseline import file_hash
from multimodal_jev.context_tpo_membership import targets, validate
from multimodal_jev.local_checkpoint import commit_json, commit_file, sync_directory
from multimodal_jev.local_config import load_config
from multimodal_jev.local_runtime_storage import check_paths
from tools.reports.build_tpo_gap_targets import shuffled_batches


def read(path):
    return json.loads(path.read_bytes())


def checked(path, identity):
    if file_hash(path) != identity:
        raise ValueError(f'input changed: {path.name}')
    return path


def build(c):
    src, dst = Path(c['pool']), Path(c['output'])
    check_paths({'new membership targets': dst})
    m = read(checked(src/'MANIFEST.json', c['pool_sha256']))
    mined = Path(c['mined_manifest'])
    origin = read(checked(mined, c['mined_sha256']))
    spec = c['membership_objective']
    validate(spec)
    if ((origin['pool_sha256'], origin['checkpoint'], origin['audit_sha256'], origin['labels'],
         origin['slope'], origin['bias']) != (c['pool_sha256'], m['card_input']['checkpoint_sha256'],
         m['reference_sha256'], m['candidate_ids'], spec['scale']['a'], spec['scale']['b'])
            or m['schedule']['epochs'] != 1):
        raise ValueError('different parent, scores, scope, calibration or epoch schedule')
    for f in ('rows.json','cards.json','reference.pt','calibration.json'):
        checked(src/f, m['files'][f])
    source = read(src/'rows.json')
    if (m['recordings'] != len(source) or origin['eligible'] != len(source)
            or sorted(v['index'] for v in source.values()) != list(range(len(source)))):
        raise ValueError('incomplete source')
    cal = read(src/'calibration.json')
    for a,b in [('id','id'),('audio_sha256','audio_sha256'),('group','source_group')]:
        if {v[a] for v in source.values()} & {v[b] for v in cal}:
            raise ValueError('calibration leaks into training')
    rows = {}
    with checked(mined.with_name('mining.jsonl'), origin['report']['files']['mining.jsonl']).open() as stream:
        for line in stream:
            v = json.loads(line)
            k = v['id']
            r = source[k]
            if (k in rows or (r['id'],r['intent'],r['group'],r['audio_sha256'],r['synthetic']) !=
                    (k,v['gold'],v['group'],v['audio_sha256'],v['synthetic']) or m['candidate_ids'][r['gold']] != v['gold']):
                raise ValueError('different recording or supervision')
            rows[k] = v['stratum']
    counts = Counter(rows.values())
    if rows.keys()!=source.keys() or counts!=origin['report']['all_strata']:
        raise ValueError('need full pre-sampling population')
    hard = [k for k in rows if rows[k]!='replay']
    easy = [k for k in rows if rows[k]=='replay']
    f = Fraction(str(c['replay_fraction']))
    if not 0<f<1:
        raise ValueError('invalid replay fraction')
    quota = len(hard)*f/(1-f)
    if quota.denominator!=1 or not 0<quota<=len(easy):
        raise ValueError('cannot realize replay quota')
    def key(k):
        return hashlib.sha256(f"{c['seed']}:{k}".encode()).digest(), k
    chosen = sorted(hard + sorted(easy, key=key)[:int(quota)])
    weights = {True: len(chosen)/len(source)*len(easy)/int(quota), False: len(chosen)/len(source)}
    roster = {k:dict(source[k], index=i, stratum=rows[k], population_weight=weights[rows[k]=='replay'])
              for i,k in enumerate(chosen)}
    if not math.isclose(math.fsum(v['population_weight'] for v in roster.values()),len(roster)):
        raise ValueError('source population not recovered')
    prob = torch.load(src/'reference.pt', weights_only=True, map_location='cpu')
    if prob.shape != (len(source), len(m['candidate_ids'])):
        raise ValueError('score geometry differs')
    prob = prob[[source[k]['index'] for k in chosen]]
    gold = torch.tensor([r['gold'] for r in roster.values()])
    target = targets(prob,gold,spec)
    def gap(x):
        return x.gather(1,gold[:,None]).flatten()-x.scatter(1,gold[:,None],-torch.inf).amax(-1)
    old,new = gap(prob),gap(target)
    original_wrong = torch.tensor([r['stratum']=='rank_error' for r in roster.values()])
    if not torch.equal(original_wrong,old<0):
        raise ValueError('source rank disagrees with mining')
    report = dict(frozen_parent=m['source_policy'], source_population=len(source), recordings=len(chosen),
                  hard=len(hard), simple_population=len(easy), replay=int(quota), calibration_rows=len(cal),
                  calibration_id_group_audio_overlap=0, strata=dict(Counter(r['stratum'] for r in roster.values())),
                  replay_inclusion_probability=int(quota)/len(easy), population_weight_hard=weights[False],
                  population_weight_replay=weights[True], wrong=int((old<0).sum()),
                  wrong_target_strict=int(((old<0)&(new>0)).sum()), ties_target_strict=int(((old==0)&(new>0)).sum()),
                  correct_to_nonstrict=int(((old>0)&(new<=0)).sum()), smallest_target_margin=float(new.min()),
                  target_ties=int((new==0).sum()), target_wrong=int((new<0).sum()), model_calls=0)
    batches = shuffled_batches(roster,m['schedule'])
    for b in batches:
        del b['mode']
        for slot in b['slots']:
            slot.update(confusion=False,paired=False)
    dst.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        d=Path(tmp)/'targets';d.mkdir()
        for f in ('cards.json','calibration.json'):
            shutil.copyfile(src/f,d/f)
        for f,obj in [('population-audit.json',report),('rows.json',roster),('batches.json',batches)]:
            commit_json(d/f,obj)
        for f,t in [('targets.pt',target.unsqueeze(0)),('reference.pt',prob)]:
            commit_file(d/f,lambda stream:torch.save(t,stream))
        files={v.name:file_hash(v) for v in d.iterdir()}
        manifest={k:m[k] for k in ('schema','source_policy','source_policy_sha256','release_sha256','reference_sha256',
                                   'candidate_ids','card_input','schedule')}
        manifest.update(files=files,view_sha256=files['rows.json'],pool_manifest_sha256=c['pool_sha256'],
                        mined_sha256=c['mined_sha256'],sampling=dict(seed=c['seed'],replay_fraction=c['replay_fraction'],
                        method='uniform_without_replacement_within_replay'), membership_objective=spec,recordings=len(roster),
                        real_exposures=len(roster),updates=len(batches),batch_real=[sum(not s['padding'] for s in b['slots'])
                        for b in batches],strata=report['strata'])
        commit_json(d/'MANIFEST.json',manifest)
        if dst.exists():
            if {p.name for p in dst.iterdir()}!={p.name for p in d.iterdir()}:
                raise ValueError('existing candidate has different files')
            for p in d.iterdir():
                checked(dst/p.name,file_hash(p))
        else:
            d.rename(dst);sync_directory(dst.parent)
    return dict(**report, target_manifest_sha256=file_hash(dst/'MANIFEST.json'))


if __name__=='__main__':
    c=load_config(*sys.argv[1:])[0]
    torch.set_num_threads(c['cpu_threads'])
    print(json.dumps(build(c),indent=2))
