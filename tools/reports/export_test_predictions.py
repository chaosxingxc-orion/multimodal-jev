"""Export sealed TEST predictions plus reference annotations; no model inference or fitting."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from multimodal_jev.baseline import file_hash
from multimodal_jev.evaluation_blocks import checked_plan, read_block
from tools.reports.build_transfer_holdouts import parquet
from tools.reports.tpo_evaluation_blocks import verify_card_inputs

SLURP='SLURP_clean_TEST60'
MINDS='MINDS_native14'
SIB='SIB_FLEURS_eng_topic7'
DATASETS=(SLURP, MINDS, SIB)


def read(path, expected=None):
    if expected and file_hash(path)!=expected: raise ValueError(f'hash mismatch: {path}')
    return json.loads(path.read_bytes())


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def annotations(data):
    out={name:{} for name in DATASETS}
    def add(ds, uid, label, speaker, transcript):
        entry=(label, None if speaker is None else str(speaker), transcript or None)
        if uid in out[ds] and entry!=out[ds][uid]:
            raise ValueError(f'ambiguous source annotation: {ds} {uid}')
        out[ds][uid]=entry
    meta=data/'slurp/metadata'
    people=read(meta/'metadata.json')
    for line in (meta/'test.jsonl').read_text().splitlines():
        s=json.loads(line)
        for a in s['recordings']:
            f=a['file']; src=people[str(s['slurp_id'])]['recordings'][f]
            add(SLURP,'slurp:'+f,s['scenario']+'_'+s['action'],src.get('usrid'),s['sentence'])
    for p in sorted((data/'minds14').glob('*/train-*.parquet')):
        rows,features=parquet(p,['lang_id','intent_class','transcription','path'])
        for a in rows:
            lang=features['lang_id']['names'][a['lang_id']]
            uid=sha256((lang+'\0'+a['path']).encode()).hexdigest()
            add(MINDS,'minds14:'+uid,features['intent_class']['names'][a['intent_class']],None,a['transcription'])
    for p in sorted((data/'sib-fleurs/data/eng_Latn').glob('test-*.parquet')):
        rows,feat=parquet(p,['id','filename','category','raw_transcription','speaker_id'])
        for a in rows:
            for f,spk in zip(a['filename'],a['speaker_id'],strict=True):
                add(SIB,f"{a['id']}:{f}",feat['category']['names'][a['category']],spk,a['raw_transcription'])
    return out


def panel(entry, name, spec, template):
    ep=spec['endpoints'][name]; cache=ep['cache']; root=Path(cache['seal']['root'])
    manifest=read(root/'MANIFEST.json',cache['seal']['sha256'])
    def member(rel):return read(root/rel,manifest['files'][rel])
    key=f'inference/{name}/panel.json'
    if key in manifest['files']: native=member(key)
    else: native,=member(f'inference/{name}/panels.json').values()
    qs=native['questions']; labels=[q['id'] for q in qs]
    source=ep['use_source_cards']; overlay=ep['source_card_text' if source else 'evaluation_cards']
    if list(overlay)!=labels or len(set(labels))!=len(labels) or ep.get('ontology_rules') or template.get('boundary_template'):
        raise ValueError('unsupported card overlay or panel ordering')
    cards=[]
    for q in qs:
        rec=dict(spec_id=q['id'],definition=overlay[q['id']],template_version=template['version'],
                 question=template['question'] if source else q['question'],
                 requirements=[template['instruction'],*([] if source else native['requirements'])])
        cards.append(dict(rec,spec_version_sha256=digest(rec)))
    targets=member(f'scoring/{name}/targets.json')
    if 'test_roster' in cache:
        pin=cache['test_roster']; roster=read(entry/Path(pin['path']).name,pin['sha256'])
        allowed=set(roster);targets=[t for t in targets if t['id'] in allowed]
        if len(targets)!=len(allowed) or len(roster)!=len(allowed):raise ValueError('invalid TEST roster')
    if len(set(t['id'] for t in targets))!=len(targets):raise ValueError('duplicate target')
    return cards,targets,cache['seal']['sha256']


def export(evaluation, training, data, dest):
    train=read(training/'train.json'); prep=read(training/'prepare.json',train['prepare'])
    design=read(training/'contract-select.json',prep['pins']['contract-select.json'])
    points=read(evaluation/'epoch-evaluations.json')
    if not train['passed'] or set(points)!={f'epoch-{n+1}' for n in range(design['trainer']['epochs'])}:
        raise ValueError('missing audited epoch results')
    refs=annotations(data); catalogs={}; summaries={}; metric_table=[]
    for tag,point in sorted(points.items()):
        e=int(tag.split('-')[1]); policy=point['endpoint']
        if any(point[k]!=v for k,v in train['epoch_checkpoints'][str(e)].items()):raise ValueError('unrelated checkpoint')
        r=evaluation/tag; entry=r/'entry'; m=read(r/'metrics.json',point['metrics_sha256'])
        if read(r/'union/ops/score-collected.json')['datasets']!=m['datasets'] or set(m['datasets'])!=set(DATASETS):
            raise ValueError('incomplete independent collection')
        spec=read(entry/'score.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
        src=read(entry/'block-worker-0.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
        for field in ('endpoints','single_card','audited_endpoints'):
            if src[field]!=spec[field]:raise ValueError('scoring/inference cards or policy mismatch: '+field)
        pin=spec['single_card']['cards']; tmpl=read(entry/Path(pin['path']).name,pin['sha256'])['config']
        blocks=r/'union/entry/outputs/sample-blocks'
        plan=checked_plan(blocks,read(r/'multihost-evaluation.json')['queue']['namespace'])
        if plan['plan']['policies']['tpo']!=policy:raise ValueError('invalid prediction policy')
        summaries[tag]={}
        for ds in DATASETS:
            cards,targets,seal=panel(entry,ds,spec,tmpl); keys=[c['spec_id'] for c in cards]
            plan_input=plan['plan']['inputs'][ds]
            verify_card_inputs(plan_input,spec,spec['endpoints'][ds])
            if seal!=plan_input['seal_sha256']:raise ValueError('prediction input seal mismatch')
            version=digest(cards); catalogs[version]=dict(dataset=ds,cards=cards)
            pred={}
            for b in plan['plan']['blocks']:
                if (b['arm'],b['dataset'])!=('tpo',ds):continue
                for row in read_block(blocks,plan,b)['prob']['records']:
                    if row['id'] in pred:raise ValueError('duplicate prediction')
                    pred[row['id']]=row['prob']
            if pred.keys()!={t['id'] for t in targets} or seal!=m['seals'][ds]:raise ValueError('TEST population mismatch')
            hit=Counter(); gold=Counter(); returned=Counter(); conf=[]; gp=[]; missing_spk=missing_txt=0
            path=dest/f'{tag}-{ds}.jsonl.gz'
            with path.open('wb') as raw, gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=6) as f:
                for t in targets:
                    uid=t['id']; label, speaker, txt=refs[ds][uid]; probs=pred[uid]
                    if label!=t['gold'] or len(probs)!=len(keys): raise ValueError(f'gold or vector mismatch: {uid}')
                    winner=keys[max(range(len(keys)),key=probs.__getitem__)]
                    gold[label]+=1; returned[winner]+=1; hit[label]+=int(winner==label)
                    conf.append(max(probs));gp.append(probs[keys.index(label)])
                    missing_spk+=speaker is None;missing_txt+=txt is None
                    row=dict(sample_id=uid,speaker_id=speaker,transcript=txt,gold_label=label,
                             gold_spec_id=label,spec_set_sha256=version,epoch=e,policy_id=policy,
                             top1_spec_id=winner,probabilities=dict(zip(keys,probs,strict=True)))
                    f.write((json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode())
            o=m['datasets'][ds]['arms']['tpo']; n=len(targets)
            stats=dict(top1_accuracy=sum(hit.values())/n,top1_macro_f1=sum(2*hit[k]/(gold[k]+returned[k]) if gold[k]+returned[k] else 0 for k in keys)/len(keys),
                       mean_top1_probability=math.fsum(conf)/n,mean_gold_probability=math.fsum(gp)/n)
            if n!=o['queries'] or o['policy_id']!=policy or any(not math.isclose(x,o[k],abs_tol=1e-10,rel_tol=0) for k,x in stats.items()):
                raise ValueError('official metrics not reproduced')
            summaries[tag][ds]=dict(samples=n,candidates=len(keys),missing_speaker=missing_spk,missing_transcript=missing_txt,
                 seal_sha256=seal,spec_set_sha256=version,policy_id=policy,file=path.name,sha256=file_hash(path),**stats)
            metric_table.append(f"| {e} | [{ds}]({path.name}) | {n:,} | {len(keys)} | {n-missing_spk:,} | {n-missing_txt:,} | {stats['top1_accuracy']:.2%} | {stats['top1_macro_f1']:.2%} |")
    for name,obj in [('specifications',catalogs),('manifest',dict(experiment=design['experiment'],design_sha256=prep['pins']['contract-select.json'],epochs=summaries))]:
        (dest/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (dest/'README.md').write_text('# '+design['experiment']+'：逐样本 TEST 报告\n\n每个文件一行一条录音（gzip JSONL）；所有概率保持评测原精度。'
        '用行内的 `spec_set_sha256` 查[规约目录](specifications.json)，再用 `probabilities` 的键查各规约 ID 与版本。'
        '源码字段、授权及读取方法见[报告说明](../README.md)。[完整性清单和复算指标](manifest.json)。\n\n'
        '| Epoch | TEST 明细 | 录音 | 每条候选数 | 有说话人 ID | 有参考文本 | Top-1 准确率 | Macro-F1 |\n|---:|---|---:|---:|---:|---:|---:|---:|\n'+'\n'.join(metric_table)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('evaluation','training','data','output'): p.add_argument(name,type=Path)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=a.output.parent) as tmp:
        stage=Path(tmp)/'report';stage.mkdir()
        export(a.evaluation,a.training,a.data,stage)
        if a.output.exists():
            identity=lambda root:{f.name:file_hash(f) for f in root.iterdir()}
            if identity(stage)!=identity(a.output):raise ValueError('different report already published')
        else:stage.rename(a.output)


if __name__=='__main__':main()
