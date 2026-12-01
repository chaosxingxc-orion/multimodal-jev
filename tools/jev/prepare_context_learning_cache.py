#!/usr/bin/env python3
"""Build or verify full learning inputs on CPU using trainer cache keys."""
import argparse
import json
from pathlib import Path
import time

from multimodal_jev.baseline import atomic_json,file_hash


def run(c,out, *, verify=False):
    import torch
    from multimodal_jev.model_provider import resolve_provider, cache_namespace
    provider = resolve_provider(c)
    namespace = cache_namespace(c)
    from multimodal_jev.cached_context_preparation import CachedContextPreparer,processor_cache_identity
    from multimodal_jev.context_candidate_task import compile_candidates
    from multimodal_jev.encoded_audio_cache import EncodedAudioCache,key_for
    from multimodal_jev.local_audio_mirror import ReadOnlyAudioMirror
    from multimodal_jev.local_checkpoint import commit_json
    from multimodal_jev.local_runtime_storage import require_training_storage
    from multimodal_jev.ordered_prefetch import OrderedPrefetch
    from multimodal_jev.slurp_portable_release import load
    from multimodal_jev.slurp_training import content_hash
    from multimodal_jev.span_request_identity import tensor_identity
    if list(Path('/dev').glob('davinci[0-9]*')):raise ValueError('CPU only')
    require_training_storage(out);torch.set_num_threads(1)
    for p,h in c['pins'].items():
        if file_hash(p)!=h:raise ValueError('pinned dependency changed: '+p)
    rows,task,_=load(c['release'],c['release_sha256'],'learning',purpose='optimize')
    if len(rows)!=40513:raise ValueError('complete learning population required')
    mirror = None
    if 'audio_mirror_root' in c:
        mirror_root = Path(c['audio_mirror_root'])
        mirror_manifest=json.loads((mirror_root/'MANIFEST.json').read_text())
        if (mirror_manifest['release_sha256']!=c['release_sha256'] or
                mirror_manifest['recordings']!=len(rows) or len(mirror_manifest['records'])!=len(rows)):
            raise ValueError('complete mirror publication required')
        for row,record in zip(rows,mirror_manifest['records'],strict=True):
            if (row['id'],row['audio'],row['audio_sha256'])!=(record['id'],record['source'],record['sha256']):
                raise ValueError('mirror population differs')
        mirror = ReadOnlyAudioMirror(mirror_root/'audio')
    ledger = None
    if 'ledger' in c:
        ledger = {}
        with Path(c['ledger']).open() as stream:
            for line in stream:
                record=json.loads(line)
                if record['role']=='learning':
                    if record['id'] in ledger:raise ValueError('duplicate preflight record')
                    ledger[record['id']]=record
        if set(ledger)!={r['id'] for r in rows}:raise ValueError('complete independent preflight required')
    elif namespace is None:
        raise ValueError('historical cache configuration requires its preflight ledger')
    candidates=[dict(id=x['id'],definition=x['description']) for x in task['schema']['candidates']]
    if len(candidates)!=60:raise ValueError('complete candidate menu required')
    processor_sha=processor_cache_identity(c['source_policy'])
    factory=lambda:provider.processor(Path(c['source_policy'])/'processor')
    from multimodal_jev.readonly_encoded_audio_cache import ReadOnlyEncodedAudioCache
    cache=(ReadOnlyEncodedAudioCache if verify else EncodedAudioCache)(out/'cache')
    contract = json.loads((Path(c['source_policy'])/'MANIFEST.json').read_bytes())['contract']
    if contract['runtime_profile'] != provider.runtime_profile:
        raise ValueError('TRAIN cache and model provider profiles differ')
    prepare=CachedContextPreparer(factory,cache,processor_sha256=processor_sha,
        decision_token_id=contract['token']['id'],audio_token_id=c['audio_token_id'],max_tokens=c.get('max_tokens',4096),audio_mirror=mirror,
        prompt_layout=c.get('prompt_layout'),provider_namespace=namespace,encode=provider.encode)
    def one(row):
        request=compile_candidates(row['audio'],candidates,task['thinking']['requirements'],semantics='exclusive_event')
        request_sha = content_hash(request.model_input())
        prior=ledger[row['id']] if ledger is not None else None
        if prior is not None and (prior.get('prompt_layout')!=c.get('prompt_layout') or
                prior['audio_sha256']!=row['audio_sha256'] or prior['audio']!=row['audio'] or
                prior['request_sha256']!=request_sha):
            raise ValueError('input differs from independent preflight')
        value=prepare((request,row['audio_sha256']))
        if prior is not None and (tensor_identity(value.inputs['input_ids'])!=prior['input_ids'] or
                value.positions.tolist()!=prior['positions'] or
                content_hash(value.audio_receipt)!=prior['audio_receipt_sha256'] or
                list(value.inputs['input_features'].shape)!=prior['input_features']['shape']):
            raise ValueError('local processor differs from preflight')
        key=key_for(prepare.identity(request,row['audio_sha256']))
        return dict(id=row['id'],positions=value.positions[0].tolist(),cache_key=key,cache_sha256=file_hash(cache.root/(key+'.pt')),
            request_sha256=request_sha,audio_sha256=row['audio_sha256'],cache_hit=value.cache_hit,
            tensors={k:tensor_identity(v) for k,v in dict(value.inputs,positions=value.positions).items()})
    records = out/'inputs.jsonl'
    manifest = out/'MANIFEST.json'
    expected = dict(schema='context-full-learning-cache-v1', recordings=len(rows), release_sha256=c['release_sha256'],
                    processor_sha256=processor_sha, prompt_layout=c.get('prompt_layout'),
                    request_version='jev-context-exclusive_event-v1')
    if namespace is not None:
        expected.update(model_provider_sha256=namespace,
                        candidate_ids=[candidate['id'] for candidate in candidates],
                        encoding=dict(prepare.encoding))
    workers = c['io_workers'] if namespace is not None else c.get('io_workers',4)
    prefetch = c['prefetch'] if namespace is not None else c.get('prefetch',8)
    if verify:
        recorded = json.loads(manifest.read_bytes())
        if any(recorded.get(k) != v for k,v in expected.items()) or recorded['inputs_sha256'] != file_hash(records):
            raise ValueError('TRAIN cache manifest differs')
        with records.open() as stream, OrderedPrefetch(one,rows,workers=workers,ahead=prefetch) as work:
            for actual, line in zip(work, stream, strict=True):
                prior = json.loads(line)
                prior['cache_hit'] = True
                if actual != prior:
                    raise ValueError('TRAIN cached input differs: ' + actual['id'])
        return dict(status='full_learning_cache_verified', manifest_sha256=file_hash(manifest),
                    recordings=len(rows), model_calls=0, npu_executed=False)
    started=time.monotonic();hits=0
    with (out/'inputs.jsonl').open('x') as stream:
        with OrderedPrefetch(one,rows,workers=workers,ahead=prefetch) as prepared:
            for index,row in enumerate(prepared):
                stream.write(json.dumps(row,separators=(',',':'))+'\n');hits+=row['cache_hit']
                if (index+1)%256==0:
                    stream.flush()
                    atomic_json(out/'progress.json',dict(completed=index+1,total=len(rows),hits=hits,
                        seconds=time.monotonic()-started))
        stream.flush()
        import os
        os.fsync(stream.fileno())
    report=dict(expected,
        inputs_sha256=file_hash(out/'inputs.jsonl'),cache_root=str(cache.root),
        seconds=time.monotonic()-started,existing_hits=hits,
        model_calls=0, npu_executed=False, preflight_ledger_compared=ledger is not None)
    commit_json(out/'MANIFEST.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--verify', action='store_true')
    a=p.parse_args()
    if not a.verify:
        a.output.mkdir(exist_ok=False)
    result = run(json.loads(a.config.read_text()), a.output, verify=a.verify)
    if a.verify:
        from multimodal_jev.local_checkpoint import commit_json
        commit_json(a.output/'VERIFIED.json', result)
    print(json.dumps(result, indent=2))
