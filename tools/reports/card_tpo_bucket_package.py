"""Prepare a bucketed actor plan using only the audited Stage1 acoustic index."""
import json
from pathlib import Path

from multimodal_jev.baseline import file_hash
from multimodal_jev.card_acoustic_pack import PackedAcoustics
from multimodal_jev.card_tpo_schedule import check_batches, make_batches
from multimodal_jev.local_checkpoint import commit_json


def prepare(config, stage1, data, entry, manifest, world):
    if ('membership_readout' in config) != ('membership_objective' in manifest):
        raise ValueError('membership objective and held-out readout must be bound together')
    if set(config) - {'independent_window','membership_readout'} != {'buckets', 'lookahead_batches', 'acoustic_mount', 'acoustic_index',
                       'acoustic_engine'} or manifest.get('actor_pair_margin') or manifest['schema'] != 'jev-tpo-reward-view-v1':
        raise ValueError('bucketed Stage2 requires the fixed, recording-wise objective')
    from multimodal_jev.card_training_acoustics import ENGINE
    if config['acoustic_engine'] != ENGINE:
        raise ValueError('unsupported Stage2 acoustic engine')
    # The submit host may see another mount of the same content. Both must match
    # the Stage1 receipt, and the runtime never consumes the submit host path.
    source = config['acoustic_mount']
    index = Path(config['acoustic_index'])
    pin = stage1['packed_acoustics']
    token = manifest['card_input']['acoustic_common']['context_encoding']['audio_token_id']
    rows, cards, batches = (json.loads((data/name).read_bytes())
                            for name in ('rows.json', 'cards.json', 'batches.json'))
    selected = [cards['catalog'][i] for i in cards['arms'][manifest['card_input']['arm']]]
    if [c['id'] for c in selected] != manifest['candidate_ids']:
        raise ValueError('frozen Stage2 candidate order differs')
    if any(c.get('id') is None or not c['prefix'] or not c['suffix'] for c in selected):
        raise ValueError('missing compiled Stage2 card tokens')
    prompt = max(len(c['prefix'])+len(c['suffix']) for c in selected)
    packing = PackedAcoustics(dict(pin, path=str(index)), rows, token, allow_subset=True)
    lengths = {uid: packing.entries[uid][4]+prompt for uid in rows}
    design = {k: config[k] for k in ('buckets', 'lookahead_batches')}
    epochs = manifest['schedule']['epochs']
    independent=config.get('independent_window')
    if independent:
        from multimodal_jev.card_tpo_schedule import balanced_batches
        if independent['kind']!='epoch_balanced' or not manifest.get('decision_reward'):
            raise ValueError('independent decision window requires balanced, recording-wise targets')
        updates = balanced_batches(batches, lengths, design, world, epochs)
    else:
        updates = make_batches(batches, lengths, design, world, epochs)
    counts = check_batches(updates, lengths, design, world, epochs)
    if len(updates) < 2:
        raise ValueError('bucketed Stage2 requires two finite updates')
    # Run two real batches with largest effective forward footprints on the finite
    # actor; formal order stays deterministic and follows the shuffled buckets.
    pressure = sorted(range(len(updates)), key=lambda i: (
        updates[i]['microbatch']*updates[i]['max_tokens'], updates[i]['local_batch'], -i), reverse=True)
    first = pressure[0]
    second = max((i for i in pressure if i != first), key=lambda i: (
        updates[i]['max_tokens'], updates[i]['bucket'] != updates[first]['bucket'], -i))
    extra={}
    if manifest.get('decision_reward'):
        # No actor feedback: keep the pressure test and deterministically require
        # that the two batches can actually test every preregistered cohort.
        import torch
        ref=torch.load(data/'reference.pt',map_location='cpu',weights_only=True)
        ordered=sorted(rows.values(),key=lambda r:r['index'])
        gold=torch.tensor([r['gold'] for r in ordered])
        pos=ref.gather(1,gold[:,None])
        dif=pos[:,0]-ref.scatter(1,gold[:,None],-torch.inf).amax(1)
        rank=1+(ref>pos).sum(1)+((ref==pos)&(torch.arange(ref.shape[1])<gold[:,None])).sum(1)
        active=torch.tensor([r['decision_active'] for r in ordered])
        cohort=torch.stack(((dif<0)&active,(dif<0)&~active,(dif<0)&(rank>=4),dif==0,
            torch.tensor([r['coverage_added'] for r in ordered]),torch.tensor([r['stratum']=='replay' for r in ordered])),1)
        def totals(i):
            return cohort[[rows[s['id']]['index'] for s in updates[i]['slots'] if not s['padding']]].sum(0)
        if independent:
            oldpath=Path(independent['exclude_plan'])
            if file_hash(oldpath)!=independent['exclude_sha256']:
                raise ValueError('development window identity differs')
            old=json.loads(oldpath.read_bytes())
            if old['target_sha']!=file_hash(data/'MANIFEST.json'):
                raise ValueError('independent cohort labels differ')
            def keys(b):
                return {(k,rows[s['id']][k]) for s in b['slots'] if not s['padding']
                        for k in ('group','audio_sha256')}
            banned=set().union(*(keys(old['updates'][i]) for i in old['finite']))
            known={i:keys(updates[i]) for i in pressure}
            # Remove entire old sources from the prospective two-step population.
            # With hundreds of rows per batch, overlap is common. Keeping full
            # independent old-group-free *batches* is stricter than filtering rows.
            pool=[i for i in pressure if not known[i]&banned]
            def pair(exclude):
                eligible=[i for i in pool if not known[i]&exclude]
                for a in eligible:
                    ta=totals(a)
                    candidates=[i for i in eligible if i!=a and not known[i]&known[a]
                                and updates[i]['bucket']!=updates[a]['bucket'] and ((ta+totals(i))>0).all()]
                    if candidates:
                        return a,max(candidates,key=lambda i:(updates[i]['max_tokens'],-i))
                raise ValueError('no disjoint finite pair with all required cohorts')
            first,second=pair(set())
            probe=pair(known[first]|known[second])
            extra=dict(independent=list(probe),excluded_plan=independent['exclude_sha256'],
                       bucket_policy=independent['kind'])
        else:
            start_counts=totals(first)
            allowed=[i for i in pressure if i!=first and ((start_counts+totals(i))>0).all()]
            if not allowed: raise ValueError('finite panel does not cover all registered mechanisms')
            second=max(allowed,key=lambda i:(updates[i]['max_tokens'],updates[i]['bucket']!=updates[first]['bucket'],-i))
    if manifest.get('membership_objective'):
        # Disjoint from the updates by source and audio; not filtered by model behaviour.
        readout = config['membership_readout']
        optional = {'exclude_plan','exclude_sha256','per_stratum','assessment'}
        if set(readout)-optional != {'seed','per_stratum_per_rank'} or min(world,readout['per_stratum_per_rank']) < 1:
            raise ValueError('invalid membership readout')
        import hashlib
        from collections import defaultdict
        train = [rows[s['id']] for i in (first, second) for s in updates[i]['slots'] if not s['padding']]
        groups, audios = {v['group'] for v in train}, {v['audio_sha256'] for v in train}
        if 'exclude_plan' in readout or 'exclude_sha256' in readout:
            old=Path(readout['exclude_plan'])
            if file_hash(old)!=readout['exclude_sha256']: raise ValueError('previous readout changed')
            prev=json.loads(old.read_bytes())
            if (prev['target_sha']!=file_hash(data/'MANIFEST.json') or
                    [prev['updates'][i] for i in prev['finite']] != [updates[i] for i in (first,second)]):
                raise ValueError('step-size check must retain both original training batches')
            excluded={s['id'] for b in prev['membership_readout'] for s in b['slots'] if not s['padding']}
            groups.update(rows[k]['group'] for k in excluded)
            audios.update(rows[k]['audio_sha256'] for k in excluded)
            extra['excluded_readout_sha256']=readout['exclude_sha256']
        if 'assessment' in readout:
            from tools.reports.membership_readout import validate_assessment
            validate_assessment(readout['assessment'])
            extra['membership_assessment']=readout['assessment']
        if set(readout.get('per_stratum',{}))-manifest['strata'].keys():
            raise ValueError('unknown holdout stratum')
        strata = defaultdict(list)
        for k,r in rows.items():
            if r['group'] not in groups and r['audio_sha256'] not in audios:
                strata[r['stratum']].append(k)
        if strata.keys() != manifest['strata'].keys():
            raise ValueError('holdout lost a source stratum')
        extra['membership_readout'] = []
        for kind, ids in sorted(strata.items()):
            per_rank = readout.get('per_stratum',{}).get(kind,readout['per_stratum_per_rank'])
            if type(per_rank)!=int or per_rank<1: raise ValueError('invalid readout width')
            count=per_rank*world
            if len(ids)<count:
                raise ValueError('insufficient source-disjoint holdout')
            ids.sort(key=lambda uid: hashlib.sha256(f"{readout['seed']}:{uid}".encode()).digest())
            block=ids[:count]
            extra['membership_readout'].append(dict(index=len(extra['membership_readout']),stratum=kind,
                eligible=len(ids),real=len(block),microbatch=1,max_tokens=max(lengths[u] for u in block),
                slots=[dict(id=u,weight=1,padding=False,paired=False,confusion=False) for u in block]))
    payload = dict(target_sha=file_hash(data/'MANIFEST.json'), world=world, epochs=epochs,
                   lengths=lengths, design=design, counts=counts, updates=updates, finite=[first, second],
                   acoustic_engine=ENGINE, cache=dict(pin, path='/jev-stage2-acoustics/index.json'),**extra)
    commit_json(entry/'optimizer-buckets.json', payload)
    return f'{source}:/jev-stage2-acoustics'


def load(entry, sha, target_sha, world, epochs):
    path = entry/'optimizer-buckets.json'
    if file_hash(path) != sha:
        raise ValueError('Stage2 optimizer plan changed')
    plan = json.loads(path.read_bytes())
    if (plan['target_sha'], plan['world'], plan['epochs']) != (target_sha, world, epochs):
        raise ValueError('Stage2 optimizer plan lineage differs')
    return plan
