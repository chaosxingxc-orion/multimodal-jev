"""Inference only: apply the audited terminal tensors over their exact frozen Stage1 parent."""
from pathlib import Path
import re
import sys
import tempfile

import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.evaluation_blocks import content_key
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.ordered_prefetch import OrderedPrefetch
from multimodal_jev.probe_transfer_shards import partition
from tools.reports.evaluate_single_cards import SingleCardScorer
from tools.reports.evaluate_tpo_endpoints import start_model, endpoint_config, read_parent, read, load
from tools.reports.tpo_evaluation_blocks import verify_card_inputs


def run(root, arm, device, shard=0):
    plan=read(root/'prepare.json')['plan']
    bind=plan['arms'][arm]
    path=Path('/training')/f"probe-{bind['lane']}"/'weights.pt'
    if file_hash(path)!=bind['sha256']:
        raise ValueError('unverified source checkpoint')
    snapshot=torch.load(path,map_location='cpu',weights_only=True)
    if set(snapshot)!={bind['key']}:
        raise ValueError('wrong source fold')
    state=snapshot[bind['key']]
    result={}
    block_root=root/(arm+'-blocks')
    block_root.mkdir(exist_ok=True)
    plan_id=content_key(plan)
    model=None
    for name,info in plan['panels'].items():
        entry=Path(info['entry'])
        worker=entry/'block-worker-0.json'
        if file_hash(worker)!=info['worker_sha256']:
            raise ValueError('inference spec differs')
        spec=read(worker)['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
        spec.update(parent=str(entry/'parent.json'),devices=[device])
        parent=read_parent(spec)
        c=endpoint_config(spec,parent,spec['endpoints'][name])
        verify_card_inputs(info['inputs'],spec,c)
        if c['policy_id']!=info['reference']:
            raise ValueError('source policy differs')
        if model is None:
            identity=(c['snapshot'], c['policy_id'], c['base_id'], c['contract'])
            run_dir=Path(tempfile.mkdtemp(prefix=arm+'-',dir=root))
            provider,model,dev,processor,opt,hook=start_model(c,run_dir)
            depth=bind['layer_count']
            minimum=len(model.backbone.language_model.layers)-depth
            params={}
            for k,v in model.named_parameters():
                layer=re.search(r'language_model\.layers\.(\d+)\.',k)
                if k.startswith('decision_head.projection.') or (layer and int(layer[1])>=minimum and ('.lora_A.' in k or '.lora_B.' in k)):
                    params[k]=v
            if params.keys()!=state.keys() or len(params)!=2+4*depth:
                raise ValueError('wrong late-LoRA/projection components')
            with torch.no_grad():
                for k,p in params.items():
                    x=state[k]
                    if x.shape!=p.shape or x.dtype!=p.dtype or not torch.isfinite(x).all():
                        raise ValueError('incompatible probe weight: '+k)
                    p.copy_(x)
            pid=content_key([c['policy_id'],bind['sha256'],bind['key']])
        if identity!=(c['snapshot'], c['policy_id'], c['base_id'], c['contract']):
            raise ValueError('shared model differs across panels')
        single_cfg=dict(spec['single_card'],mode=c['single_card_mode'],evaluation_cards=c.get('evaluation_cards'),
                        ontology_rules=c.get('ontology_rules', ()))
        single_cfg['cards']=dict(single_cfg['cards'],path=str(entry/'cards.json'))
        if 'test_roster' in c['cache']:
            roster=c['cache']['test_roster']
            file=entry/Path(roster['path']).name
            if file_hash(file)!=roster['sha256'] or set(read(file))!=set(info['ids']):
                raise ValueError('test roster differs')
            c['cache']['test_roster']=dict(roster,path=str(file))
        assets,candidates,encode,requests=load(c,include_requests=True,expected_cache=info['inputs'])
        by_id={r['id']:r for r in assets}
        if list(candidates)!=info['labels'] or c.get('use_source_cards',False):
            raise ValueError('incorrect transfer menu')
        single=SingleCardScorer(single_cfg,processor,candidates,opt,requests=requests)
        ids=info['ids']
        def encoded(uid):
            return by_id[uid],encode(by_id[uid])[0]
        product=[]
        width=spec['batch']*spec['queue']['batches_per_block']
        if 'block_width' in info and width!=info['block_width']:
            raise ValueError('frozen block width differs')
        assigned = partition(ids,width,shard,plan.get('shards_per_endpoint',1))
        for i,chunk in assigned:
            dest=block_root/f'{name}-{i}.json'
            binding=content_key([plan_id,pid,name,chunk])
            if dest.exists():
                saved=read(dest)
                if saved['binding']!=binding or saved['digest']!=content_key(saved['records']):
                    raise ValueError('invalid transfer inference block')
                rows=saved['records']
            else:
                with OrderedPrefetch(encoded,chunk,workers=spec['io_workers'],ahead=spec['queue']['prefetch']) as stream:
                    rows=single.score(model,dev,provider,pid,stream,check_batch=i==assigned[0][0])['records']
                commit_json(dest,dict(binding=binding,records=rows,digest=content_key(rows)))
            if [v['id'] for v in rows]!=chunk:
                raise ValueError('row order differs')
            product.extend(v['prob'] for v in rows)
        result[name]=dict(ids=[uid for _,chunk in assigned for uid in chunk],labels=candidates,prob=product,policy_id=pid)
        print(arm,name,len(product),flush=True)
    hook.remove()
    if 'shards_per_endpoint' in plan:
        commit_json(root/f'{arm}-part-{shard}.json',dict(arm=arm,shard=shard,plan=plan_id,panels=result))
    else:
        commit_json(root/(arm+'.json'),dict(arm=arm,plan=plan_id,panels=result))


if __name__=='__main__':
    run(Path('/work'),sys.argv[1],int(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 0)
