"""Run a frozen Stage1 actor, training only its registered late LoRA and probability projection."""
import json
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from multimodal_jev.baseline import file_hash
from multimodal_jev.card_acoustic_pack import PackedAcoustics
from multimodal_jev.card_acoustic_reuse import score
from multimodal_jev.card_attention_groups import by_length
from multimodal_jev.card_language_projection import combined_language
from multimodal_jev.local_checkpoint import commit_file,commit_json
from multimodal_jev.ordered_prefetch import OrderedPrefetch
from multimodal_jev.policy_identity import checkpoint_identity
from tools.reports.business_routing_batch import macro,objective,selected_cells
from tools.reports.card_scoring_benchmark import render
from tools.reports.evaluate_tpo_endpoints import start_model
from tools.reports.native_boundary_worker import get


def fit(c,root,lane,physical,phase=None,shard=0):
    entry=Path(c['entry']); parent=get(entry/'parent.json',c['parent_sha'])
    cards=get(entry/'targets/cards.json',c['cards_sha']); panel=get(root/'panel.json',c['panel_sha'])
    if 'route_cutoff' in panel:c=dict(c,route_cutoff=panel['route_cutoff'])
    pid=parent['source_policy_id']
    if (file_hash(root/'panel.npz')!=c['arrays_sha'] or checkpoint_identity(parent['model'])[0]!=parent['base_id']
            or pid!=panel['source_policy'] or cards['labels']!=panel['labels']): raise ValueError('unverified actor, reference or menu')
    with np.load(root/'panel.npz',allow_pickle=False) as f: data={k:f[k] for k in f.files}
    dest=root/f'probe-{lane}';dest.mkdir(exist_ok=True)
    # start_model writes an immutable runtime receipt. A resumed reader gets its own runtime directory.
    import tempfile
    width=c.get('confirmation_shards',1)
    if phase=='confirm' and not 0<=shard<width:raise ValueError('invalid confirmation shard')
    runtime=Path(tempfile.mkdtemp(prefix='load-',dir=dest))
    spec=dict(model=parent['model'],snapshot=parent['source_policy'],policy_id=pid,contract=parent['source_contract'],
              base_id=parent['base_id'],physical_devices=[physical],eval_single_validation=True,
              max_model_len=parent['view_execution']['max_input_tokens'],reference_inference=dict(torch_threads=c['threads'],seed=c['seed']))
    provider,model,device,_,opt,handle=start_model(spec,runtime)
    rows=panel['rows']; pack=PackedAcoustics(get(entry/'optimizer-buckets.json',c['buckets_sha'])['cache'],
            {r['id']:r for r in rows},opt['audio_token_id'],allow_subset=True)
    tiles=[tuple(torch.tensor(cards['catalog'][j][s]) for s in ('prefix','suffix')) for j in cards['arms'][c['card_arm']]]
    task=c['fold_tasks'][lane] if c.get('fold_tasks') else None
    arm=task['arm'] if task else c['probe_pairs'][lane//2][lane%2]
    depth=c['layer_count']; layers=len(model.backbone.language_model.layers)
    params={}
    for name,p in model.named_parameters():
        m=re.search(r'language_model\.layers\.(\d+)\.',name)
        enable=name.startswith('decision_head.projection.') or bool(m and int(m[1])>=layers-depth and ('.lora_A.' in name or '.lora_B.' in name))
        p.requires_grad_(enable)
        if enable:params[name]=p
    if len(params)!=2+4*depth:raise ValueError('unexpected number of trainable parameters')
    def items(i):
        uid=data['ids'][i]
        if uid!=rows[i]['id']:raise ValueError('audio/menu order differs')
        return list(render(pack.read(uid),tiles,opt,uid,pid))
    def native(chunk):
        return provider.forward(model,chunk,device=device,dtype=torch.bfloat16,policy_id=pid,**opt).flatten().float()
    def batches(seq):
        width=c['forward_cards']
        return [seq[i:i+width] for i in range(0,len(seq),width)]
    def fast(seq):
        order=sorted(range(len(seq)),key=lambda j:seq[j]['inputs']['input_ids'].numel())
        with torch.inference_mode(),by_length(contiguous=True),combined_language(model,c['projections']):
            z=score(model,[seq[j] for j in order],device,pid,opt,split_lengths=False,text_only=True).flatten()
            return z.float().sigmoid()[np.argsort(order).tolist()].cpu().numpy()
    initial={k:v.detach().clone() for k,v in params.items()}
    snapshots={}; trace={}; parity={}; hold=panel['hold_offset']
    predictions={'baseline':data['baseline'][hold:]}
    rcount=c['real_confirm']
    select=np.r_[np.linspace(hold,hold+rcount-1,c['parity_samples_per_stratum'],dtype=int),
                 np.linspace(hold+rcount,len(rows)-1,c['parity_samples_per_stratum'],dtype=int)]
    def parity_check(expected=None):
        maxerr=0.
        for i in select:
            seq=items(i)
            with torch.no_grad(): raw=torch.cat([native(group) for group in batches(seq)]).sigmoid().cpu().numpy()
            pred=fast(seq)
            diff=float(np.abs(pred-raw).max())
            if expected is not None:diff=max(diff,float(np.abs(expected[i]-raw).max()))
            if (not np.isfinite(diff) or diff>c['projection_parity'] or pred.argmax()!=raw.argmax()
                    or (expected is not None and expected[i].argmax()!=raw.argmax())):
                raise ValueError(f'native and deployed full menu differ: {i}, {diff}')
            maxerr=max(maxerr,diff)
        return maxerr
    parity['initial']=parity_check(data['baseline'])
    binding=dict(panel=c['arrays_sha'],metadata=c['panel_sha'],arm=arm,run=file_hash(root/'run.json'),
                 source=file_hash(root/'source.tgz'))
    for r in ([task['fold']] if task else c['rounds']):
        key=f'{arm}_{r}'
        params_path=dest/f'{key}.pt';train_receipt=dest/f'{key}.json'
        if task and 'reuse' in task:
            proof=task['reuse']
            old=Path(proof['path'])
            if file_hash(old/'weights.pt')!=proof['weights'] or file_hash(old/'fit.json')!=proof['fit']:
                raise ValueError('screen endpoint changed')
            state=torch.load(old/'weights.pt',map_location='cpu',weights_only=True)[key]
            tr=get(old/'fit.json',proof['fit'])['trace'][key]
            if state.keys()!=params.keys() or len(tr)!=c['steps']:
                raise ValueError('source endpoint has incompatible tensors or optimizer history')
            if not params_path.exists():
                commit_file(params_path,lambda f:torch.save(state,f))
            checked=torch.load(params_path,map_location='cpu',weights_only=True)
            if checked.keys()!=state.keys() or any(not torch.equal(state[k],checked[k]) for k in state):
                raise ValueError('restored screen weights differ')
            if not train_receipt.exists():
                commit_json(train_receipt,dict(binding=binding,weights=file_hash(params_path),trace=tr,restored=proof))
        if phase=='confirm' and not train_receipt.is_file():raise ValueError('missing training endpoint')
        if train_receipt.exists():
            rec=json.loads(train_receipt.read_bytes())
            if rec['binding']!=binding or rec['weights']!=file_hash(params_path) or len(rec['trace'])!=c['steps']:
                raise ValueError('incomplete existing trained fold')
            state=torch.load(params_path,weights_only=True)
            if set(state)!=set(params): raise ValueError('restored parameter names differ')
            with torch.no_grad():
                for k,p in params.items():p.copy_(state[k])
            tr=rec['trace']
        else:
            with torch.no_grad():
                for k,p in params.items():p.copy_(initial[k])
            master=[torch.nn.Parameter(v.detach().float().clone()) for v in params.values()]
            optim=torch.optim.Adam(master,lr=c['lr'])
            tr=[]
            for step in range(c['steps']):
                h,e,u=macro(data,c,r,step)
                keys=selected_cells(data,h,e,u); by_id={i:items(i) for i in dict(keys)}
                # No forward ever mixes recordings with different acoustic windows.
                groups={i:[] for i in by_id}
                for i,j in keys:groups[i].append(by_id[i][j])
                chunks=[chunk for rows_i in groups.values() for chunk in batches(rows_i)]
                with torch.no_grad():old=torch.cat([native(chunk) for chunk in chunks])
                if step==0:
                    expected=np.array([data['baseline'][i,j] for i,j in keys])
                    err=float(np.max(abs(old.sigmoid().cpu().numpy()-expected)))
                    if not np.isfinite(err) or err>c['projection_parity']:raise ValueError(f'initial batch score drift {err}')
                leaf=old.detach().requires_grad_()
                cost,parts=objective(leaf,keys,data,h,e,u,c,arm); credit,=torch.autograd.grad(cost,leaf)
                for p in params.values():p.grad=None
                for group,dc in zip(chunks,credit.split([len(chunk) for chunk in chunks]),strict=True):
                    if torch.any(dc!=0):native(group).backward(dc)
                optim.zero_grad(); prev=[v.detach().clone() for v in master]
                for p,v in zip(params.values(),master,strict=True):
                    if p.grad is None:raise ValueError('disconnected training target')
                    v.grad=p.grad.detach().float()
                norm=torch.nn.utils.clip_grad_norm_(master,c['grad_clip'],error_if_nonfinite=True);optim.step()
                with torch.no_grad():
                    delta=[v-a for v,a in zip(master,prev,strict=True)]
                    for back in range(c['max_backtracks']+1):
                        for v,p,a,d in zip(master,params.values(),prev,delta,strict=True):
                            v.copy_(a+2**(-back)*d);p.copy_(v)
                        new=torch.cat([native(group) for group in chunks])
                        kl=(F.softplus(new)-F.softplus(old)-old.sigmoid()*(new-old)).mean().item()
                        if np.isfinite(kl) and -c['projection_parity']<=kl<=c['max_step_kl']:break
                    else:raise ValueError('actual native macro KL exceeded')
                tr.append([cost.item(),kl,back,norm.item()])
                if step<3 or step==c['steps']-1:
                    print(key,step+1,tr[-1],{k:v.item() for k,v in parts.items()},flush=True)
            state={k:p.detach().cpu().clone() for k,p in params.items()}
            if all(torch.equal(p,initial[k].cpu()) for k,p in state.items()):raise ValueError('no deployed weight changed')
            commit_file(params_path,lambda f:torch.save(state,f))
            commit_json(train_receipt,dict(binding=binding,weights=file_hash(params_path),trace=tr))
        if phase=='train':
            handle.remove()
            return
        snapshots[key]=state;trace[key]=tr
        parity[key]=parity_check()
        blocks=[]
        for offset in range(hold+shard*c['eval_block'],len(rows),c['eval_block']*(width if phase=='confirm' else 1)):
            stop=min(len(rows),offset+c['eval_block'])
            p=dest/f'{key}-confirm-{offset}.npy'; receipt=p.with_suffix('.json')
            req=dict(binding=binding,weights=file_hash(params_path),start=offset,stop=stop)
            if receipt.is_file():
                saved=json.loads(receipt.read_bytes())
                if saved!=dict(req,sha256=file_hash(p)):raise ValueError('invalid existing prediction block')
                values=np.load(p,allow_pickle=False)
            else:
                with OrderedPrefetch(items,range(offset,stop),workers=c['io_workers'],ahead=c['eval_ahead']) as stream:
                    values=np.stack([fast(seq) for seq in stream])
                if values.shape!=(stop-offset,len(tiles)) or not np.isfinite(values).all():raise ValueError('partial scores')
                commit_file(p,lambda f:np.save(f,values))
                commit_json(receipt,dict(req,sha256=file_hash(p)))
            blocks.append(values)
            print(key,'scored',stop-hold,flush=True)
        if phase=='confirm':
            commit_json(dest/f'{key}-shard-{shard}.json',dict(binding=binding,weights=file_hash(params_path),
                        parity=parity,parity_examples=select.tolist(),peak_bytes=int(torch.npu.max_memory_allocated(0)),
                        device=torch.npu.get_device_name(0),shard=shard))
            handle.remove()
            return
        predictions[key]=np.concatenate(blocks)
    handle.remove()
    commit_file(dest/'predictions.npz',lambda f:np.savez(f,**predictions))
    commit_file(dest/'weights.pt',lambda f:torch.save(snapshots,f))
    commit_json(dest/'fit.json',dict(device=torch.npu.get_device_name(0),peak_bytes=int(torch.npu.max_memory_allocated(0)),
                paired_parity=parity,parity_examples=select.tolist(),replay_max=max(parity.values()),initial_head=pid,
                trace=trace,weights=file_hash(dest/'weights.pt'),predictions=file_hash(dest/'predictions.npz')))
