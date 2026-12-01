"""Fit native 214 late LoRA on matched memberships and stream full-menu endpoints."""
import json
from pathlib import Path
import re
import numpy as np
import torch
from torch.nn import functional as F
from multimodal_jev.active_counterfactual import loss
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_file,commit_json
from tools.reports.native_boundary_worker import get


def training_schedule(c,ref,gold,groups,eq):
    idx=np.arange(len(gold))
    other=np.where(np.arange(ref.shape[1])!=gold[:,None],ref,-1).argmax(1)
    margin=ref[idx,gold]-ref[idx,other]
    strict=idx[margin<0]
    wrong=np.array([i for i in strict if ((gold==other[i])&(groups!=groups[i])).any()],dtype=int)
    protect=idx[(margin>0)&(margin<=c['probability_margin'])]
    if not len(wrong) or not len(protect): raise ValueError('missing conditional credit support')
    rng=np.random.default_rng(c['seed'])
    schedule=[]
    for step in range(c['steps']):
        a=int(rng.choice(wrong))
        matches=idx[(gold==other[a])&(groups!=groups[a])]
        weights=ref[matches,gold[a]].astype(float)**c['sampling_power']
        b=int(rng.choice(matches,p=weights/weights.sum()))
        i,j,k=eq[step%2][rng.integers(len(eq[step%2]))]
        selected=[a,b,int(rng.choice(protect)),int(rng.choice(idx)),int(i),int(j)]
        schedule.append((selected,int(k)))
    return schedule


def fit(c,root,lane,physical):
    from multimodal_jev.card_acoustic_pack import PackedAcoustics
    from multimodal_jev.card_acoustic_reuse import score
    from multimodal_jev.card_attention_groups import by_length
    from multimodal_jev.card_language_projection import combined_language
    from multimodal_jev.policy_identity import checkpoint_identity
    from tools.reports.evaluate_tpo_endpoints import start_model
    from tools.reports.card_scoring_benchmark import render
    entry=Path(c['entry']); parent=get(entry/'parent.json',c['parent_sha'])
    cards=get(entry/'targets/cards.json',c['cards_sha'])
    src=get(root/'panel.json',c['panel_sha'])
    if file_hash(root/'panel.npz')!=c['arrays_sha'] or cards['labels']!=src['labels'] or checkpoint_identity(parent['model'])[0]!=parent['base_id']:
        raise ValueError('unbound source panel or base')
    with np.load(root/'panel.npz',allow_pickle=False) as f:
        data={k:f[k] for k in f.files}
    dest=root/f'probe-{lane}';dest.mkdir()
    contract=dict(model=parent['model'],snapshot=parent['source_policy'],policy_id=parent['source_policy_id'],
                  contract=parent['source_contract'],base_id=parent['base_id'],physical_devices=[physical],eval_single_validation=True,
                  max_model_len=parent['view_execution']['max_input_tokens'],reference_inference=dict(torch_threads=c['threads'],seed=c['seed']))
    provider,model,device,_,opt,handle=start_model(contract,dest)
    k=len(cards['labels']); tiles=[tuple(torch.tensor(cards['catalog'][j][a]) for a in ('prefix','suffix')) for j in cards['arms'][c['card_arm']]]
    cache=PackedAcoustics(get(entry/'optimizer-buckets.json',c['buckets_sha'])['cache'],{r['id']:r for r in src['rows']},opt['audio_token_id'],allow_subset=True)
    policy=parent['source_policy_id']
    def mk(i,indices):
        uid=data['ids'][i]; sound=cache.read(uid)
        return [row for j,row in enumerate(render(sound,tiles,opt,uid,policy)) if j in indices]
    arm=c['probe_pairs'][lane//2][lane%2]; spec=c['arms'][arm]; layers=len(model.backbone.language_model.layers)
    params={}
    for name,v in model.named_parameters():
        m=re.search(r'language_model\.layers\.(\d+)\.',name)
        lora=bool(m and int(m[1])>=layers-spec['depth'] and ('.lora_A.' in name or '.lora_B.' in name))
        enabled=lora or name.startswith('decision_head.projection.')
        v.requires_grad_(enabled)
        if enabled: params[name]=v
    if len(params)!=2+4*spec['depth']: raise ValueError(f'unexpected trainable parameters: {list(params)}')
    initial={name:t.detach().clone() for name,t in params.items()}
    reference=data['baseline']; gold=data['gold']; groups=data['groups']
    n=c['train_per_fold']; hold=n*len(c['rounds'])
    trace={}; snapshots={}; predictions={'baseline':reference[hold:]}
    parity=0.
    for r in c['rounds']:
        with torch.no_grad():
            for name,v in params.items():v.copy_(initial[name])
        # The model computes with native BF16; Adam updates a persistent FP32 master.
        master=[torch.nn.Parameter(v.float().detach().clone()) for v in params.values()]
        optimizer=torch.optim.Adam(master,lr=c['lr'])
        key=f'{arm}_{r}';tr=[];start=r*n;ref=reference[start:start+n];y=gold[start:start+n]
        other=np.where(np.arange(k)!=y[:,None],ref,-1).argmax(1)
        sch=training_schedule(c,ref,y,groups[start:start+n],[data[f'{r}_{s}'] for s in (0,1)])
        for step,(rows,equity) in enumerate(sch):
            needed=[{int(y[i]),int(other[i])} for i in rows]
            needed[0].add(int(y[rows[1]]));needed[1].add(int(y[rows[0]]))
            needed[2]=set(range(k));needed[c['replay_index']]=set(range(k))
            needed[-2].add(equity);needed[-1].add(equity)
            # One forward and gradient per distinct (audio,card), even when roles overlap.
            union={}
            for i,cols in zip(rows,needed):union.setdefault(i,set()).update(cols)
            keys=[(i,j) for i in union for j in sorted(union[i])]
            items=[item for i in union for item in mk(start+i,union[i])]
            chunks=[items[j:j+c['forward_cards']] for j in range(0,len(items),c['forward_cards'])]
            def forward(chunk):
                return provider.forward(model,chunk,device=device,dtype=torch.bfloat16,policy_id=policy,**opt).flatten()
            with torch.no_grad():
                old=torch.cat([forward(chunk) for chunk in chunks])
            vec=old.detach().requires_grad_()
            base=torch.tensor(ref[rows],device=device);mat=base.logit()
            coordinates={pair:i for i,pair in enumerate(keys)}
            for pos,(i,cols) in enumerate(zip(rows,needed)):
                cols=sorted(cols);mat[pos,cols]=vec[[coordinates[i,j] for j in cols]]
            if step==0:
                err=float((mat.sigmoid()-base).abs().max())
                if err>c['projection_parity']:raise ValueError(f'initial native probability difference {err}')
                parity=max(parity,err)
            objective=loss(mat,base,torch.tensor(y[rows],device=device),equity,spec,c)
            credit,=torch.autograd.grad(objective,vec)
            for v in params.values():v.grad=None
            for i,chunk in enumerate(chunks):
                part=credit[i*c['forward_cards']:i*c['forward_cards']+len(chunk)]
                if part.abs().max().item():
                    forward(chunk).backward(part)
            if any(v.grad is None for v in params.values()):raise ValueError('unconnected parameter')
            old_w=[v.detach().clone() for v in master]
            optimizer.zero_grad()
            for v,u in zip(params.values(),master):u.grad=v.grad.detach().float()
            norm=torch.nn.utils.clip_grad_norm_(master,c['grad_clip'],error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                delta=[u-a for u,a in zip(master,old_w)]
                for back in range(c['max_backtracks']+1):
                    for p,u,a,d in zip(params.values(),master,old_w,delta):
                        u.copy_(a+(0.5**back)*d); p.copy_(u)
                    new=torch.cat([forward(chunk) for chunk in chunks])
                    kl=(F.softplus(new)-F.softplus(old)-old.sigmoid()*(new-old)).mean().item()
                    if np.isfinite(kl) and kl<=c['max_step_kl']:break
                else:raise ValueError('actual macro KL exceeds limit')
            tr.append([objective.item(),kl,back,norm.item()])
            if step<3 or step==c['steps']-1:print(key,step+1,tr[-1],flush=True)
        snapshots[key]={name:v.detach().cpu().clone() for name,v in params.items()}
        if not any(not torch.equal(v,initial[name].cpu()) for name,v in snapshots[key].items()):
            raise ValueError('no effective BF16 update')
        commit_file(dest/f'{key}.pt',lambda f:torch.save(snapshots[key],f))
        trace[key]=tr
        with torch.inference_mode(),by_length(contiguous=True),combined_language(model,c['projections']):
            preds=[]
            for i in range(hold,len(gold)):
                record=mk(i,set(range(k)));order=sorted(range(k),key=lambda j:record[j]['inputs']['input_ids'].numel())
                z=score(model,[record[j] for j in order],device,policy,opt,split_lengths=False,text_only=True)
                preds.append(z.flatten()[np.argsort(order).tolist()].sigmoid().cpu().numpy())
                if (i-hold+1)%c['eval_block']==0:
                    print(key,'scored',i-hold+1,flush=True)
            predictions[key]=np.stack(preds)
        commit_file(dest/f'{key}.npz',lambda f:np.savez(f,prob=predictions[key]))
    commit_file(dest/'predictions.npz',lambda f:np.savez(f,**predictions))
    commit_file(dest/'weights.pt',lambda f:torch.save(snapshots,f))
    commit_json(dest/'fit.json',dict(trace=trace,predictions=file_hash(dest/'predictions.npz'),weights=file_hash(dest/'weights.pt'),
                replay_max=parity,device=torch.npu.get_device_name(0),peak_bytes=int(torch.npu.max_memory_allocated(0)),
                initial_head=policy,trainable=list(params)))
