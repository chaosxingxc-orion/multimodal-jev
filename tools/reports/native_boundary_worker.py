"""Run the native 214 probability projection on an isolated Ascend device."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json, commit_file


def get(path, pin):
    if file_hash(path) != pin:
        raise ValueError(f'changed input: {path}')
    return json.loads(path.read_bytes())


def extract(cfg, root, ordinal, physical):
    from multimodal_jev.card_acoustic_pack import PackedAcoustics
    from multimodal_jev.card_acoustic_reuse import score
    from multimodal_jev.card_attention_groups import by_length
    from multimodal_jev.card_language_projection import combined_language
    from multimodal_jev.policy_identity import checkpoint_identity
    from tools.reports.card_scoring_benchmark import render
    from tools.reports.evaluate_tpo_endpoints import start_model

    entry = Path(cfg['entry'])
    parent = get(entry/'parent.json',cfg['parent_sha'])
    catalog = get(entry/'targets/cards.json',cfg['cards_sha'])
    cache = get(entry/'optimizer-buckets.json',cfg['buckets_sha'])['cache']
    local = root/f'lane-{ordinal}'
    local.mkdir(exist_ok=True)
    p = get(root/'panel.json',cfg['panel_sha'])
    ref = np.load(root/'panel.npz',allow_pickle=False)['baseline']
    if catalog['labels'] != p['labels'] or checkpoint_identity(parent['model'])[0] != parent['base_id']:
        raise ValueError('model or card catalog differs')
    policy = parent['source_policy_id']
    contract = dict(model=parent['model'],snapshot=parent['source_policy'],policy_id=policy,
                    contract=parent['source_contract'], base_id=parent['base_id'],physical_devices=[physical],
                    max_model_len=parent['view_execution']['max_input_tokens'], eval_single_validation=True,
                    reference_inference=dict(torch_threads=cfg['threads'],seed=cfg['seed']))
    _, model, device, _, opts, _ = start_model(contract,local)
    tiles = [(torch.tensor(catalog['catalog'][c]['prefix']),torch.tensor(catalog['catalog'][c]['suffix']))
             for c in catalog['arms'][cfg['card_arm']]]
    rows = p['rows']
    cache = PackedAcoustics(cache,{r['id']:r for r in rows},opts['audio_token_id'],allow_subset=True)
    captured = []
    def capture(module,args):
        captured.append(args[0].detach().reshape(-1,module.in_features))
    handle = model.decision_head.projection.register_forward_pre_hook(capture)
    proj = model.decision_head.projection
    wb = {'weight':proj.weight.detach().cpu(), 'bias':proj.bias.detach().cpu()}
    if ordinal == 0 and not (root/'head.pt').exists():
        commit_file(root/'head.pt',lambda f:torch.save(wb,f))
    seen = []
    size = cfg['recordings_per_block']
    with torch.inference_mode(), by_length(contiguous=True), combined_language(model,cfg['projections']):
        for block, start in enumerate(range(0,len(rows),size)):
            if block % cfg['feature_workers'] != ordinal:
                continue
            target = root/f'features-{block}.pt'
            receipt = target.with_suffix('.json')
            if receipt.exists():
                meta=json.loads(receipt.read_bytes())
                if meta['sha256']!=file_hash(target) or meta['panel']!=cfg['panel_sha']:
                    raise ValueError('changed completed feature block')
                seen.append(meta)
                continue
            states=[]
            errors=[]
            for idx in range(start,min(start+size,len(rows))):
                uid=rows[idx]['id']
                cards=list(render(cache.read(uid),tiles,opts,uid,policy))
                order=sorted(range(len(cards)),key=lambda i: cards[i]['inputs']['input_ids'].numel())
                inv=np.argsort(order).tolist()
                captured.clear()
                logits=score(model,[cards[i] for i in order],device,policy,opts,split_lengths=False,text_only=True)
                v=torch.cat(captured).index_select(0,torch.tensor(inv,device=device))
                pred=logits.flatten()[inv].sigmoid().float().cpu().numpy()
                err=float(np.abs(pred-ref[idx]).max())
                if err>cfg['projection_parity']:
                    raise ValueError(f'Stage1 replay differs at {uid}: {err}')
                states.append(v.cpu())
                errors.append(err)
            commit_file(target,lambda f:torch.save(torch.stack(states),f))
            meta=dict(block=block,start=start,rows=len(states),max_error=max(errors),panel=cfg['panel_sha'],sha256=file_hash(target))
            commit_json(receipt,meta)
            seen.append(meta)
            if len(seen)==1 or len(seen)%10==0:
                print(json.dumps(meta),flush=True)
    handle.remove()
    commit_json(local/'done.json',dict(blocks=seen,device=torch.npu.get_device_name(0),policy=policy))


def fit(cfg, root, lane=None):
    from multimodal_jev.counterfactual_boundary import decision_loss
    from tools.reports.counterfactual_readout_trial import partners
    p = get(root/'panel.json',cfg['panel_sha'])
    if file_hash(root/'panel.npz')!=cfg['arrays_sha']:
        raise ValueError('panel changed')
    with np.load(root/'panel.npz',allow_pickle=False) as f:
        panel={k:f[k] for k in f.files}
    n=len(p['rows'])
    device=torch.device('npu:0')
    feature_dir = Path(cfg['features']) if lane is not None else root
    blocks=[]
    for block,start in enumerate(range(0,n,cfg['recordings_per_block'])):
        path=feature_dir/f'features-{block}.pt'
        meta=json.loads(path.with_suffix('.json').read_bytes())
        if meta['start']!=start or meta['panel']!=cfg['panel_sha'] or meta['sha256']!=file_hash(path):
            raise ValueError('feature content differs')
        blocks.append(torch.load(path,weights_only=True))
    features=torch.cat(blocks).to(device)
    del blocks
    head=torch.load(feature_dir/'head.pt',weights_only=True)
    gold=torch.from_numpy(panel['gold']).to(device)
    base=panel['baseline']
    groups=panel['groups']
    # BF16 projection with FP32 master weights matches the deployed head at initialization.
    def project(inputs,w,b):
        return F.linear(inputs,w.to(inputs.dtype),b.to(inputs.dtype)).squeeze(-1).float()
    predictions={}
    traces={}
    weights={}
    w,b=[head[name].to(device).float() for name in ('weight','bias')]
    replay=project(features,w,b).sigmoid().cpu().numpy()
    err=float(np.abs(replay-base).max())
    if err>cfg['projection_parity']:
        raise ValueError(f'BF16 native projection differs: {err}')
    train_n=cfg['train_per_fold']
    hold=len(cfg['rounds'])*train_n
    predictions['baseline']=base[hold:]
    for r in cfg['rounds']:
        batch=slice(r*train_n,(r+1)*train_n)
        yy=gold[batch]
        ref=base[batch]
        x=features[batch]
        candidates=torch.tensor(np.argsort(-ref,axis=1,kind='stable')[:,:cfg['work_top']].copy(),device=device)
        pairs=[partners(ref,panel['gold'][batch],groups[batch],cfg,cfg['seed']+r,hard).to(device) for hard in (False,True)]
        equiv=[torch.from_numpy(panel[f'eq_{r}_{s}']).to(device) for s in (0,1)]
        threshold=float(np.log(p['threshold']['threshold']/(1-p['threshold']['threshold'])))
        active = cfg['arms'] if lane is None else [cfg['probe_pairs'][lane//2][lane%2]]
        for arm in active:
            spec=cfg['arms'][arm]
            weight=w.detach().clone().requires_grad_()
            bias=b.detach().clone().requires_grad_()
            opt=torch.optim.Adam([weight,bias],lr=cfg['learning_rate'])
            trace=[]
            for step in range(cfg['steps']):
                z=project(x,weight,bias)
                loss=decision_loss(z,yy,candidates,threshold,pairs[int(spec['hard'])],equiv,spec,cfg)
                opt.zero_grad()
                loss.backward()
                old=[v.detach().clone() for v in (weight,bias)]
                opt.step()
                with torch.no_grad():
                    delta=[v-a for v,a in zip((weight,bias),old)]
                    for back in range(cfg['max_backtracks']+1):
                        for v,a,d in zip((weight,bias),old,delta):
                            v.copy_(a + d * (0.5**back))
                        u=project(x,weight,bias)
                        kl=(F.softplus(u)-F.softplus(z)-z.sigmoid()*(u-z)).mean().item()
                        if np.isfinite(kl) and kl<=cfg['max_step_kl']:
                            break
                    else:
                        raise ValueError('KL limit failed')
                    trace.append([loss.item(),kl,back])
            with torch.no_grad():
                k=f'{arm}_{r}'
                predictions[k]=project(features[hold:],weight,bias).sigmoid().cpu().numpy()
                traces[k]=trace
                weights[k]=dict(weight=weight.to(torch.bfloat16).cpu(),bias=bias.to(torch.bfloat16).cpu())
                print(k,trace[0],trace[-1],flush=True)
    root=root if lane is None else root/f'probe-{lane}'
    root.mkdir(exist_ok=True)
    commit_file(root/'predictions.npz',lambda f:np.savez(f,**predictions))
    commit_file(root/'weights.pt',lambda f:torch.save(weights,f))
    commit_json(root/'fit.json',dict(device=torch.npu.get_device_name(0),torch=str(torch.__version__),trace=traces,
                predictions=file_hash(root/'predictions.npz'),weights=file_hash(root/'weights.pt'),replay_max=err,
                initial_head=file_hash(feature_dir/'head.pt'),peak_bytes=int(torch.npu.max_memory_allocated(0))))


if __name__=='__main__':
    import torch_npu
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('extract','fit','paired','active','business','business-train','business-confirm'))
    parser.add_argument('root',type=Path)
    parser.add_argument('ordinal',type=int)
    parser.add_argument('physical',type=int)
    args=parser.parse_args()
    cfg=json.loads((args.root/'run.json').read_bytes())
    torch.npu.set_device(0)
    torch.npu.matmul.allow_hf32=False
    torch.set_num_threads(cfg['threads'])
    if args.mode in ('business-train','business-confirm'):
        from tools.reports.business_routing_worker import fit
        phase=args.mode.split('-')[1]
        lane,shard=divmod(args.ordinal,cfg['confirmation_shards']) if phase=='confirm' else (args.ordinal,0)
        fit(cfg,args.root,lane,args.physical,phase,shard)
    elif args.mode=='business':
        from tools.reports.business_routing_worker import fit as fit_business
        fit_business(cfg,args.root,args.ordinal,args.physical)
    elif args.mode=='active':
        from tools.reports.active_edge_worker import fit as fit_active
        fit_active(cfg,args.root,args.ordinal,args.physical)
    elif args.mode=='extract':
        extract(cfg,args.root,args.ordinal,args.physical)
    else:
        fit(cfg,args.root,args.ordinal if args.mode=='paired' else None)
