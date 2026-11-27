"""Exchange frozen Stage1/finite LoRA and head components on a retrospective CPU panel."""
import argparse
import json
from pathlib import Path
import time

import torch

from multimodal_jev.asr import load_runtime
from multimodal_jev.baseline import file_hash
from multimodal_jev.card_acoustic_pack import PackedAcoustics
from multimodal_jev.card_training_acoustics import collate
from multimodal_jev.context_decision_head import ContextDecisionHead
from multimodal_jev.context_decision_model import ContextDecisionModel
from multimodal_jev.context_policy_snapshot import load_policy
from multimodal_jev.context_stage_lora import admit_stage2
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.policy_identity import checkpoint_identity
from multimodal_jev.sft import initialize_adapter
from tools.reports.card_scoring_benchmark import render


def load(path, sha):
    if file_hash(path)!=sha:raise ValueError('digest differs: '+path.name)
    return json.loads(path.read_bytes())


def run(c):
    from transformers import Qwen3ASRProcessor
    panel=load(Path(c['panel']),c['panel_sha']);entry=Path(c['entry'])
    par=load(entry/'parent.json',panel['parent_sha'])
    plan=load(entry/'optimizer-buckets.json',panel['schedule_sha'])
    m=load(entry/'targets/MANIFEST.json',panel['target_sha'])
    cards=load(entry/'targets/cards.json',m['files']['cards.json'])
    if (plan['target_sha']!=panel['target_sha'] or checkpoint_identity(par['model'])[0]!=par['base_id']
            or not panel['source_policy']==m['source_policy']==par['source_policy_id']):
        raise ValueError('policy or target mismatch')
    torch.set_num_threads(panel['cpu_threads']);torch.set_num_interop_threads(1)
    sources=[Path(par['source_policy']), Path(c['end_snapshot'])]
    ms=[load(p/'MANIFEST.json',panel[k+'_manifest']) for p,k in zip(sources,('source','end'),strict=True)]
    if (any(v['contract']!=par['source_contract'] or v['policy_id']!=panel[k+'_policy'] for v,k in zip(ms,('source','end'),strict=True))
        or {k:v for k,v in ms[0]['files'].items() if k!='execution.pt'}!={k:v for k,v in ms[1]['files'].items() if k!='execution.pt'}):
        raise ValueError('unmatched policy contracts or processors')
    source_states=[]
    for mpol,root in zip(ms,sources,strict=True):
        if file_hash(root/'execution.pt')!=mpol['files']['execution.pt']:raise ValueError('changed execution')
        source_states.append(torch.load(root/'execution.pt',weights_only=True))
    if (source_states[0].keys()!=source_states[1].keys() or
            not torch.equal(source_states[0]['decision_token_row'],source_states[1]['decision_token_row'])):
        raise ValueError('trainable components or decision marker changed')
    _,base=load_runtime(par['model'],'cpu','bfloat16')
    proc=Qwen3ASRProcessor.from_pretrained(sources[0]/'processor',local_files_only=True)
    lora=admit_stage2(par['stage_lora_transition'],par['source_contract'])['stage1']
    adapted=initialize_adapter(base,dict(lora_rank=lora['rank'],lora_alpha=lora['alpha'],lora_execution_dtype=lora['execution_dtype']))
    dims={k:par['source_contract']['branch'][k] for k in ('hidden_size','num_heads','ffn_size','residual_scale')}
    h0=ContextDecisionHead(**dims).to(torch.bfloat16)
    model=ContextDecisionModel(adapted.get_base_model().model,h0,par['source_contract']['token']['id']).eval()
    load_policy(sources[0],model,expected_policy_id=ms[0]['policy_id'],expected_contract=par['source_contract'],expected_base_id=par['base_id'])
    model.requires_grad_(False).float();h1=ContextDecisionHead(**dims).eval()
    h1.load_state_dict({k.removeprefix('decision_head.'):v.float() for k,v in source_states[1].items() if k.startswith('decision_head.')},strict=True)
    opts=dict(decision_token_id=model.decision_token_id,pad_token_id=proc.tokenizer.pad_token_id,audio_token_id=base.config.audio_token_id,
              audio_chunk_size=base.config.audio_config.n_window*2,audio_infer_window=base.config.audio_config.n_window_infer)
    cat=[cards['catalog'][i] for i in cards['arms'][m['card_input']['arm']]]
    if [v['id'] for v in cat]!=m['candidate_ids']:raise ValueError('card order changed')
    templates=[tuple(torch.tensor(v[k],dtype=torch.long) for k in ('prefix','suffix')) for v in cat]
    cache=PackedAcoustics(plan['cache'],panel['rows'],opts['audio_token_id'],allow_subset=True)
    # Use the actual head call with the already-computed hidden states for both heads.
    # This preserves all marker, attention and card-input validation in the old model.
    from functools import partial
    other=[]
    def both(module,args,out,*,other_head):
        other.append(other_head(*args,return_logits=True).detach().flatten())
    hook=h0.register_forward_hook(partial(both,other_head=h1))
    values=[{} for _ in panel['examples']];start=time.monotonic()
    with torch.inference_mode():
        for n,state in enumerate(source_states):
            if n:
                params=dict(model.named_parameters())
                for k,v in state.items():
                    if k.startswith('backbone.'):
                        if '.lora_' not in k:raise ValueError('non-LoRA backbone mutation')
                        params[k].copy_(v)
            for i,rec in enumerate(panel['examples']):
                uid=rec['id'];policy=panel['source_policy']
                req=list(render(cache.read(uid),[templates[j] for j in rec['cards']],opts,uid,policy))
                inp,pos=collate(req,policy,**opts)
                inp={k:v.float() if v.is_floating_point() else v for k,v in inp.items()}
                other.clear();o=model(inp,pos,return_logits=True).flatten()
                if len(other)!=1 or o.shape!=other[0].shape or len(o)!=len(rec['cards']):raise ValueError('readout shape')
                values[i][str(n)+'0']=o.tolist();values[i][str(n)+'1']=other[0].tolist()
            print('completed backbone',n,flush=True)
    hook.remove()
    commit_json(Path(c['out']),dict(panel=c['panel_sha'],source=ms[0]['policy_id'],endpoint=ms[1]['policy_id'],
                arithmetic='float32',device='cpu',seconds=time.monotonic()-start,values=values))


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('job',type=Path)
    run(json.loads(a.parse_args().job.read_bytes()))
