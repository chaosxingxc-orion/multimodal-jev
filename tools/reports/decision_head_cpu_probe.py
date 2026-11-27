"""Read the frozen policy on CPU; extract four shared-head inputs for each disjoint quartet."""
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
from multimodal_jev.policy_identity import checkpoint_identity
from multimodal_jev.sft import initialize_adapter
from tools.reports.card_scoring_benchmark import render


def run(c):
    from transformers import Qwen3ASRProcessor
    from multimodal_jev.local_checkpoint import commit_json,commit_file
    def read(path):return json.loads(path.read_bytes())
    def checked(path,pin):
        if file_hash(path)!=pin:raise ValueError('identity differs')
        return path
    torch.set_num_threads(c['cpu_threads']); torch.set_num_interop_threads(1)
    entry=Path(c['entry']);root=Path(c['out']);root.mkdir(exist_ok=False)
    parent=read(checked(entry/'parent.json',c['parent_sha']))
    plan=read(checked(entry/'optimizer-buckets.json',c['optimizer_sha']))
    m=read(checked(entry/'targets/MANIFEST.json',plan['target_sha']))
    cards=read(checked(entry/'targets/cards.json',m['files']['cards.json']))
    panel=read(checked(Path(c['panel']),c['panel_sha']))
    if (checkpoint_identity(parent['model'])[0]!=parent['base_id'] or panel['pool_manifest']!=m['pool_manifest_sha256']
        or m['source_policy']!=parent['source_policy_id'] or not c['cpu_threads']>0 or cards['labels']!=m['candidate_ids']):
        raise ValueError('source identities differ')
    print('source verified',flush=True)
    proc,base=load_runtime(parent['model'],'cpu','bfloat16')
    proc=Qwen3ASRProcessor.from_pretrained(Path(parent['source_policy'])/'processor',local_files_only=True)
    transition=admit_stage2(parent['stage_lora_transition'],parent['source_contract'])
    lora=transition['stage1']
    adapted=initialize_adapter(base,dict(lora_rank=lora['rank'],lora_alpha=lora['alpha'],lora_execution_dtype=lora['execution_dtype']))
    head=ContextDecisionHead(**{k:parent['source_contract']['branch'][k] for k in ('hidden_size','num_heads','ffn_size','residual_scale')}).to(torch.bfloat16)
    model=ContextDecisionModel(adapted.get_base_model().model,head,parent['source_contract']['token']['id']).eval()
    checked(Path(parent['source_policy'])/'MANIFEST.json',m['source_policy_sha256'])
    load_policy(parent['source_policy'],model,expected_policy_id=m['source_policy'],expected_contract=parent['source_contract'],expected_base_id=parent['base_id'])
    dtype={'float32':torch.float32,'bfloat16':torch.bfloat16}[c['arithmetic']]
    model.requires_grad_(False).to(dtype=dtype)
    options=dict(decision_token_id=model.decision_token_id,pad_token_id=proc.tokenizer.pad_token_id,
       audio_token_id=base.config.audio_token_id,audio_chunk_size=base.config.audio_config.n_window*2,
       audio_infer_window=base.config.audio_config.n_window_infer)
    templates=[tuple(torch.tensor(cards['catalog'][v][k],dtype=torch.long) for k in ('prefix','suffix')) for v in cards['arms'][m['card_input']['arm']]]
    if [cards['catalog'][v]['id'] for v in cards['arms'][m['card_input']['arm']]]!=m['candidate_ids']:raise ValueError('order')
    cache=PackedAcoustics(plan['cache'],panel['rows'],options['audio_token_id'],allow_subset=True)
    collected=[]; captured=[]
    hook=head.projection.register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0].detach().float()))
    errors=[]
    start=time.monotonic()
    print('frozen model loaded',flush=True)
    with torch.inference_mode():
        for i,v in enumerate(panel['examples']):
            requests=[]
            for uid in v['ids']:
                requests.extend(render(cache.read(uid),[templates[k] for k in v['cards']],options,uid,m['source_policy']))
            inputs,positions=collate(requests,m['source_policy'],**options)
            inputs={k:v.to(dtype) if v.is_floating_point() else v for k,v in inputs.items()}
            captured.clear();logits=model(inputs,positions,return_logits=True).flatten().float()
            if len(captured)!=1 or captured[0].shape[:2]!=(len(logits),1): raise ValueError('projection capture geometry')
            phi=captured[0].squeeze(1);reconstructed=torch.nn.functional.linear(phi,head.projection.weight.float(),head.projection.bias.float()).flatten()
            expected=torch.tensor(v['ref']).flatten()
            errors.append((logits.sigmoid()-expected).abs().max().item())
            collected.append(dict(features=phi,logits=logits,head_rounding=float((reconstructed-logits).abs().max())))
            if i==0 or i+1==len(panel['examples']):print('quartets completed',i+1,'wall',time.monotonic()-start,flush=True)
    hook.remove()
    commit_file(root/'features.pt',lambda f:torch.save(collected,f))
    report=dict(panel=c['panel_sha'],policy=m['source_policy'],rows=len(collected),pairs=sum(len(x['logits']) for x in collected),
        cpu=True,arithmetic=c['arithmetic'],formal_parity=max(errors)<=parent['behavior_bounds']['probability_max_abs'],npu_max_abs=max(errors),
        prob_bound=parent['behavior_bounds']['probability_max_abs'],head_rounding=max(v['head_rounding'] for v in collected),
        file=file_hash(root/'features.pt'),seconds=time.monotonic()-start)
    commit_json(root/'receipt.json',report);return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('config',type=Path);a=ap.parse_args()
    print(json.dumps(run(json.loads(a.config.read_bytes())),indent=2))
