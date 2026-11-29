"""Prepare policy-blind TRAIN rule pairs and score with the verified Jev endpoint on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p, digest):
    if sha(p) != digest:
        raise ValueError(f'input identity differs: {p}')
    return json.loads(Path(p).read_bytes())


def prepare(c, a):
    m = load(a.view/'MANIFEST.json', c['ordinary_manifest_sha256'])
    rows = load(a.view/'rows.json', m['files']['rows.json'])
    roles = load(a.entry/'roles.json', c['roles_sha256'])
    bank = load(a.entry/'train-derived-68-cards-v1.json', c['bank_sha256'])['cards']
    cards = json.loads((a.entry/'compiled-single.json').read_bytes())
    if cards['config']['train_derived']['bank']['sha256'] != c['bank_sha256']:
        raise ValueError('card source differs')
    key = lambda s: hashlib.sha256(f"{c['seed']}:{s}".encode()).hexdigest()
    edges = sorted(((i,j) for i,v in bank.items() for j in v['active_peers']
                    if i < j and i in bank[j]['active_peers'] and v['supported'] and bank[j]['supported']),
                   key=lambda e:key(':'.join(e)))
    pool = [v for k,v in rows.items() if roles[k] == c['role']]
    selected, occupied, groups, hashes = [], set(), set(), set()
    for i,j in edges:
        if {i,j} & occupied:
            continue
        if any(len({v['group'] for v in pool if v['intent']==label and v['group'] not in groups})
               < c['recordings_per_class'] for label in (i,j)):
            continue
        # Outside means neither intent in this explicitly defined closed scope, not a guessed peer.
        def which(t): return 'a' if t == i else 'b' if t == j else 'outside'
        batch = []
        for t in ('a','b','outside'):
            n = 0
            for v in sorted((v for v in pool if which(v['intent']) == t),key=lambda v:key(v['id'])):
                if v['group'] in groups or v['audio_sha256'] in hashes: continue
                batch.append(dict(id=v['id'],audio=v['audio'],audio_sha256=v['audio_sha256'],
                                  group=v['group'],role=t, intent=v['intent']))
                hashes.add(v['audio_sha256']); groups.add(v['group']); n+=1
                if n==c['recordings_per_class']: break
            if n!=c['recordings_per_class']: raise ValueError('insufficient distinct TRAIN groups')
        selected.append(dict(edge=[i,j], definitions=[t.format(a=bank[i]['membership'],b=bank[j]['membership'])
                            for t in c['templates']],rows=batch))
        occupied.update((i,j))
        if len(selected)==c['families']:break
    if len(selected)!=c['families']:raise ValueError('insufficient distinct audited boundaries')
    return dict(schema='source-train-cf-panel-v2', config_sha256=sha(a.config), roster_sha256=m['files']['rows.json'],
                card_config=cards['config'], groups=selected)


def score(c,a):
    import torch
    from transformers import Qwen3ASRProcessor
    from multimodal_jev.audio_policy import load_audio
    from multimodal_jev.asr import load_runtime
    from multimodal_jev.context_decision_contract import encode_context_request
    from multimodal_jev.context_decision_model import ContextDecisionModel
    from multimodal_jev.context_model_profile import from_hf,build_head
    from multimodal_jev.context_policy_snapshot import load_policy
    from multimodal_jev.policy_identity import checkpoint_identity
    from multimodal_jev.single_card_forward import request
    from multimodal_jev.sft import initialize_adapter
    torch.set_num_threads(c['cpu_threads'])
    panel=json.loads(a.panel.read_bytes())
    if panel['config_sha256']!=sha(a.config): raise ValueError('panel config changed')
    m=load(a.policy/'MANIFEST.json',c['endpoint_manifest_sha256'])
    train=json.loads(a.training.read_bytes())
    cont=m['contract']
    if m['policy_id']!=c['policy_id'] or checkpoint_identity(train['model'])[0]!=cont['base_id']:
        raise ValueError('policy or base mismatch')
    _, base=load_runtime(train['model'],torch.device('cpu'),'bfloat16')
    (rank,alpha),={(x['rank'],x['alpha']) for x in cont['lora'].values()}
    tuned=initialize_adapter(base,dict(lora_rank=rank,lora_alpha=alpha,lora_execution_dtype='bfloat16')).eval()
    model=ContextDecisionModel(tuned.get_base_model().model,build_head(from_hf(train['model'])).bfloat16(),
                               cont['token']['id']).eval()
    load_policy(a.policy,model,expected_policy_id=c['policy_id'],expected_contract=cont,expected_base_id=cont['base_id'])
    model.float()  # CPU diagnostic, preserve exported BF16 weights, do not claim NPU operator parity.
    proc=Qwen3ASRProcessor.from_pretrained(a.policy/'processor',local_files_only=True)
    enc=json.loads(a.acoustics.read_bytes())['encoding']
    enc={k:enc[k] for k in ('decision_token_id','audio_token_id','max_tokens','prompt_layout')}
    results=[]
    with torch.inference_mode():
        for g in panel['groups']:
            queries=[request(dict(id=c['service_id'],definition=d),(),panel['card_config']) for d in g['definitions']]
            for row in g['rows']:
                if sha(row['audio'])!=row['audio_sha256']:raise ValueError('audio changed')
                audio=load_audio(row['audio']); z=[]; tokens=[]
                for query in queries:
                    inputs,pos=encode_context_request(proc,query,audio,**enc)
                    z.append(model(inputs,pos,return_logits=True).item())
                    tokens.append(hashlib.sha256(inputs['input_ids'].numpy().tobytes()).hexdigest())
                if len(set(tokens))!=len(tokens) or not all(math.isfinite(q) for q in z):
                    raise ValueError('invalid distinct worlds or nonfinite output')
                results.append(dict(id=row['id'],group=row['group'],edge=g['edge'],role=row['role'],tokens=tokens,
                                    z=z, y=[row['role'] in admitted for admitted in c['worlds']]))
            print('completed TRAIN boundary',g['edge'],len(results),flush=True)
    return dict(schema='source-train-cf-cpu-logits-v2',policy_id=m['policy_id'],panel_sha256=sha(a.panel),
                config_sha256=sha(a.config), cpu_fp32_eager=True,records=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('prepare','score'));p.add_argument('--config',type=Path,required=True)
    for k in ('entry','view','policy','training','acoustics','panel'):p.add_argument('--'+k,type=Path)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    obj=(prepare if a.mode=='prepare' else score)(json.loads(a.config.read_bytes()),a)
    a.output.write_text(json.dumps(obj,allow_nan=False)+'\n')
