"""Compare deployed singleton, mixed batch and cached inference on identical TRAIN recordings."""
import argparse
import json
from pathlib import Path

import torch


@torch.inference_mode()
def check(c, count, output, regressions=()):
    from multimodal_jev.card_acoustic_pack import PackedAcoustics
    from multimodal_jev.projected_audio_pack import ProjectedAudioPack
    from multimodal_jev.card_training_acoustics import collate_projected
    from multimodal_jev.context_policy_artifacts import read_execution_bundle
    from multimodal_jev.qwen3_asr_provider import Qwen3ASR
    from tools.reports.context_transfer_macro_parity import load_native_reference
    from multimodal_jev.baseline import file_hash
    from multimodal_jev.local_checkpoint import commit_json
    Qwen3ASR.initialize_actor_runtime()
    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True)
    device = torch.device('npu', 0)
    policy = c['source_policy_id']
    bundle = read_execution_bundle(c['source_policy'], expected_policy_id=policy,
                                   expected_contract=c['source_contract'], expected_base_id=c['base_id'])
    model, _, base, handle = load_native_reference(dict(c, snapshot=c['source_policy'], policy_id=policy,
        contract=c['source_contract'], eval_single_validation=True), bundle, output, device)
    opts = Qwen3ASR.collation(base, Qwen3ASR.processor(bundle['processor']), model)
    pin = c['packed_acoustics']
    data = json.loads(Path(pin['path']).read_bytes())['entries']
    ordered = sorted(data, key=lambda uid: (data[uid][4], uid))
    if not 2 <= count <= len(data) or len(regressions) >= count:
        raise ValueError('invalid probe size')
    ids = list(dict.fromkeys([*regressions, *(ordered[(len(ordered)-1)*i//(count-1)] for i in range(count))]))[:count]
    pop = {uid: dict(audio_sha256=data[uid][3]) for uid in ids}
    raw = PackedAcoustics(pin, pop, opts['audio_token_id'], allow_subset=True)
    cache = ProjectedAudioPack(c['projected_audio'], pop, opts['audio_token_id'], allow_subset=True)
    spec = c['single_card']
    if file_hash(spec['path']) != spec['sha256']:
        raise ValueError('changed semantic rules')
    templates = json.loads(Path(spec['path']).read_bytes())['catalog']
    rows, cached = [], []
    for i, uid in enumerate(ids):
        acoustic, frames = raw.read(uid), cache.read(uid)
        t = templates[i % len(templates)]
        tokens = torch.cat([torch.tensor(t['prefix']), acoustic['input_ids'][0], torch.tensor(t['suffix'])])[None]
        row = dict(request_id=uid, policy_id=policy, positions=(tokens[0]==model.decision_token_id).nonzero().T,
                   inputs=dict(acoustic, input_ids=tokens, attention_mask=torch.ones_like(tokens)))
        rows.append(row)
        cached.append(dict(row, inputs=dict(input_ids=tokens,projected_audio=frames['projected_audio'])))
    singleton = torch.cat([Qwen3ASR.forward(model,[r],device=device,dtype=torch.bfloat16,policy_id=policy,**opts) for r in rows])
    errors = {}
    for order in (list(range(len(rows))), list(reversed(range(len(rows))))):
        group = [rows[i] for i in order]
        batch = Qwen3ASR.forward(model, group, device=device,dtype=torch.bfloat16,policy_id=policy,**opts)
        pack,pos = collate_projected([cached[i] for i in order],policy,**opts)
        replay = model({k:v.to(device) for k,v in pack.items()},pos.to(device),return_logits=True)
        ref = singleton[order]
        for name,x in [('batch',batch),('cache',replay)]:
            errors[name] = max(errors.get(name,0), (x.sigmoid()-ref.sigmoid()).abs().max().item())
    probs = [(r['inputs']['input_features'],r['inputs']['input_features_mask']) for r in rows]
    width = max(f.shape[-1] for f,_ in probs)
    args = [torch.cat([torch.nn.functional.pad(x[i],(0,width-x[i].shape[-1])) for x in probs]).to(device) for i in (0,1)]
    audio = model.backbone.get_audio_features(*args,return_dict=True).pooler_output
    archive = torch.cat([r['inputs']['projected_audio'] for r in cached]).to(device)
    finite = all(torch.isfinite(x).all().item() for x in (audio,archive,singleton,batch,replay))
    result = dict(count=len(rows), ids=ids, policy_id=policy, orders=2, probability_max_abs=errors,
                  projected_max_abs=(audio-archive).abs().max().item(), projection_equal=torch.equal(audio,archive),
                  atol=c['parity_probability_atol'], finite=finite)
    result['passed'] = finite and result['projection_equal'] and max(errors.values())<=result['atol']
    commit_json(output/'parity.json',result)
    print(json.dumps(result),flush=True)
    return result['passed']


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--count',type=int,required=True)
    parser.add_argument('--regression',action='append',default=[])
    args=parser.parse_args()
    raise SystemExit(0 if check(json.loads(args.config.read_bytes()),args.count,args.output,args.regression) else 1)
