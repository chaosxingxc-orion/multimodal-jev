"""One independently attended sequence per (audio, card); combine logits only for the loss."""
import json
from pathlib import Path

import torch

from .baseline import file_hash
from .context_decision_contract import ContextDecisionRequest, ApplicabilityQuestion
from .context_audio_collate import forward_context_audio_batch
from .stage1_layout_cache import split_text


def local_boundaries(labels, rules):
    """Index only ontology-approved boundaries. A mined competitor is not a rule."""
    by_label = {label: [] for label in labels}
    if len(by_label) != len(labels):
        raise ValueError('duplicate card label')
    for entry in rules:
        members, evidence = entry['labels'], entry['rule']
        if (len(set(members)) != len(members) or len(members) < 2
                or set(members) - by_label.keys() or not isinstance(evidence, str) or not evidence.strip()):
            raise ValueError('invalid local semantic boundary')
        for label in members:
            peers = tuple(m for m in members if m != label)
            by_label[label].append((peers, evidence))
    return by_label


def request(card, rules, cfg, *, boundaries=(), question=None):
    definition = card['definition']
    layout = cfg.get('boundary_template')
    if layout is not None:
        if layout['schema'] != 'jev-local-card-boundaries-v1':
            raise ValueError('unknown card boundary template')
        lines = [layout['membership'].format(definition=definition)]
        lines.extend(layout['contrast'].format(peers=', '.join(peers), rule=evidence)
                     for peers, evidence in boundaries)
        definition = '\n'.join(lines)
    elif boundaries:
        raise ValueError('structured boundaries require a declared card template')
    return ContextDecisionRequest('audio', (ApplicabilityQuestion(card['id'], definition,
                                  cfg['question'] if question is None else question),),
                                  (cfg['instruction'], *rules), version=cfg['version'])


def prepare(entry, output, policy, sample, cfg):
    from transformers import Qwen3ASRProcessor
    from .audio_policy import load_audio
    from .context_decision_contract import encode_context_request
    from .local_checkpoint import commit_json
    if file_hash(sample['path'])!=sample['sha256']:
        raise ValueError('single-card encoding witness changed')
    plan=json.loads((entry/'card-plan.json').read_bytes())
    bank=json.loads((entry/'sampled-bank.json').read_bytes())
    native=json.loads((entry/'native-cache.json').read_bytes())
    processor=Qwen3ASRProcessor.from_pretrained(str(policy/'processor'),local_files_only=True)
    audio=load_audio(sample['path'],None)
    enc={k:native['encoding'][k] for k in ('decision_token_id','audio_token_id','max_tokens','prompt_layout')}
    ids=[card['id'] for card in bank['cards']]
    boundaries = local_boundaries(ids, bank['semantic_rules'])
    overlay = cfg.get('train_derived')
    if overlay:
        from .train_derived_cards import project, replace_definition
        if 'boundary_template' in cfg:
            raise ValueError('declare a single source of semantic rules')
        definitions = project(overlay['bank'],overlay['criteria'],ids,ids)
        legacy = {card['id']:card for card in bank['cards']}
    catalog,indices,arms=[],{},{}
    for arm,p in plan['panels'].items():
        if arm=='native':continue
        if [q['id'] for q in p['questions']]!=ids:raise ValueError('changed loss candidate order')
        arms[arm]=[]
        for q in p['questions']:
            if overlay:
                q = replace_definition(legacy[q['id']],q,definitions[q['id']])
            key=q['id'],q['definition']
            if key not in indices:
                local = boundaries[q['id']]
                if overlay:
                    r = request(q, (), cfg)
                elif 'boundary_template' in cfg:
                    r = request(q, (), cfg, boundaries=local)
                else:
                    r = request(q, [evidence for _, evidence in local], cfg)
                batch,pos=encode_context_request(processor,r,audio,**enc)
                before,after,_=split_text(batch['input_ids'][0],enc['audio_token_id'])
                if pos.numel()!=1 or after.count(enc['decision_token_id'])!=1:
                    raise ValueError('exactly one marker after the audio required')
                indices[key]=len(catalog)
                catalog.append(dict(id=q['id'],prefix=before,suffix=after))
            arms[arm].append(indices[key])
    spec = dict(arms=arms, catalog=catalog, labels=ids, config=cfg, plan=file_hash(entry/'card-plan.json'))
    if 'boundary_template' in cfg:
        spec['boundary_peers'] = {key: sorted({peer for group, _ in entries for peer in group})
                                  for key, entries in boundaries.items()}
        spec['bank_sha256'] = file_hash(entry/'sampled-bank.json')
    commit_json(output, spec)
    return dict(classes=len(ids),unique_prompts=len(catalog),questions_per_sequence=1)


class IndependentForward:
    def __init__(self,spec,assignments):
        labels=spec['labels']
        self.arms=spec['arms'];self.assignments=assignments
        self.tokens=[(torch.tensor(c['prefix']),torch.tensor(c['suffix'])) for c in spec['catalog']]
        if not all([spec['catalog'][i]['id'] for i in arm]==labels for arm in self.arms.values()):
            raise ValueError('loss columns must follow the frozen label order')
        self.width=len(labels)

    def __call__(self,model,items,**kwargs):
        rows=[]
        for item in items:
            # The full cached view is an authenticated transport of acoustic features/length.
            # Its instruction tokens are never submitted to the model.
            uid,exposure=item['request_id'].rsplit('::epoch',1)
            epoch=int(exposure.split('-',1)[0])
            arm=self.assignments[uid][epoch]
            acoustic=item['inputs']
            tokens=acoustic['input_ids'][0]
            sound=tokens[tokens==kwargs['audio_token_id']]
            if not len(sound):raise ValueError('missing acoustic sequence')
            for idx in self.arms[arm]:
                prefix,suffix=self.tokens[idx]
                ids=torch.cat((prefix,sound,suffix))[None,:]
                positions=(ids[0]==kwargs['decision_token_id']).nonzero().T.contiguous()
                if positions.shape!=(1,1) or int(positions[0,0])<len(prefix)+len(sound):
                    raise ValueError('each model row needs one post-audio marker')
                inp=dict(input_ids=ids,attention_mask=torch.ones_like(ids),
                         input_features=acoustic['input_features'],input_features_mask=acoustic['input_features_mask'])
                rows.append(dict(request_id=item['request_id']+':card'+str(idx),policy_id=item['policy_id'],
                                 inputs=inp,positions=positions))
        scores=forward_context_audio_batch(model,rows,**kwargs)
        if scores.shape!=(len(rows),1):raise ValueError('one logit per independent sequence required')
        return scores.reshape(len(items),self.width)
