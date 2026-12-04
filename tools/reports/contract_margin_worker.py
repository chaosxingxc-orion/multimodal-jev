"""Compose the current actor, sparse pair scores, online sampler and globally reduced loss."""
from hashlib import sha256

import numpy as np
import torch
import torch.distributed as dist

from multimodal_jev.bucket_menu_training import RecordingScorer
from multimodal_jev.contract_margin import Sampler, TERMS, bucket_stream, cf_pairs, choose, losses, main_pairs
from multimodal_jev.model_provider import resolve_provider
from tools.reports.build_stage2_contract_select import load
from tools.reports.card_scoring_benchmark import render


def control_text(rule, label):
    clause = ' Exclude requests whose actual intent is '
    prefix,sep,suffix = rule['text'].rpartition(clause)
    exclusions = rule['excludes']
    if not sep or suffix != ', '.join(s.replace('_',' ') for s in exclusions)+'.' or label not in exclusions:
        raise ValueError('cannot isolate declared exclusion')
    rest = [s.replace('_',' ') for s in exclusions if s != label]
    return prefix+(sep+', '.join(rest)+'.' if rest else '')


def edit_tiles(tokenizer, base, rules, labels, approved=None):
    """Keep the original prompt byte-for-byte except for one named exclusion."""
    tiles = dict(enumerate(base[k] for k in labels))
    index = {k:i for i,k in enumerate(labels)}
    for b,k in enumerate(labels):
        rule = rules[k]
        parts = [tokenizer.decode(t.tolist(),skip_special_tokens=False,
                                  clean_up_tokenization_spaces=False) for t in tiles[b]]
        # The independent decision prompt may serialize the definition as JSON.
        import json
        def quoted(v):
            return json.dumps(v,ensure_ascii=False)[1:-1]
        old = quoted(rule['text'])
        if sum(t.count(old) for t in parts) != 1:
            raise ValueError('bound full card missing or ambiguous in compiled tile: '+k)
        side = next(i for i,t in enumerate(parts) if old in t)
        encode = lambda s: torch.tensor(tokenizer.encode(s,add_special_tokens=False),dtype=torch.long)
        if not torch.equal(encode(parts[side]),tiles[b][side]):
            raise ValueError('edited tile would change tokenization of the original prompt')
        for label in rule['excludes']:
            pair = list(tiles[b])
            pair[side] = encode(parts[side].replace(old,quoted(control_text(rule,label))))
            tiles[b,index[label]] = tuple(pair)
        if approved is not None:
            from multimodal_jev.card_label_overlay import label_suffix
            for label in set(approved[k]) - set(rule['excludes']):
                suffix = label_suffix(rule['confusable_labels'], rule['excludes'])
                body = rule['text'].removesuffix(suffix) if suffix else rule['text']
                changed = body + label_suffix(rule['confusable_labels'], [*rule['excludes'],label])
                pair = list(tiles[b])
                pair[side] = encode(parts[side].replace(old,quoted(changed)))
                tiles[b,index[label]] = tuple(pair)
    return tiles


class MarginRun:
    def __init__(self,inputs,design,pairs,support,pack,model,tiles,opt,parent,device):
        self.cfg = design['margin_training']
        proto_cfg = self.cfg.get('matched_retrieval')
        self.prototype = None
        with np.load(inputs/'prior.npz',allow_pickle=False) as data:
            self.ids = data['ids'].tolist()
            labels = data['labels'].tolist()
            gold = np.array([labels.index(support[k]['positive']) for k in self.ids])
            if proto_cfg is not None:
                from multimodal_jev.baseline import file_hash
                from multimodal_jev.matched_retrieval import MatchedRetrieval
                path = inputs/'matched-seed.npz'
                if file_hash(path) != proto_cfg['seed_sha256']:
                    raise ValueError('matched seed content changed')
                with np.load(path,allow_pickle=False) as seed:
                    if (seed['labels'].tolist() != labels or str(seed['policy']) != parent['policy_id']
                            or str(seed['layout']) != design['bucket_training']['layout_sha256']
                            or str(seed['prior']) != file_hash(inputs/'prior.npz')):
                        raise ValueError('unrelated matched seed')
                    self.prototype = MatchedRetrieval(seed['sums'],seed['counts'],decay=proto_cfg['decay'],
                        centered=proto_cfg['centered'],reference_counts=seed['counts'] if proto_cfg['mass_decay'] else None)
            self.sampler = Sampler(data['probs'],gold,np.unique(data['groups'],return_inverse=True)[1],
                                   np.unique([support[k]['audio_sha256'] for k in self.ids],return_inverse=True)[1],self.cfg,prototype=self.prototype)
        rules = load(inputs/'rules.json')
        tokenizer = resolve_provider(parent).processor(parent['snapshot']+'/processor').tokenizer
        self.text_cfg = self.cfg.get('text_aux')
        if self.text_cfg:
            self.text_pool = load(inputs/'text-pool.json')
            self.text_labels = labels
            self.tokenizer = tokenizer
            if set(labels) != set(self.text_pool):
                raise ValueError('text pool and source menu differ')
        self.tiles = edit_tiles(tokenizer,tiles,rules,labels)
        self.sizes = {k:sum(map(len,t)) for k,t in self.tiles.items()}
        self.frames = [pack.entries[k][4] for k in self.ids]
        self.anchors = [i for i,k in enumerate(self.ids) if k in pairs]
        self.pack,self.model,self.opt,self.device,self.pid = pack,model,opt,device,parent['policy_id']
        self.audit = {i for i in self.anchors if int(sha256(self.ids[i].encode()).hexdigest(),16)
                      % self.cfg['audit_one_in'] == 0}
        self.labels = range(len(labels))

    def length(self,e):
        keys = main_pairs(e)
        for b in e.candidates:
            if (b,e.gold) in self.tiles and b in e.witnesses:
                keys.extend(cf_pairs(e,b))
        return max(self.frames[u]+self.sizes[k] for u,k in keys)

    def schedule(self,seed,epoch,bounds,micros,world,limit):
        order = np.random.default_rng([seed,epoch]).permutation(self.anchors)
        return bucket_stream(order,lambda i:self.sampler.draw(i,seed,epoch),self.length,
                             bounds,micros,world,limit)

    def batch(self,episodes,macro_count,step):
        keys = list(dict.fromkeys(k for e in episodes for k in main_pairs(e)))
        # Include potential witnesses in the audio index, loading features only on demand.
        audio = list(dict.fromkeys([u for u,_ in keys]+[u for e in episodes for u in e.witnesses.values()]))
        ai = {u:i for i,u in enumerate(audio)}
        scorer = RecordingScorer(self.model,self.pack,[self.ids[u] for u in audio],[],None,self.opt,
                    self.pid,self.device,self.cfg['forward_row_cap'],render,recompute=True,
                    compact_inputs=True,exact_length_attention=True)
        def forward(ks):
            z = scorer.sparse([(ai[u],self.tiles[k]) for u,k in ks])
            return dict(zip(ks,z.unbind(),strict=True))
        if self.prototype is not None:
            matched = [(e.anchor,e.gold) for e in episodes]
            matched_set = set(matched)
            if len(matched_set) != len(matched):
                raise ValueError('duplicate training anchor in macro shard')
            logits = {}
            # Reuse anchor logits for loss. Only detached true-card markers enter class sums.
            table = np.zeros((len(self.labels),self.prototype.values.shape[1]+1),dtype=np.float32)
            if matched:
                z,h = scorer.sparse_with_markers([(ai[u],self.tiles[k]) for u,k in matched])
                logits.update(zip(matched,z.unbind(),strict=True))
                y = [k for _,k in matched]
                np.add.at(table[:,:-1],y,h.detach().float().cpu().numpy())
                np.add.at(table[:,-1],y,1)
            rest = [k for k in keys if k not in matched_set]
            if rest:
                logits.update(forward(rest))
        else:
            logits = forward(keys) if keys else {}
        obs, chosen, extra = [],[],[]
        audit = [0,0,0,0,0,0]  # audited, hits among top3, real violations, found, active edits
        for e in episodes:
            vals = torch.stack([logits[e.anchor,b] for b in e.candidates])
            hard,cf,probs = choose(e,vals,self.cfg['hard_cards'],self.tiles)
            obs.append((e.anchor,e.candidates,probs,step))
            chosen.append((hard,cf))
            extra.extend(cf_pairs(e,cf))
            audit[4] += int(cf is not None)
            if e.anchor in self.audit:
                with torch.no_grad():
                    missing = [(e.anchor,b) for b in self.labels if (e.anchor,b) not in logits]
                    menu = {**logits,**forward(missing)} if missing else logits
                    p = torch.stack([menu[e.anchor,b] for b in self.labels]).detach().sigmoid().cpu().tolist()
                    full = sorted((b for b in self.labels if b!=e.gold),key=lambda b:(-p[b],b))[:len(hard)]
                    margin = self.cfg['probability_margin']
                    audit[0] += 1
                    audit[5] += int(set(full) == set(hard))
                    audit[1] += len(set(full)&set(hard))
                    audit[2] += int(p[e.gold]-p[full[0]]<margin)
                    audit[3] += int(p[e.gold]-p[hard[0]]<margin)
        extra = [k for k in dict.fromkeys(extra) if k not in logits]
        if extra:
            logits.update(forward(extra))
        parts = torch.zeros(len(TERMS),device=self.device)
        for e,(hard,cf) in zip(episodes,chosen,strict=True):
            parts = parts + losses(e,logits,hard,cf,self.cfg)
        parts = parts / macro_count
        if self.prototype is None:
            peers = [None]*dist.get_world_size()
            dist.all_gather_object(peers,obs)
            self.sampler.update(row for partition in peers for row in partition)
        else:
            merged = torch.from_numpy(table)
            if dist.get_backend() == 'hccl':
                merged = merged.to(self.device)
            dist.all_reduce(merged)
            stats = merged.cpu().numpy()
            if stats[:,-1].sum() != macro_count:
                raise ValueError('incomplete global anchor statistics')
            self.prototype.update(stats[:,:-1],stats[:,-1].astype(np.int64))
        return parts,(parts*parts.new_tensor([self.cfg['weights'][k] for k in TERMS])).sum(),audit,scorer

    def epoch(self, *, seed, epoch, bounds, micros, world, rank, limit, finite, params, master,
              optimizer, clip, reduce_grads, sum_tensor, trace, seen):
        from multimodal_jev.contract_select_training import optimizer_step
        stream = self.schedule(seed,epoch,bounds,micros,world,limit)
        for bucket, macro in stream:
            # Full and uneven batches exercise both capacity and empty ranks.
            if finite and ((not trace and len(macro)!=world*micros[bucket]) or
                           (trace and len(macro)%world==0 and world>1)):
                continue
            picked = macro[rank::world]
            parts,loss,audit,scorer = self.batch(picked,len(macro),len(trace)+1)
            terms = TERMS
            text_count = {}
            if self.text_cfg:
                from multimodal_jev.stage2_text_aux import partition_classes, plan_views, text_loss
                owned,count = partition_classes([self.text_labels[e.gold] for e in macro],world,rank,self.text_pool)
                texts,comparisons = plan_views(owned,self.text_pool,self.text_cfg,seed,epoch,len(trace)+1)
                aux = text_loss(self.model,self.tokenizer,texts,comparisons,self.text_cfg,count,self.device)
                parts = torch.cat((parts,aux.reshape(1)))
                loss = loss + self.text_cfg['weight']*aux
                terms = (*TERMS,'text_aux')
                text_count = dict(text_classes=count)
            _,norm = optimizer_step(None,picked,params,master,optimizer,clip,macro_count=len(macro),
                                    reduce_sum=reduce_grads,objective=loss)
            stats = sum_tensor(torch.cat((loss.detach().reshape(1),parts.detach(),
                                          parts.new_tensor(audit)))).tolist()
            names = ('audited','top_hits','full_violations','detected_violations','edited','all_top_hits')
            row = dict(step=len(trace)+1,epoch=epoch,bucket=bucket,anchors=len(macro),loss=stats[0],
                       norm=float(norm),**dict(zip(terms,stats[1:1+len(terms)],strict=True)),
                       **dict(zip(names,map(int,stats[1+len(terms):]),strict=True)),**text_count)
            trace.append(row)
            seen.extend(self.ids[e.anchor] for e in macro)
            scorer.clear()
            if rank==0:
                print('stage2-contract-select',row,flush=True)
            if finite and len(trace)==2:
                break
