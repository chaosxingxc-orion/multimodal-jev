"""Full-card text supervision and text-nominated four-cell speech interventions."""
from bisect import bisect_left
import numpy as np
import torch
import torch.distributed as dist

from multimodal_jev.bucket_menu_training import RecordingScorer
from multimodal_jev.contract_margin import Sampler, main_pairs
from multimodal_jev.paired_contract_credit import TERMS, anchor_terms, effective_weights, paired_objective
from multimodal_jev.stage2_text_aux import encode_text_views
from multimodal_jev.model_provider import resolve_provider
from tools.reports.build_stage2_contract_select import load
from tools.reports.card_scoring_benchmark import render
from tools.reports.contract_margin_worker import edit_tiles
from tools.reports.sample_full_menu_shots import draw


class PairedRun:
    def __init__(self, inputs, design, pairs, support, pack, model, tiles, opt, parent, device):
        self.cfg = design['paired_contract']
        self.credit = self.cfg['credit']
        self.weights = effective_weights(self.credit)
        self.pool = load(inputs/'paired-pool.json')
        self.rows = {k:v['examples'] for k,v in self.pool.items()}
        rules = load(inputs/'rules.json')
        with np.load(inputs/'prior.npz',allow_pickle=False) as f:
            self.ids, self.labels = f['ids'].tolist(), f['labels'].tolist()
            self.gold = gold = np.array([self.labels.index(support[k]['positive']) for k in self.ids])
            self.sampler = Sampler(f['probs'], gold, np.unique(f['groups'],return_inverse=True)[1],
                                   np.unique([support[k]['audio_sha256'] for k in self.ids],return_inverse=True)[1],
                                   design['margin_training'])
        self.anchors = [i for i,k in enumerate(self.ids) if k in pairs]
        self.tokenizer = resolve_provider(parent).processor(parent['snapshot']+'/processor').tokenizer
        self.tiles = edit_tiles(self.tokenizer,tiles,rules,self.labels,{k:v['peers'] for k,v in self.pool.items()})
        self.sizes = {k:sum(map(len,t)) for k,t in self.tiles.items()}
        self.frames = [pack.entries[k][4] for k in self.ids]
        self.pack,self.model,self.opt,self.device,self.pid = pack,model,opt,device,parent['policy_id']
        self.listed = {(a,self.labels.index(b)) for a,k in enumerate(self.labels) for b in rules[k]['excludes']}
        self.mask = torch.ones((len(self.labels),len(self.labels)),dtype=torch.bool,device=device)
        for a,b in self.cfg['text']['ambiguous_pairs']:
            i,j = self.labels.index(a),self.labels.index(b)
            if i == j: raise ValueError('positive card masked')
            self.mask[i,j] = self.mask[j,i] = False
        self.witness = {}
        for key in self.tiles:
            if isinstance(key,tuple):
                a,b = key
                if not self.mask[b,a].item(): continue
                members = self.sampler.members[b]
                if len(members):
                    self.witness[key] = int(members[self.sampler.scores[members,a].argmax()])
        self.q = {}
        self.conf = None
        self.window = []
        self.window_keys = []

    def scorer(self, keys):
        audio = list(dict.fromkeys(i for i,_ in keys))
        lookup = {i:j for j,i in enumerate(audio)}
        scorer = RecordingScorer(self.model,self.pack,[self.ids[i] for i in audio],[],None,self.opt,
                self.pid,self.device,self.sampler.cfg['forward_row_cap'],render,recompute=True,
                compact_inputs=True,exact_length_attention=True)
        return scorer,[(lookup[u],self.tiles[k]) for u,k in keys]

    def text(self, seed, epoch, step):
        cfg = self.cfg['text']
        panel = draw(self.pool,self.rows,cfg,seed,epoch,step,0)
        texts = [panel[k][side]['card'] for side in ('anchor','positive') for k in self.labels]
        identity = [tuple(sorted((tuple(sorted(e['id'] for e in v['shots'])),tuple(sorted(v['hints'])))
                                 for v in (panel[k]['anchor'],panel[k]['positive']))) for k in self.labels]
        z = encode_text_views(self.model,self.tokenizer,texts,cfg,self.device)
        loss, conf = paired_objective(z,cfg['temperature'],self.mask)
        return loss,conf.cpu().numpy(),identity

    def observe(self, conf, identity):
        self.window.append(conf)
        self.window_keys.append(identity)
        if len(self.window) == self.cfg['confusion']['window_microbatches']:
            keys = [tuple(p) for p in self.window_keys]
            unique = list(dict((k,i) for i,k in enumerate(keys)).values())
            values = np.stack([self.window[i] for i in unique]).mean(0)
            enough = [len({p[j] for p in keys}) >= self.cfg['confusion']['minimum_distinct_view_pairs_per_row']
                      for j in range(len(values))]
            if self.conf is None: self.conf = np.full_like(values,np.nan)
            self.conf[enough] = values[enough]
            # Identical panel on every replica; publish one version to all schedulers.
            # Even a near-tie must never make ranks create different length buckets.
            if dist.is_initialized() and dist.get_world_size()>1:
                tensor = torch.as_tensor(self.conf,device=self.device if dist.get_backend()=='hccl' else 'cpu')
                dist.broadcast(tensor,src=0)
                self.conf = tensor.cpu().numpy()
            self.window.clear()
            self.window_keys.clear()

    @torch.no_grad()
    def prepare(self,seed, *, rank=0,world=1):
        # Frozen endpoint only, before any optimizer step. Share the cold panels and references across DP.
        width = self.cfg['confusion']['window_microbatches']
        panels = [(i,*self.text(seed,-1,i)[1:]) for i in range(rank,width,world)]
        def gather(rows):
            if world == 1: return rows
            gathered = [None]*world
            dist.all_gather_object(gathered,rows)
            return [v for part in gathered for v in part]
        for _,conf,identity in sorted(gather(panels),key=lambda x:x[0]):
            self.observe(conf,identity)
        edges = list(self.witness)[rank::world]
        chunk = self.sampler.cfg['forward_row_cap']
        scored = []
        for begin in range(0,len(edges),chunk):
            keys = edges[begin:begin+chunk]
            query = [(self.witness[a,b],(a,b) if (a,b) in self.listed else a) for a,b in keys]
            scorer, requests = self.scorer(query)
            probs = scorer.sparse(requests).float().sigmoid().tolist()
            scored.extend(zip(keys,probs,strict=True))
            scorer.clear()
        self.q = dict(gather(scored))
        if self.q.keys()!=self.witness.keys() or not all(np.isfinite(v) and 0<=v<=1 for v in self.q.values()):
            raise ValueError('invalid frozen A0 cache')

    def edges(self,e):
        a = e.gold
        eligible = [(a,b) for b in range(len(self.labels)) if (a,b) in self.witness and np.isfinite(self.conf[b,a])]
        nominated = sorted(eligible,key=lambda edge:(-self.conf[edge[1],a],edge[1]))[:self.cfg['confusion']['top_k']]
        edits = []
        for edge in nominated:
            q = self.q[edge]
            if edge not in self.listed and q<=self.cfg['confusion']['reference_audio_trigger']: continue
            u = self.witness[edge]
            if self.sampler.hashes[u] == self.sampler.hashes[e.anchor]: continue
            off,on = (edge,a) if edge in self.listed else (a,edge)
            edits.append(((e.anchor,off),(e.anchor,on),(u,off),(u,on),q))
        return edits

    def plan(self,e):
        edits = self.edges(e)
        keys = list(dict.fromkeys([*main_pairs(e),*(k for row in edits for k in row[:4])]))
        return edits,keys,max(self.frames[u]+self.sizes[k] for u,k in keys)

    def batch(self, batch, macro_count, seed, epoch, step, active_ranks=1):
        keys = list(dict.fromkeys(k for _,(_,ks,_) in batch for k in ks))
        scorer,req = self.scorer(keys)
        scores = dict(zip(keys,scorer.sparse(req).unbind(),strict=True)) if keys else {}
        parts = torch.zeros(len(TERMS),device=self.device)
        active = 0
        for e,(edits,_,_) in batch:
            probs = torch.stack([scores[e.anchor,b] for b in e.candidates]).detach().float().cpu().tolist()
            hard = sorted(zip(e.candidates,probs),key=lambda t:(-t[1],t[0]))[:self.sampler.cfg['hard_cards']]
            parts += anchor_terms(e,scores,[b for b,_ in hard],edits,self.credit)
            active += len(edits)
        parts = parts / macro_count
        aux,conf,identity = self.text(seed,epoch,step)
        self.observe(conf,identity)
        parts = parts + torch.stack([aux/active_ranks if k=='text' and batch else aux.new_zeros(()) for k in TERMS])
        loss = parts @ parts.new_tensor([self.weights[k] for k in TERMS])
        return parts,loss,active,scorer

    def epoch(self, *,seed,epoch,bounds,micros,world,rank,limit,finite,params,master,optimizer,clip,
              reduce_grads,sum_tensor,trace,seen):
        from multimodal_jev.contract_select_training import optimizer_step
        if self.conf is None:
            self.prepare(seed,rank=rank,world=world)
        order = np.random.default_rng([seed,epoch]).permutation(self.anchors)
        pools = [[] for _ in micros]
        def batches():
            for uid in order:
                e = self.sampler.draw(int(uid),seed,epoch)
                plan = self.plan(e)
                if plan[2]>limit: raise ValueError('overlength paired episode')
                b = bisect_left(bounds,plan[2])
                pools[b].append((e,plan))
                if len(pools[b])==world*micros[b]:
                    full,pools[b]=pools[b],[]
                    yield b,full
            yield from ((b,p) for b,p in enumerate(pools) if p)
        for b,macro in batches():
            if finite and ((not trace and len(macro)!=world*micros[b]) or
                           (trace and len(macro)%world==0 and world>1)): continue
            picked = macro[rank::world]
            parts,loss,active,scorer = self.batch(picked,len(macro),seed,epoch,len(trace)+1,min(world,len(macro)))
            _,norm = optimizer_step(None,picked,params,master,optimizer,clip,macro_count=len(macro),
                                    reduce_sum=reduce_grads,objective=loss)
            stats = sum_tensor(torch.cat([loss.detach().reshape(1),parts.detach(),parts.new_tensor([active])])).tolist()
            row = dict(step=len(trace)+1,epoch=epoch,bucket=b,anchors=len(macro),loss=stats[0],norm=float(norm),
                       **dict(zip(TERMS,stats[1:-1],strict=True)),active_edges=int(stats[-1]),text_classes=len(self.labels))
            trace.append(row)
            seen.extend(self.ids[e.anchor] for e,_ in macro)
            scorer.clear()
            if rank==0: print('stage2-paired-contract',row,flush=True)
            if finite and len(trace)==2: break
