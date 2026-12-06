"""Paired TRAIN interventions for the joint recording scorer, including empty DP shards."""
import random

import numpy as np
import torch
from .template_reward import paired_terms

GROUP_STATS = ('conf_groups_protected', 'conf_group_hits', 'conf_groups_current_reachable',
               'conf_groups_initial_reachable', 'conf_group_hits_current_reachable',
               'conf_group_hits_initial_reachable')

def template_stat_names(cfg):
    fields = ('pairs','margin_hits','protected','joint_hits','current_reachable','initial_reachable')
    return ('conf_anchors','few_anchors',*(kind+'_'+f for kind in ('conf','few') for f in fields),
            'edited_rows','extra_base_rows','reference_rows',
            *(GROUP_STATS if cfg.get('confusion_mode') == 'joint_top_k' else ()))

def near(left, right):
    a,b = set(left.split()),set(right.split())
    return left == right or len(a & b) >= .8 * len(a | b)


class _SparseCall(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.actor = model

    def forward(self, scorer, requests, cap):
        return scorer.sparse(requests,row_cap=cap)


class TemplatePlan:
    def __init__(self, asset, labels, ids, gold, cfg):
        self.cfg, self.ids, self.gold = cfg, ids, gold
        self.labels, self.annotations = labels, asset['annotations']
        self.joint = cfg['paired_template'].get('confusion_mode') == 'joint_top_k'
        schema = 'jev-joint-exclusion-v1' if self.joint else 'jev-joint-template-v1'
        if (asset['schema'] != schema or set(asset['tiles']) != set(labels)
                or set(ids) != self.annotations.keys() or asset['top_k'] != cfg['top_k']
                or asset['few_shot_count'] != cfg['paired_template']['few_shot_count']):
            raise ValueError('template assets differ from TRAIN objective')
        self.tiles = {}
        self.max_tile = 0
        def insert(key,tile):
            self.tiles[key] = tuple(torch.tensor(t,dtype=torch.long) for t in tile)
            self.max_tile = max(self.max_tile,sum(map(len,tile)))
        lookup = {uid:i for i,uid in enumerate(ids)}
        self.pools, self.bundles = [], []
        for a,label in enumerate(labels):
            t = asset['tiles'][label]
            for kind in ('base','neutral_conf','neutral_few'):
                insert((a,kind),t[kind])
            pools = {}
            members = t['members'] if self.joint else list(t['edits'])
            if (len(set(members)) != len(members) or len(members)>cfg['top_k']
                    or set(members) != set(asset['pool'][label])):
                raise ValueError('inconsistent confusion members')
            if self.joint:
                if ('joint_conf' in t) != (len(members)==cfg['top_k']):
                    raise ValueError('joint edit requires a complete distinct nomination')
                if 'joint_conf' in t: insert((a,'joint_conf'),t['joint_conf'])
            for b in members:
                j = labels.index(b)
                pool = [lookup[u] for u in asset['pool'][label][b]]
                if a==j or not pool or any(gold[i]!=j for i in pool):
                    raise ValueError('invalid direction of confusion evidence')
                if not self.joint: insert((a,'conf',j),t['edits'][b])
                pools[j] = pool
            self.pools.append(pools)
            self.bundles.append([v['members'] for v in t['examples']])
            for i,v in enumerate(t['examples']):
                if len(v['members'])!=asset['few_shot_count']: raise ValueError('incomplete example bundle')
                insert((a,'few',i),v['tile'])
    def plan(self,i,epoch):
        a = int(self.gold[i])
        rng = random.Random((self.cfg['sampling_seed']+epoch)*len(self.ids)+i)
        draws = [(False,rng.choice(pool), (a,'joint_conf') if self.joint else (a,'conf',b))
                 for b,pool in self.pools[a].items()]
        records = list(draws) if not self.joint or len(draws)==self.cfg['top_k'] else []
        if self.bundles[a] and draws:
            b = rng.choice(draws)[1]
            avoid = [self.annotations[self.ids[j]] for j in (i,b)]
            order = list(range(len(self.bundles[a])))
            rng.shuffle(order)
            for j in order:
                if all(g!=h and not near(t,s) for g,t in self.bundles[a][j] for h,s in avoid):
                    records.append((True,b,(a,'few',j)))
                    break
        return records

    def bind(self,frames,epoch):
        self.plans = [self.plan(i,epoch) for i in range(len(self.ids))]
        return np.asarray([max((frames[b] for _,b,_ in rows),default=0) for rows in self.plans])

    def limits(self, frames, base_limits, epoch):
        partners = self.bind(frames,epoch)
        return np.maximum(base_limits,np.maximum(frames,partners)+self.max_tile)


class JointTemplates(TemplatePlan):
    def __init__(self, asset, labels, ids, gold, model, cfg):
        super().__init__(asset, labels, ids, gold, cfg)
        self.wrapper = _SparseCall(model)
        # Only trainable tensors need copies. The base and evaluation-mode buffers are immutable.
        self.initial = {k:v.detach().clone() for k,v in self.wrapper.named_parameters() if v.requires_grad}
        if not self.initial or model.training: raise ValueError('expected deterministic fresh actor')

    def loss(self,shard,z,rivals,plan,scorer,sum_tensor):
        """Type means are over globally valid anchors; numerator retains local gradient."""
        cfg = self.cfg['paired_template']
        cap = self.cfg['gradient_row_cap']
        m,k = self.cfg['anchor_only_recordings_per_label'],self.cfg['top_k']
        cached, keys, records = {},{},[]
        if shard:
            peers,_ = plan.matrix(shard,self.gold,rivals)
            for j,i in enumerate(shard):
                a = int(self.gold[i])
                for idx,row in enumerate(peers[j,:m]):
                    cached[row,(a,'base')] = z[j,idx].detach()
                for n,row in enumerate(peers[j,m:].reshape(k,m)[:,:m-1].flat):
                    cached[row,(a,'base')] = z[j,m+k+n].detach()
                for few,b,key in self.plans[i]:
                    neutral = (a,'neutral_few' if few else 'neutral_conf')
                    requests = [(r,t) for t in ((a,'base'),key,neutral) for r in (i,b)]
                    for req in requests: keys.setdefault(req,None)
                    records.append((few,j,requests))
        def rows(keys): return [(int(r),self.tiles[t]) for r,t in keys]
        base = [key for key in keys if key[1][1]=='base']
        missing = [key for key in base if key not in cached]
        with torch.no_grad():
            if missing: cached.update(zip(missing,scorer.sparse(rows(missing),row_cap=cap),strict=True))
            refs = dict(zip(base,torch.func.functional_call(self.wrapper,self.initial,
                (scorer,rows(base),cap)).float().sigmoid().unbind(),strict=True)) if base else {}
        edits = [key for key in keys if key[1][1]!='base']
        if edits: cached.update(zip(edits,scorer.sparse(rows(edits),row_cap=cap).unbind(),strict=True))
        sums,counts,metrics = [],[],[]
        groups = [0]*len(GROUP_STATS) if self.joint else []
        for kind in (False,True):
            selected = [(j,r) for f,j,r in records if f==kind]
            if not selected:
                sums.append(z.new_zeros(())); counts.append(0); metrics.extend([0]*6)
                continue
            tensors = [torch.stack([cached[r[h]] for _,r in selected]) for h in range(6)]
            frozen = [torch.stack([refs[r[h]] for _,r in selected]) for h in range(2)]
            terms,flags = paired_terms(*tensors,*frozen,few=kind,cfg=cfg)
            per_pair = sum(w*t for w,t in zip(cfg['weights'],terms,strict=True))
            owners = np.array([j for j,_ in selected])
            freq = np.bincount(owners)
            sums.append((per_pair/per_pair.new_tensor(freq[owners])).sum())
            counts.append(int((freq>0).sum()))
            metrics.extend([len(selected),*(v.detach().sum() for v in flags)])
            if self.joint and not kind:
                # plan emits exactly K consecutive members per complete anchor.
                # The identical positive-side loss in per_pair averages to one copy.
                protected, hit, reachable, initial = (flag.reshape(-1,k).all(dim=1)
                                                       for flag in flags[1:])
                groups = [v.sum() for v in (protected,hit,reachable,initial,hit & reachable,hit & initial)]
        local = torch.stack([torch.as_tensor(x,device=z.device,dtype=torch.float32) for x in
                             [*counts,*metrics,len(edits),len(missing),len(base),*groups]])
        stats = sum_tensor(local).to(z.device)
        den = stats[:2]
        value = (torch.stack(sums)/den.clamp_min(1)).sum()/(den>0).sum().clamp_min(1)
        return value, stats.tolist()
