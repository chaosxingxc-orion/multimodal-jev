"""Class prototypes in the post-audio, pre-head marker space of matched pairs."""
from collections import defaultdict
import hashlib
import math

import numpy as np
import torch

from .slurp_training import content_hash
from .span_request_identity import tensor_identity

KIND = 'matched-marker-ema-v1'


def selected_pairs(population, labels, seed, fraction):
    by_class = defaultdict(list)
    for uid, row in population.items():
        by_class[row['intent']].append(uid)
    if set(by_class) != set(labels) or type(fraction) not in (int,float) or not 0 < fraction <= 1:
        raise ValueError('initialization needs positive pairs for every TRAIN class')
    def order(uid):
        return hashlib.sha256(f'{seed}:{uid}'.encode()).digest(), uid
    return [(i, uid) for i, label in enumerate(labels)
            for uid in sorted(by_class[label], key=order)[:math.ceil(fraction*len(by_class[label]))]]


class PairedClassEMA:
    def __init__(self, labels, config, width, binding):
        self.labels, self.config, self.binding = tuple(labels), config.copy(), binding.copy()
        self.label_index = {x:i for i,x in enumerate(labels)}
        if (len(self.label_index) != len(labels) or len(labels) < 2 or width < 2 or
                config['kind'] != KIND or not 0 <= config['decay'] < 1 or
                not 0 < config['uniform_mix'] <= 1 or not math.isfinite(config['temperature'])
                or config['temperature'] <= 0 or config['max_staleness_updates'] != 1):
            raise ValueError('invalid matched-marker EMA settings')
        self.values = torch.zeros((len(labels), width), dtype=torch.float32)
        self.counts = torch.zeros(len(labels), dtype=torch.long)
        self.seed_info = None
        self.updates = 0

    def initialize(self, sums, counts):
        if self.seed_info is not None or counts.shape != self.counts.shape or counts.dtype != torch.long or (counts <= 0).any():
            raise ValueError('incomplete or repeated base initialization')
        means = sums / counts[:, None]
        if means.shape != self.values.shape or not torch.isfinite(means).all() or (means.norm(dim=1) == 0).any():
            raise ValueError('invalid matched base vectors')
        self.values.copy_(means)
        self.seed_info = dict(binding=self.binding, counts=counts.tolist(), values_sha256=self.digest(self.values))

    @staticmethod
    def digest(tensor):
        return tensor_identity(tensor)['sha256']

    def update(self, sums, counts):
        if (self.seed_info is None or sums.shape != self.values.shape or counts.shape != self.counts.shape
                or counts.dtype != torch.long or (counts < 0).any() or not counts.any() or not torch.isfinite(sums).all()):
            raise ValueError('invalid online anchor statistics')
        mask = counts > 0
        self.values[mask] = torch.lerp(self.values[mask], sums[mask] / counts[mask,None], 1-self.config['decay'])
        self.counts += counts
        self.updates += 1

    def probabilities(self):
        v = self.values.numpy().astype(np.float64)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        if self.seed_info is None or not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError('uninitialized or degenerate class prototypes')
        v /= norms
        sim = np.einsum('ik,jk->ij',v,v)
        np.fill_diagonal(sim,-np.inf)
        w = np.exp((sim - sim.max(axis=1,keepdims=True)) / self.config['temperature'])
        mix = self.config['uniform_mix']
        q = (1-mix)*w/w.sum(axis=1,keepdims=True) + mix/(len(v)-1)
        np.fill_diagonal(q,0.)
        return q

    def distribution(self):
        return {a:{b:p for b,p in zip(self.labels,row) if a != b}
                for a,row in zip(self.labels,self.probabilities().tolist())}

    def receipt(self, config):
        if config != self.config:
            raise ValueError('sampler config changed')
        return dict(kind=KIND, labels=list(self.labels), updates=self.updates, config=config,
                    seed=self.seed_info, values_sha256=self.digest(self.values),
                    counts_sha256=self.digest(self.counts), anchor_counts=self.counts.tolist(),
                    distribution_sha256=self.digest(torch.from_numpy(self.probabilities())))

    def state_dict(self):
        return dict(receipt=self.receipt(self.config), values=self.values.clone(), counts=self.counts.clone())

    def load_state_dict(self, state):
        proof = state['receipt']
        seed, values, counts = proof['seed'], state['values'], state['counts']
        if (proof['kind'] != KIND or proof['config'] != self.config or proof['labels'] != list(self.labels)
                or seed['binding'] != self.binding or (self.seed_info is not None and seed != self.seed_info)
                or len(seed['counts']) != len(self.labels) or not all(type(n) is int and n>0 for n in seed['counts'])
                or len(seed['values_sha256']) != 64 or values.shape != self.values.shape or values.dtype != self.values.dtype
                or counts.shape != self.counts.shape or counts.dtype != self.counts.dtype or (counts < 0).any()
                or type(proof['updates']) is not int or proof['updates'] < 0
                or (proof['updates'] == 0 and (counts.any() or self.digest(values) != seed['values_sha256']))):
            raise ValueError('matched-marker checkpoint identity differs')
        self.seed_info = seed
        self.updates = proof['updates']
        self.values.copy_(values)
        self.counts.copy_(counts)
        if self.receipt(self.config) != proof:
            raise ValueError('matched-marker checkpoint contents differ')


def make_ema(labels, config, *, width=None, binding=None):
    if 'kind' not in config:
        from .class_logit_ema import ClassLogitEMA
        return ClassLogitEMA(labels, **config)
    return PairedClassEMA(labels, config, width, binding)


@torch.no_grad()
def bootstrap(model, stream, ema, pairs, device, policy):
    """All FSDP ranks make equal calls; exclude padding *before* accumulation."""
    import torch.distributed as dist
    from .context_audio_collate import collate_context_audio
    from .card_training_acoustics import collate_projected
    from .projected_audio_pack import ProjectedAudioPack
    opt = ema.config['initialization']
    batch, world = opt['per_rank_batch'], stream.world
    if not stream.packed or type(batch) is not int or batch <= 0:
        raise ValueError('matched base pairs need an admitted acoustic pack and positive batch')
    sums, counts = torch.zeros_like(ema.values), torch.zeros_like(ema.counts)
    # The loaded step-zero policy is in eval mode; autograd is disabled here only.
    modes = [(module,module.training) for module in model.modules()]
    model.eval()
    from .ordered_prefetch import OrderedPrefetch
    def prepare(start):
        block = pairs[start:start+batch*world]
        local = block[stream.rank::world]
        rows = []
        for cls, uid in local or [block[0]]:
            ix = stream.spec['arms'][opt['arm']][cls]
            rows.append(dict(stream.render(stream.packed.read(uid),ix,uid),policy_id=policy))
        collate = collate_projected if isinstance(stream.packed, ProjectedAudioPack) else collate_context_audio
        inputs,pos = collate(rows,policy_id=policy,**stream.collation)
        return start,local,inputs,pos
    try:
        with OrderedPrefetch(prepare, range(0,len(pairs),batch*world), **opt['prefetch']) as queue:
            for start,local,inputs,pos in queue:
                inputs = {k:v.to(device=device,dtype=torch.bfloat16 if v.is_floating_point() else v.dtype) for k,v in inputs.items()}
                _,markers = model(inputs,pos.to(device),return_logits=True,return_marker=True)
                vectors = markers.detach().float().cpu()[:,0,:]
                for (cls,_), vec in zip(local,vectors):
                    sums[cls] += vec
                    counts[cls] += 1
                stop = min(start+batch*world,len(pairs))
                if stream.rank == 0 and stop*10//len(pairs) != start*10//len(pairs):
                    print(f'Matched base pairs: {stop}/{len(pairs)} scheduled globally',flush=True)
    finally:
        for module,training in modes:
            module.training = training
    table = torch.cat((sums,counts[:,None].float()), dim=1)
    if dist.get_backend() != 'gloo':
        table = table.to(device)
    dist.all_reduce(table)
    table = table.cpu()
    expected = torch.bincount(torch.tensor([i for i,_ in pairs]), minlength=len(ema.labels))
    if not torch.equal(table[:,-1],expected):
        raise ValueError('base population count differs from the admitted roster')
    ema.initialize(table[:,:-1],expected)


def base_binding(c, stream):
    opt = c['class_logit_ema']['initialization']
    if opt['policy_id'] != c['source_policy_id'] or opt['arm'] != 'rules' or opt['representation'] != 'post_audio_marker_pre_head':
        raise ValueError('requires the configured untrained base and rules-only matched marker')
    pairs = selected_pairs(stream.population, stream.spec['labels'],opt['seed'],opt['train_fraction_per_class'])
    if opt['train_fraction_per_class'] == 1 and len(pairs) != len(stream.population):
        raise ValueError('full initialization requires every admitted TRAIN recording')
    return pairs, dict(selected=len(pairs), population=len(stream.population), policy=c['source_policy_id'],base=c['base_id'],release=c['release_sha256'],
                       labels=stream.spec['labels'],single=c['single_card']['sha256'],
                       acoustics=c['packed_acoustics']['sha256'], settings=opt,
                       roster=content_hash([(i,u,stream.population[u]['audio_sha256']) for i,u in pairs]))
