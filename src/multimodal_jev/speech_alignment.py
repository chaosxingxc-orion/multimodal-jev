"""Card-independent supervised speech contrast on the existing source episode."""
import numpy as np
import torch
import torch.nn.functional as F


class SpeechPartners:
    def __init__(self, gold, classes, spec, seed, text_index=None):
        self.pools = [np.flatnonzero(gold == c) for c in range(classes)]
        self.gold, self.spec, self.seed = gold, spec, seed
        if min(map(len,self.pools)) < spec['negatives_per_class']:
            raise ValueError('insufficient distinct TRAIN recordings for speech alignment')

        self.text_index = text_index
        if spec.get('negative_source') == 'independent_audio_and_text':
            if text_index is None or text_index.shape != gold.shape:
                raise ValueError('independent negative sampling needs aligned TRAIN transcript IDs')
            texts = [np.unique(text_index[pool]) for pool in self.pools]
            keys, counts = np.unique(np.concatenate(texts), return_counts=True)
            # Only unambiguous different-class texts can supervise a negative.
            self.text_pools = [np.intersect1d(group, keys[counts == 1]) for group in texts]
            # Only the corresponding rival audio can exclude one of these unique texts.
            if min(map(len, self.text_pools)) < 2:
                raise ValueError('need two class-exclusive TRAIN transcripts per rival class')

    def candidate_ids(self, anchors, rivals, base_rows, epoch):
        audio = self.rows(anchors, rivals, base_rows, epoch)
        if self.spec.get('negative_source') != 'independent_audio_and_text':
            return audio, self.text_index[anchors]
        texts = np.empty_like(audio)
        texts[:, 0] = self.text_index[audio[:, 0]]
        for i, classes in enumerate(rivals):
            anchor = int(audio[i, 0])
            for j, c in enumerate(classes, 1):
                if self.text_index[audio[i, j]] == texts[i, 0]:
                    pool = self.pools[c]
                    eligible = pool[self.text_index[pool] != texts[i, 0]]
                    rng = np.random.default_rng([self.seed, epoch, anchor, int(c), 1])
                    audio[i, j] = rng.choice(eligible)
                pool = self.text_pools[c]
                # Class-exclusive pool: other rivals' recordings cannot carry these texts.
                excluded = self.text_index[audio[i, j]]
                k = np.searchsorted(pool, excluded)
                hit = k < len(pool) and pool[k] == excluded
                rng = np.random.default_rng([self.seed, epoch, anchor, int(c), 2])
                pick = rng.integers(len(pool) - int(hit))
                texts[i, j] = pool[pick + int(hit and pick >= k)]
        return audio, texts

    def rows(self, anchors, rivals, base_rows, epoch):
        n = self.spec['negatives_per_class']
        result = []
        for a, classes, base in zip(anchors,rivals,base_rows,strict=True):
            groups = base.reshape(1+len(classes),-1)
            own = groups[0,:1]
            if own[0]!=a or len(set(own))!=len(own) or np.any(self.gold[own]!=self.gold[a]):
                raise ValueError('invalid own-class partners')
            negatives=[]
            for c, existing in zip(classes,groups[1:],strict=True):
                used=existing[:n]
                if c==self.gold[a] or len(set(used))!=len(used) or np.any(self.gold[used]!=c):
                    raise ValueError('invalid nominated-class partners')
                if len(used) == n:
                    negatives.extend(used)
                    continue
                rng=np.random.default_rng([self.seed,epoch,int(a),int(c)])
                pool=self.pools[c]
                excluded=np.sort(np.searchsorted(pool,used))
                picks=rng.choice(len(pool)-len(used),n-len(used),replace=False)
                for idx in excluded:
                    picks += picks>=idx
                extra=pool[picks]
                negatives.extend([*used,*extra])
            result.append([*own,*negatives])
        return np.asarray(result,dtype=np.int64)


def speech_nce(audio, transcript, spec):
    # Audio[:,0] is the only query; the first candidate is its own transcript.
    if spec.get('score') in ('dot_logits', 'normalized_dot_logits'):
        if transcript.shape != audio.shape or audio.ndim != 3:
            raise ValueError('expected aligned panels [batch, 1 + rivals, hidden]')
        a, t = audio.float(), transcript.float()
        if spec['score'] == 'normalized_dot_logits':
            eps = spec.get('normalization_eps', 1e-6)
            a, t = F.normalize(a, dim=-1, eps=eps), F.normalize(t, dim=-1, eps=eps)
        candidates = torch.cat((t[:, :1], a[:, 1:], t[:, 1:]), dim=1)
        logits = (candidates * a[:, :1]).sum(-1) / spec['temperature']
        return -F.log_softmax(logits, dim=1)[:, 0]
    h=F.normalize(audio.float(),dim=-1)
    candidates=torch.cat((F.normalize(transcript.float(),dim=-1)[:,None],h[:,1:]),dim=1)
    logits=(candidates*h[:,:1]).sum(-1)/spec['temperature']
    return -F.log_softmax(logits,dim=1)[:,0]


def encode_readout(backbone, frames, cap, device, recompute, exact, *, text=False,
                   readout='last_valid_hidden'):
    """Read an audio or TRAIN text sequence, excluding padding before pooling."""
    from contextlib import nullcontext
    from .card_attention_groups import by_length
    from torch.utils.checkpoint import checkpoint
    mean = readout == ('mean_content_hidden' if text else 'mean_valid_frames')
    if readout != 'last_valid_hidden' and not mean:
        raise ValueError('invalid readout for alignment modality')
    if mean and any(len(f) == 0 for f in frames):
        raise ValueError("alignment sequence without valid positions")
    order=sorted(range(len(frames)),key=lambda i:len(frames[i]))
    def pooled(x,mask,positions):
        with by_length(contiguous=True) if exact else nullcontext():
            h=backbone(inputs_embeds=x,attention_mask=mask,position_ids=positions,
                       use_cache=False,return_dict=True).last_hidden_state
        if mean:
            valid = mask.bool()
            return h.masked_fill(~valid.unsqueeze(-1), 0).sum(1,dtype=torch.float32) / valid.sum(1,keepdim=True)
        return h[torch.arange(len(h),device=h.device),mask.sum(1)-1].float()
    out=[]
    for start in range(0,len(order),cap):
        subset=order[start:start+cap]
        group=[frames[i].detach().to(device) for i in subset]
        x=torch.nn.utils.rnn.pad_sequence(group,batch_first=True)
        if text:
            x=backbone.get_input_embeddings()(x)
        idx=torch.arange(x.size(1),device=device)[None,:]
        mask=(idx<torch.tensor([len(f) for f in group],device=device)[:,None]).long()
        args=(x,mask,idx*mask)
        out.append(checkpoint(pooled,*args,use_reentrant=False,preserve_rng_state=False)
                   if recompute and torch.is_grad_enabled() else pooled(*args))
    return torch.cat(out).index_select(0,torch.as_tensor(np.argsort(order),device=device))


encode_last = encode_readout  # Historical audio and transcript callers use the default.
