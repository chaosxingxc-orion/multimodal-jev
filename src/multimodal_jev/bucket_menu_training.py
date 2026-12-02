"""Complete-menu actor training with bounded graphs and sparse rule edits."""
from functools import lru_cache

import numpy as np
import torch

from .boundary_interventions import sampled_rivals
from .business_credit import CREDIT_TERMS, consistency_deficit, edited_deficit, row_deficits, validate
from .card_token_buckets import BucketCursor
from .card_tpo_schedule import geometry
from .dynamic_menu_reward import menu_row_terms, true_select_shortfall
from .named_boundary import suppression_cost


def episode_batches(sampler, population, lengths, design, world, seed):
    """Choose all four recordings from the current EMA before measuring the longest row."""
    spec, micros = geometry(design)
    if any(m != 1 for m in micros):
        raise ValueError('streaming actor expects one episode per graph')
    order = np.random.default_rng(seed).permutation(population).tolist()
    cursor = BucketCursor([order], spec, world)
    step = 0
    while not cursor.epoch:
        # Use the same bounded lookahead as BucketCursor. Draw partners once per
        # candidate; the selected anchor keeps precisely the partners we measured.
        stop = min(population, cursor.offset + cursor.limit - len(cursor.pending))
        candidates = cursor.pending + order[cursor.offset:stop]
        draws = sampler.draw(seed, step, len(candidates), candidates).reshape(-1, 4)
        by_id = dict(zip(candidates, draws, strict=True))
        selected, _, bucket, _, maximum = cursor.take(lambda i: int(lengths[by_id[i]].max()))
        yield np.stack([by_id[i] for i in selected]), bucket, maximum
        step += 1


def episode_backward(rows, gold, columns, score, edited_score, effects, pool, rng,
                     cfg, arm, edge, suppression, scale, credit_trace=None):
    """Share gold logits between all terms, free each full row's graph after its backward."""
    labels = [int(gold[r]) for r in rows]
    if labels[0] != labels[1] or labels[2] != labels[3] or labels[0] == labels[2]:
        raise ValueError('invalid episode')
    gold_graph = torch.stack([score(r, [y])[0] for r, y in zip(rows, labels, strict=True)])
    leaf = gold_graph.detach().requires_grad_()
    truth = leaf.sigmoid()
    credit = cfg.get('business_credit')
    weights = credit['weights'] if credit else None
    consistency = (weights['consistency'] * consistency_deficit(truth) if credit else
                   cfg['consistency_weight'] * (truth[::2] - truth[1::2]).square().mean())
    loss = leaf.new_zeros(())
    contributions = leaf.new_zeros(len(CREDIT_TERMS)) if credit_trace is not None else None
    denominator = 1.
    old = []
    picked = []
    for j, (r, y) in enumerate(zip(rows, labels, strict=True)):
        others = [col for col in range(columns) if col != y]
        wrong = score(r, others)
        row = torch.cat((wrong[:y], leaf[j:j+1], wrong[y:]))
        old.append(row.detach())
        target = torch.tensor([y], device=row.device)
        if credit:
            deficits = row_deficits(row, y, cfg, edge, credit['choice_power'])
            parts = torch.stack([weights[k] * d for k, d in zip(CREDIT_TERMS[:3], deficits, strict=True)]) / len(rows)
            total = parts.sum()
            if contributions is not None:
                contributions[:3] += parts.detach()
        else:
            total = sum(menu_row_terms(row[None], target, cfg, arm, edge).values()).sum() / len(rows)
        if j == 0:  # Only the registered anchor chooses counterfactual cards.
            picked = sampled_rivals(effects, r, gold, row.detach().sigmoid().cpu().numpy(), pool, rng)
            for owner, peer, kind, true_row in picked:
                with_clause = kind == 'listed'
                # Removing the clause gives a detached negative control. Adding it
                # gets credit. The true-member recording always optimizes the edited card.
                with torch.set_grad_enabled(not with_clause):
                    edit = edited_score(r, owner, peer, kind)
                base = row[owner].sigmoid()
                on, off = (base, edit.sigmoid()) if with_clause else (edit.sigmoid(), base)
                true = edited_score(true_row, owner, peer, kind).sigmoid()
                if credit:
                    cost = weights['counterfactual'] * edited_deficit(
                        on, off, true, cfg, credit['edit_margin']) / len(picked)
                    total = total + cost
                    if contributions is not None:
                        contributions[4] += cost.detach()
                else:
                    neg = suppression_cost(on, off, torch.zeros_like(on, dtype=torch.bool), suppression)
                    pos = cfg['margin_weight'] * true_select_shortfall(true, cfg)
                    total = total + suppression['weight'] * (neg + pos) / (2 * len(picked))
            if credit and not picked:
                denominator = sum(w for k, w in weights.items() if k != 'counterfactual')
            total = total + consistency
        total = total / denominator
        (total * scale).backward()
        loss = loss + total.detach()
    if contributions is not None:
        contributions[3] = consistency.detach()
        credit_trace[:len(CREDIT_TERMS)] += contributions / denominator
        credit_trace[-1] += bool(picked)
    gold_graph.backward(leaf.grad)
    return torch.stack(old), loss, len(picked)


class RecordingScorer:
    """Reuse frozen acoustic output for all original and edited rules in one macro batch."""
    def __init__(self, model, pack, ids, tiles, effects, opt, pid, device, width, render):
        from .card_training_acoustics import frozen_frames
        from .context_audio_collate import collate_card_text

        @lru_cache(maxsize=None)
        def recording(r):
            inputs = pack.read(ids[r])
            frames = frozen_frames(model.backbone, inputs['input_features'].to(device),
                                   inputs['input_features_mask'].to(device))
            if frames.shape[0] != inputs['input_ids'].numel():
                raise ValueError('frozen acoustic length differs')
            return inputs, frames

        def logits(r, cards):
            inputs, frames = recording(r)
            values = []
            for i in range(0, len(cards), width):
                group = list(render(inputs, cards[i:i+width], opt, ids[r], pid))
                packed, marker = collate_card_text(group, policy_id=pid, **opt)
                tokens, mask, pos = (packed[k].to(device) for k in ('input_ids','attention_mask','position_ids'))
                embed = model.backbone.get_input_embeddings()(tokens)
                audio = frames.repeat(len(group), 1)
                slots = model.backbone.get_placeholder_mask(tokens, embed, audio)
                hidden = model.backbone(inputs_embeds=embed.masked_scatter(slots, audio), attention_mask=mask,
                                        position_ids=pos, use_cache=False, return_dict=True).last_hidden_state
                values.append(model.decision_head(hidden, marker.to(device), mask.bool(), return_logits=True).flatten().float())
            return torch.cat(values)

        self.score = lambda r, cols: logits(r, [tiles[o] for o in cols])
        self.edited = lambda r, o, b, kind: logits(r, [effects.edited(o, b, kind)])[0]
        self.clear = recording.cache_clear


def fit_epoch(c, arm_name, rows, ids, y, ref, n, sampler, replay, model, pack, tiles,
              effects, pool, edge, opt, pid, device, params, master, optimizer,
              rank, world, average, gather, dest, config_sha, render, finite=False):
    import time
    from .local_checkpoint import commit_file
    arm = c['arms'][arm_name]
    policy = c['boundary_policy']
    if (not all(arm.get(key) for key in ('margin','consistency','temporary','counterfactual','named_boundary','boundary_sampling'))
            or policy['interventions'] != 'edited-positive-select-v2'
            or c['bucket_training']['interventions'] != 'one-listed-one-outside-anchor-v1'):
        raise ValueError('incompatible bucketed reward contract')
    if 'business_credit' in c['reward']:
        validate(c['reward']['business_credit'], c['reward'])
    width = c['forward_cards']
    max_prompt = max(len(pre) + len(post) for pre, post in tiles)
    lengths = np.array([max_prompt + pack.entries[r['id']][4] for r in rows[:n]])
    columns = list(range(len(tiles)))
    trace = []
    seen = set()
    batches = episode_batches(sampler, n, lengths, c['bucket_training']['design'], world, c['seed'])
    for step, (episodes, bucket, maximum) in enumerate(batches):
        start = time.monotonic()
        count = len(episodes)
        if seen.intersection(episodes[:,0]): raise ValueError('repeated TRAIN anchor')
        seen.update(episodes[:,0])
        local = episodes[rank::world]
        scorer = RecordingScorer(model, pack, ids, tiles, effects, opt, pid, device, width, render)
        optimizer.zero_grad(set_to_none=True)
        for v in master:
            v.grad = torch.zeros_like(v)
        old = []
        loss = torch.zeros((), device=device)
        pairs = 0
        credit_trace = (loss.new_zeros(len(CREDIT_TERMS) + 1)
                        if 'business_credit' in c['reward'] else None)
        for episode in local:
            rng = np.random.default_rng([c['seed'], step, int(episode[0])])
            for p in params.values():
                p.grad = None
            logits, cost, edits = episode_backward(episode, y, len(columns), scorer.score, scorer.edited,
                effects, pool, rng, c['reward'], arm, edge, policy['suppression'], world/count, credit_trace)
            for p, v in zip(params.values(), master, strict=True):
                if p.grad is not None:
                    v.grad.add_(p.grad.detach().float())
                    p.grad = None
            old.append(logits)
            loss += cost * (world/count)
            pairs += edits
        old = torch.cat(old) if old else torch.empty((0,len(columns)), device=device)
        if step == 0:
            gap = (old.sigmoid() - torch.as_tensor(ref[local.flatten()], device=device)).abs()
            errors = gather(torch.tensor([gap.max().item() if gap.numel() else 0.]))
            if not torch.isfinite(errors).all() or errors.max().item() > c['projection_parity']: raise ValueError('bucket actor probability parity')
        prev = [v.detach().clone() for v in master]
        for v in master:
            v.grad = average(v.grad).to(device)
        norm = torch.nn.utils.clip_grad_norm_(master, c['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            delta = [v-a for v,a in zip(master,prev)]
            for back in range(c['max_backtracks']+1):
                for p,v,a,d in zip(params.values(),master,prev,delta):
                    v.copy_(a+2**(-back)*d); p.copy_(v)
                new = torch.stack([scorer.score(r, columns) for r in local.flatten()]) if len(local) else old
                kl = torch.nn.functional.softplus(new)-torch.nn.functional.softplus(old)-old.sigmoid()*(new-old)
                kl = average(kl.sum() * (world/(episodes.size*len(columns))))
                if -c['projection_parity'] <= kl.item() <= c['max_step_kl']: break
            else: raise ValueError('global KL exceeded')
            # Pad only the collective buffer. Never train or refresh EMA on a padded row.
            slots = -(-count//world)
            padded = new.new_zeros((slots,4,len(columns)))
            padded[:len(local)] = new.reshape(-1,4,len(columns))
            all_new = gather(padded).reshape(world,slots,4,-1).transpose(0,1).reshape(-1,4,len(columns))[:count]
            roster = episodes.flatten()
            sampler.observe(y[roster], all_new.flatten(0,1))
            replay.refresh(roster, all_new.flatten(0,1))
            mean = average(loss).item()
            pairs = int(gather(torch.tensor([pairs])).sum())
        scorer.clear()
        trace.append(dict(step=step+1,loss=mean,kl=kl.item(),norm=norm.item(),ema_updates=sampler.ema.updates,
            roster=roster.tolist(),anchors=count,bucket=bucket,max_tokens=maximum,backtracks=back,
            counterfactual_cards=pairs,seconds=time.monotonic()-start))
        if credit_trace is not None:
            totals = gather(credit_trace).reshape(world, -1).sum(0)
            trace[-1]['weighted_deficits'] = dict(zip(CREDIT_TERMS, (totals[:-1] / count).tolist(), strict=True))
            trace[-1]['counterfactual_anchors'] = int(totals[-1])
        if rank == 0:
            if (step+1)%c['formal']['save_every']==0:
                commit_file(dest/f'update-{step+1}.pt',lambda f:torch.save(dict(step=step+1,master=[v.detach().cpu() for v in master],
                    optimizer=optimizer.state_dict(),ema=sampler.ema.state_dict(),replay=replay.p,config=config_sha),f))
            print(arm_name,step+1,count,mean,kl.item(),trace[-1]['seconds'],flush=True)
        if finite and len(trace) == c['bucket_training']['finite_updates']:
            return trace
    if len(seen) != n: raise ValueError('incomplete TRAIN epoch')
    return trace


def check_epoch(trace, n, world, design, *, finite=False, credit=False):
    """Audit variable steps, real population, geometry and the per-anchor CF budget."""
    from bisect import bisect_left
    spec, _ = geometry(design)
    anchors = []
    for step, row in enumerate(trace, 1):
        count = row['anchors']
        k = bisect_left(spec['max_tokens'], row['max_tokens'])
        roster = np.asarray(row['roster'])
        if (row['step'] != step or row['ema_updates'] != step+1 or row['bucket'] != k
                or not 0 < count <= world*spec['max_anchors'][k]
                or not 0 <= row['counterfactual_cards'] <= 2*count
                or roster.shape != (4*count,) or not np.issubdtype(roster.dtype,np.integer)
                or (roster < 0).any() or (roster >= n).any()):
            raise ValueError('invalid bucket update')
        if credit:
            parts = row['weighted_deficits']
            active = row['counterfactual_anchors']
            if (set(parts) != set(CREDIT_TERMS)
                    or not all(np.isfinite(v) and 0 <= v <= 1 for v in parts.values())
                    or not 0 <= active <= count
                    or not active <= row['counterfactual_cards'] <= 2 * active
                    or not np.isclose(sum(parts.values()), row['loss'], rtol=1e-5, atol=1e-6)):
                raise ValueError('inconsistent business credit accounting')
        anchors.extend(roster[::4])
    if len(anchors) != len(set(anchors)) or (not finite and sorted(anchors) != list(range(n))):
        raise ValueError('incomplete or repeated anchors')
