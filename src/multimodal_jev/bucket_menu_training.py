"""Complete-menu actor training with bounded graphs and sparse rule edits."""
from collections import OrderedDict
from functools import lru_cache
from itertools import count as step_numbers
from math import isfinite

import numpy as np
import torch

from .boundary_interventions import sampled_rivals
from .business_credit import CREDIT_TERMS, consistency_deficit, edited_deficit, row_deficits, validate
from .card_token_buckets import BucketCursor
from .card_tpo_schedule import geometry
from .dynamic_menu_reward import menu_row_terms, true_select_shortfall
from .named_boundary import suppression_cost
from .grouped_menu_training import (
    average_gradients, backward_group, bounded_update, kl_search_start, score_recording_menus, stage_recording_menus,
)
from .stage2_menu_inputs import MenuInputs
from .stage2_step_control import PROBE_SCALED_ADAM, number


def menu_runtime(bucket_training, reward):
    """Validate execution-only settings against the number of length buckets."""
    _, micros = geometry(bucket_training['design'])
    runtime = bucket_training.get('grouped_menus')
    if ('formal_step_control' in bucket_training
            and (bucket_training['formal_step_control'] != PROBE_SCALED_ADAM or runtime is None)):
        raise ValueError('invalid formal Stage2 step control')
    if runtime is None:
        if any(m != 1 for m in micros):
            raise ValueError('grouped_menus must be configured for multiple episodes per microbatch')
    else:
        required = {'menu_batch_rows_by_bucket', 'kl_growth_fraction', 'reuse_kl_recordings', 'activation_checkpointing'}
        if (not isinstance(runtime, dict) or not required <= runtime.keys()
                or runtime.keys() - required - {'pack_by_length', 'reuse_kl_inputs', 'gradient_bucket_bytes',
                    'reuse_training_recordings', 'acoustic_cache_bytes', 'kl_menu_batch_rows_by_bucket',
                    'compact_inputs_by_bucket', 'early_kl_rejection_by_bucket'}
                or 'business_credit' not in reward):
            raise ValueError('invalid grouped full-menu runtime')
        widths = (runtime['menu_batch_rows_by_bucket'],
                  runtime.get('kl_menu_batch_rows_by_bucket', runtime['menu_batch_rows_by_bucket']))
        compact = runtime.get('compact_inputs_by_bucket', [False] * len(micros))
        early_kl = runtime.get('early_kl_rejection_by_bucket', [False] * len(micros))
        fraction = runtime['kl_growth_fraction']
        if (any(not isinstance(group, list) or len(group) != len(micros)
                or any(type(w) is not int or w < 1 for w in group) for group in widths)
                or type(fraction) not in (int, float) or not isfinite(fraction) or not 0 <= fraction < 1
                or type(runtime['reuse_kl_recordings']) is not bool
                or type(runtime['activation_checkpointing']) is not bool
                or any(type(runtime.get(key, 0)) is not int or runtime.get(key, 0) < 0
                       for key in ('gradient_bucket_bytes', 'acoustic_cache_bytes'))
                or any(type(runtime.get(key, False)) is not bool for key in
                       ('pack_by_length', 'reuse_kl_inputs', 'reuse_training_recordings'))
                or any(not isinstance(flags, list) or len(flags) != len(micros)
                       or any(type(enabled) is not bool for enabled in flags)
                       for flags in (compact, early_kl))
                or (('kl_menu_batch_rows_by_bucket' in runtime or any(early_kl))
                    and not runtime.get('reuse_kl_inputs', False))):
            raise ValueError('invalid grouped full-menu runtime')
    return micros, runtime


def episode_batches(sampler, population, lengths, design, world, seed):
    """Choose all four recordings from the current EMA before measuring the longest row."""
    spec, _ = geometry(design)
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


def projected_recordings(backbone, pack, ids, device, max_bytes):
    """Cache model-bound projected audio on the host across macro batches."""
    from .card_training_acoustics import frozen_frames

    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError('positive acoustic cache capacity required')
    cached, used = OrderedDict(), 0

    def get(row):
        nonlocal used
        if row in cached:
            cached.move_to_end(row)
            return cached[row][0]
        inputs = pack.read(ids[row])
        frames = frozen_frames(backbone, inputs['input_features'].to(device),
                               inputs['input_features_mask'].to(device)).cpu().contiguous()
        if frames.ndim != 2 or frames.shape[0] != inputs['input_ids'].numel():
            raise ValueError('frozen acoustic length differs')
        # The raw pack owns the mapped acoustic inputs. Retain only lightweight
        # views and account for owned token and projected-frame storage.
        size = frames.untyped_storage().nbytes() + inputs['input_ids'].untyped_storage().nbytes()
        result = inputs, frames
        if size <= max_bytes:
            while used + size > max_bytes:
                _, (_, evicted) = cached.popitem(last=False)
                used -= evicted
            cached[row] = result, size
            used += size
        return result

    return get


class RecordingScorer:
    """Reuse frozen audio and batch full menus over recordings and rule cards."""
    def __init__(self, model, pack, ids, tiles, effects, opt, pid, device, batch_rows, render, *,
                 recording_source=None, collate=None, recompute=False, pack_by_length=False,
                 kl_batch_rows=None, compact_inputs=False, exact_length_attention=False):
        from itertools import islice

        from .card_training_acoustics import frozen_frames
        from .context_audio_collate import collate_card_text

        if kl_batch_rows is None:
            kl_batch_rows = batch_rows
        if any(type(width) is not int or width < 1 for width in (batch_rows, kl_batch_rows)):
            raise ValueError('forward row cap must be a positive integer')
        if recompute and model.training:
            raise ValueError('menu checkpointing requires deterministic evaluation mode')
        if compact_inputs and collate is not None:
            raise ValueError('compact menu inputs require the authenticated acoustic path')
        self.scored_rows = 0
        self.padded_tokens = 0

        @lru_cache(maxsize=None)
        def recording(r):
            if recording_source is None:
                inputs = pack.read(ids[r])
                frames = inputs.get('projected_audio')
                if frames is None:
                    frames = frozen_frames(model.backbone, inputs['input_features'].to(device),
                                           inputs['input_features_mask'].to(device))
            else:
                inputs, frames = recording_source(r)
            if frames.shape[0] != inputs['input_ids'].numel():
                raise ValueError('frozen acoustic length differs')
            return inputs, frames

        compact = MenuInputs(recording, opt) if compact_inputs else None

        def prepare(rows):
            if compact is not None:
                return compact.prepare(rows)
            items, features = [], []
            for j, (r, tile) in enumerate(rows):
                inputs, frames = recording(int(r))
                item = next(render(inputs, [tile], opt, ids[int(r)], pid))
                item['request_id'] += f':grouped-{j}'
                items.append(item)
                features.append(frames)
            if 'projected_audio' in items[0]['inputs']:
                from .card_training_acoustics import collate_projected
                packed, marker = collate_projected(items, policy_id=pid, **opt)
            elif collate is None:
                packed, marker = collate_card_text(items, policy_id=pid, **opt)
            else:
                packed, marker = collate(items, features, opt)
            return packed, marker, features

        @lru_cache(maxsize=None)
        def device_frames(row):
            return recording(row)[1].to(device)

        def forward(prepared, *, return_marker=False):
            packed, marker, features = prepared
            self.scored_rows += packed['input_ids'].shape[0]
            self.padded_tokens += packed['input_ids'].numel()
            tokens, mask, pos = (packed[k].to(device) for k in ('input_ids','attention_mask','position_ids'))
            embed = model.backbone.get_input_embeddings()(tokens)
            if compact is not None:
                owners, gather, slots = features
                source = torch.cat([device_frames(row) for row in owners], dim=0)
                audio = source.index_select(0, gather.to(device))
                embed = embed.flatten(0, 1).index_copy(0, slots.to(device), audio).view_as(embed)
            else:
                audio = packed.get('projected')
                if audio is None:
                    audio = torch.cat(features, dim=0)
                audio = audio.to(device)
                slots = model.backbone.get_placeholder_mask(tokens, embed, audio)
                embed = embed.masked_scatter(slots, audio)
            def backbone(embeds, attention, positions):
                from contextlib import nullcontext
                from .card_attention_groups import by_length
                # Scope identical kernel geometry to both forward and autograd recomputation.
                with by_length(contiguous=True) if exact_length_attention else nullcontext():
                    return model.backbone(inputs_embeds=embeds, attention_mask=attention,
                                          position_ids=positions, use_cache=False, return_dict=True).last_hidden_state
            args = (embed, mask, pos)
            if recompute and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                hidden = checkpoint(backbone, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                hidden = backbone(*args)
            positions = marker.to(device)
            logits = model.decision_head(hidden, positions, mask.bool(), return_logits=True).flatten().float()
            if return_marker:
                if positions.shape != (len(logits), 1):
                    raise ValueError('matched pair requires one decision marker')
                vector = hidden.detach().gather(1, positions[..., None].expand(-1, -1, hidden.shape[-1]))
                return logits, vector[:, 0, :]
            return logits

        def plan(rows, limit):
            rows = list(rows)
            if not exact_length_attention and (not pack_by_length or len(rows) <= limit):
                return iter(rows), None
            sizes = [recording(int(r))[1].shape[0] + len(pre) + len(post)
                     for r, (pre, post) in rows]
            order = np.argsort(sizes, kind='stable')
            return (rows[i] for i in order), np.argsort(order)

        def restore(chunks, order):
            if not chunks:
                return torch.empty((0,), device=device)
            scores = torch.cat(chunks)
            return scores if order is None else scores.index_select(0, torch.as_tensor(order, device=device))

        def score_rows(rows, *, row_cap=None):
            width = batch_rows if row_cap is None else row_cap
            rows, order = plan(rows, width)
            chunks = []
            while block := list(islice(rows, width)):
                chunks.append(forward(prepare(block)))
            return restore(chunks, order)

        def sparse_with_markers(rows):
            rows, order = plan(rows, batch_rows)
            scores, markers = [], []
            while block := list(islice(rows, batch_rows)):
                z, h = forward(prepare(block), return_marker=True)
                scores.append(z)
                markers.append(h)
            return restore(scores, order), restore(markers, order)

        self.sparse_with_markers = sparse_with_markers

        def menu_rows(requests):
            count = len(requests[0][1]) if requests else len(tiles)
            if any(len(cols) != count for _, cols in requests):
                raise ValueError('grouped full menus must have equal candidate counts')
            return ((r, tiles[col]) for r, cols in requests for col in cols), (len(requests), count)

        def menus(requests):
            rows, shape = menu_rows(requests)
            return score_rows(rows).reshape(shape)

        def stage_menus(requests, *, check_prefix=False):
            """Build invariant CPU inputs once; score them afresh for each set of weights."""
            rows, shape = menu_rows(requests)
            rows, order = plan(rows, kl_batch_rows)
            blocks = []
            while block := list(islice(rows, kl_batch_rows)):
                packed, marker, features = prepare(block)
                # The frozen frames are shared per recording, not retained once per card.
                packed.pop('projected', None)
                blocks.append((packed, marker, features))
            if not check_prefix:
                return lambda: restore([forward(batch) for batch in blocks], order).reshape(shape)

            # Empty tail ranks still participate in the same prefix collective.
            first_width = blocks[0][0]['input_ids'].shape[0] if blocks else 0
            first_indices = (np.arange(first_width) if order is None else np.argsort(order)[:first_width])

            def checked(reject):
                scores = [forward(blocks[0])] if blocks else []
                prefix = scores[0] if scores else torch.empty((0,), device=device)
                if reject(prefix, first_indices):
                    return None
                scores.extend(forward(batch) for batch in blocks[1:])
                return restore(scores, order).reshape(shape)

            return checked

        self.score = lambda r, cols: menus([(int(r), list(cols))])[0]
        self.prime_recordings = lambda: [recording(r) for r in range(len(ids))]
        self.sparse = score_rows
        self.menus = menus
        self.stage_menus = stage_menus
        self.edited_many = lambda requests: score_rows((int(r), effects.edited(o, b, kind))
                                                       for r, o, b, kind in requests)
        self.edited = lambda r, o, b, kind: score_rows([(int(r), effects.edited(o, b, kind))])[0]
        def clear():
            device_frames.cache_clear()
            recording.cache_clear()

        self.clear = clear


def fit_epoch(c, arm_name, rows, ids, y, ref, n, sampler, replay, model, pack, tiles,
              effects, pool, edge, opt, pid, device, params, master, optimizer,
              rank, world, average, gather, dest, config_sha, render, finite=False, *, step_scale=None):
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
    design = c['bucket_training']['design']
    micros_by_bucket, runtime = menu_runtime(c['bucket_training'], c['reward'])
    fixed_step = not finite and c['bucket_training'].get('formal_step_control') == PROBE_SCALED_ADAM
    if fixed_step != (step_scale is not None):
        raise ValueError('formal Stage2 step scale does not match the frozen mode')
    if fixed_step:
        if not number(step_scale) or not 0 < step_scale <= 1:
            raise ValueError('invalid formal step scale')
        # In Adam without weight decay the learning rate scales the proposed delta.
        for group in optimizer.param_groups:
            group['lr'] = c['lr'] * step_scale
    if runtime is not None and model.training:
        raise ValueError('menu batching and score reuse require deterministic evaluation mode')
    compact_by_bucket = (runtime or {}).get('compact_inputs_by_bucket', [False] * len(micros_by_bucket))
    early_kl_by_bucket = (runtime or {}).get('early_kl_rejection_by_bucket', [False] * len(micros_by_bucket))
    search_cfg = (dict(max_step_kl=c['max_step_kl'], growth_kl_fraction=runtime['kl_growth_fraction'])
                  if runtime is not None else None)
    search_state = None
    cache_bytes = runtime.get('acoustic_cache_bytes', 0) if runtime else 0
    from .projected_audio_pack import ProjectedAudioPack
    recording_source = (projected_recordings(model.backbone, pack, ids, device, cache_bytes)
                        if cache_bytes and not isinstance(pack, ProjectedAudioPack) else None)
    kl_rows_by_bucket = (runtime.get('kl_menu_batch_rows_by_bucket', runtime['menu_batch_rows_by_bucket'])
                         if runtime else None)
    batches = episode_batches(sampler, n, lengths, design, world, c['seed'])
    for step in step_numbers():
        sampling_start = time.monotonic()
        batch = next(batches, None)
        if batch is None:
            break
        start = time.monotonic()
        sampling_seconds = start - sampling_start
        episodes, bucket, maximum = batch
        count = len(episodes)
        if seen.intersection(episodes[:,0]): raise ValueError('repeated TRAIN anchor')
        seen.update(episodes[:,0])
        local = episodes[rank::world]
        batch_rows = runtime['menu_batch_rows_by_bucket'][bucket] if runtime is not None else width
        kl_rows = kl_rows_by_bucket[bucket] if kl_rows_by_bucket is not None else batch_rows
        scorer = RecordingScorer(model, pack, ids, tiles, effects, opt, pid, device, batch_rows, render,
                                 recording_source=recording_source, kl_batch_rows=kl_rows,
                                 recompute=runtime is not None and runtime['activation_checkpointing'],
                                 pack_by_length=runtime is not None and runtime.get('pack_by_length', False),
                                 compact_inputs=compact_by_bucket[bucket])
        optimizer.zero_grad(set_to_none=True)
        for v in master:
            v.grad = torch.zeros_like(v)
        old = []
        loss = torch.zeros((), device=device)
        pairs = 0
        credit_trace = (loss.new_zeros(len(CREDIT_TERMS) + 1)
                        if 'business_credit' in c['reward'] else None)
        micro = micros_by_bucket[bucket]
        for offset in range(0, len(local), micro):
            block = local[offset:offset+micro]
            for p in params.values():
                p.grad = None
            randomizers = [np.random.default_rng([c['seed'], step, int(episode[0])]) for episode in block]
            if runtime is not None:
                logits, cost, edits, terms, active = backward_group(
                    block, y, len(columns), scorer, effects, pool, randomizers,
                    c['reward'], edge, count, scale=world,
                    reuse_recordings=runtime.get('reuse_training_recordings', False))
                logits = logits.flatten(0, 1)
                loss += cost * world
                credit_trace[:-1] += terms
                credit_trace[-1] += active
            else:
                logits, cost, edits = episode_backward(block[0], y, len(columns), scorer.score, scorer.edited,
                    effects, pool, randomizers[0], c['reward'], arm, edge, policy['suppression'], world/count, credit_trace)
                loss += cost * (world/count)
            for p, v in zip(params.values(), master, strict=True):
                if p.grad is not None:
                    v.grad.add_(p.grad.detach().float())
                    p.grad = None
            old.append(logits)
            pairs += edits
        old = torch.cat(old) if old else torch.empty((0,len(columns)), device=device)
        if step == 0:
            gap = (old.sigmoid() - torch.as_tensor(ref[local.flatten()], device=device)).abs()
            errors = gather(torch.tensor([gap.max().item() if gap.numel() else 0.]))
            if not torch.isfinite(errors).all() or errors.max().item() > c['projection_parity']: raise ValueError('bucket actor probability parity')
        train_scored_rows, train_padded_tokens = scorer.scored_rows, scorer.padded_tokens
        prev = None if fixed_step else [v.detach().clone() for v in master]
        sync_start = time.monotonic()
        gradient_bucket = runtime.get('gradient_bucket_bytes', 0) if runtime is not None else 0
        if gradient_bucket:
            if world > 1:
                average_gradients(master, average, gradient_bucket)
        else:
            for v in master:
                v.grad = average(v.grad).to(device)
        gradient_sync_seconds = time.monotonic() - sync_start
        norm = torch.nn.utils.clip_grad_norm_(master, c['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            if fixed_step:
                for parameter, value in zip(params.values(), master, strict=True):
                    parameter.copy_(value)
                # The next batch samples from logits observed one update earlier.
                observed = old
                step_evidence = dict(kl=None, kl_checks=0, step_scale=step_scale, backtracks=0,
                                     effective_lr=optimizer.param_groups[0]['lr'])
                kl_seconds = 0.
            else:
                kl_start = time.monotonic()
                options = dict(grouped=runtime is not None,
                               reuse_recordings=runtime is not None and runtime['reuse_kl_recordings'])
                check_prefix = search_state is None and early_kl_by_bucket[bucket]
                score = (stage_recording_menus(scorer, local, columns, **options, check_prefix=check_prefix)
                         if runtime is not None and runtime.get('reuse_kl_inputs', False) else
                         lambda: score_recording_menus(scorer, local, columns, **options))
                observed, search_state = bounded_update(
                    params.values(), master, prev, old, score,
                    lambda total: average(total * (world / (episodes.size * len(columns)))),
                    max_step_kl=c['max_step_kl'], negative_tolerance=c['projection_parity'],
                    max_backtracks=c['max_backtracks'], start=kl_search_start(search_cfg, search_state),
                    early_rejection=check_prefix)
                step_evidence = dict(search_state, backtracks=search_state['step_halvings'])
                kl_seconds = time.monotonic() - kl_start
                del score
            # Pad only the collective buffer. Never train or refresh EMA on a padded row.
            slots = -(-count//world)
            padded = observed.new_zeros((slots,4,len(columns)))
            padded[:len(local)] = observed.reshape(-1,4,len(columns))
            gathered = gather(padded).reshape(world,slots,4,-1).transpose(0,1).reshape(-1,4,len(columns))[:count]
            roster = episodes.flatten()
            sampler.observe(y[roster], gathered.flatten(0,1))
            replay.refresh(roster, gathered.flatten(0,1))
            mean = average(loss).item()
            pairs = int(gather(torch.tensor([pairs])).sum())
        scorer.clear()
        trace.append(dict(step=step+1,loss=mean,norm=norm.item(),ema_updates=sampler.ema.updates,
            roster=roster.tolist(),anchors=count,bucket=bucket,max_tokens=maximum,
            kl_seconds=kl_seconds, **step_evidence,
            gradient_sync_seconds=gradient_sync_seconds,
            rank_train_scored_rows=train_scored_rows, rank_train_padded_tokens=train_padded_tokens,
            rank_kl_scored_rows=scorer.scored_rows-train_scored_rows,
            rank_kl_padded_tokens=scorer.padded_tokens-train_padded_tokens,
            microbatch_per_rank=micro, menu_batch_rows=batch_rows,
            kl_menu_batch_rows=kl_rows,
            counterfactual_cards=pairs,sampling_seconds=sampling_seconds,seconds=time.monotonic()-start))
        if credit_trace is not None:
            totals = gather(credit_trace).reshape(world, -1).sum(0)
            trace[-1]['weighted_deficits'] = dict(zip(CREDIT_TERMS, (totals[:-1] / count).tolist(), strict=True))
            trace[-1]['counterfactual_anchors'] = int(totals[-1])
        if rank == 0:
            if (step+1)%c['formal']['save_every']==0:
                commit_file(dest/f'update-{step+1}.pt',lambda f:torch.save(dict(step=step+1,master=[v.detach().cpu() for v in master],
                    optimizer=optimizer.state_dict(),ema=sampler.ema.state_dict(),replay=replay.p,config=config_sha,
                    kl_search=search_state,step_scale=step_scale),f))
            print(arm_name,step+1,count,mean,step_evidence['kl'],trace[-1]['seconds'],flush=True)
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
