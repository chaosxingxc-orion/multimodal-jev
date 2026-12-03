"""Batch independent full-menu episodes while preserving per-episode credit."""
import numpy as np
import torch
from torch.nn.functional import softplus

from .boundary_interventions import sampled_rivals
from .business_credit import CREDIT_TERMS, edited_deficit, menu_deficits


def backward_group(episodes, gold, columns, scorer, effects, pool, randomizers,
                   reward, edge, macro_size, *, scale=1., reuse_recordings=False):
    """Score the full menu for each recording, then accumulate one microbatch loss."""
    episodes = np.asarray(episodes)
    if episodes.ndim != 2 or episodes.shape[1] != 4 or not 1 <= len(episodes) <= macro_size:
        raise ValueError('expected complete four-recording episodes in a real macro batch')
    labels = gold[episodes]
    if not ((labels[:, 0] == labels[:, 1]) & (labels[:, 2] == labels[:, 3])
            & (labels[:, 0] != labels[:, 2])).all():
        raise ValueError('incorrect episode labels')
    credit = reward['business_credit']
    weights = credit['weights']
    candidate_ids = range(columns)
    # Restore all positions before computing credit. index_select accumulates
    # the gradient of every occurrence into the one evaluated recording.
    menu = score_recording_menus(scorer, episodes, candidate_ids, grouped=True,
                                 reuse_recordings=reuse_recordings).reshape(len(episodes), 4, columns)
    probability = menu.sigmoid()
    menu_weights = menu.new_tensor([weights[name] for name in CREDIT_TERMS[:3]])
    targets = torch.as_tensor(labels, device=menu.device, dtype=torch.long)
    truth = probability.gather(2, targets[..., None]).squeeze(-1)
    weak = torch.minimum(truth[:, ::2], truth[:, 1::2])
    strong = torch.maximum(truth[:, ::2], truth[:, 1::2]).detach()
    consistency = (strong - weak).square().mean(1) * weights['consistency']
    parts = menu_deficits(menu.reshape(-1, columns), probability.reshape(-1, columns), targets.reshape(-1),
                          reward, edge, credit['choice_power'])
    parts = parts.reshape(len(episodes), 4, len(CREDIT_TERMS[:3]))
    menu_credit = (parts * menu_weights).mean(1)
    anchor_probability = probability[:, 0]
    sampling = anchor_probability.detach().cpu().numpy()
    picks = [sampled_rivals(effects, int(row), gold, sampling[i], pool, rng)
             for i, (row, rng) in enumerate(zip(episodes[:, 0], randomizers, strict=True))]
    correction, edits = edited_credit(episodes[:, 0], picks, anchor_probability, scorer, reward, credit['edit_margin'])
    correction = correction * weights['counterfactual']
    active_weight = menu.new_tensor([
        1. if selected else sum(w for k, w in weights.items() if k != 'counterfactual')
        for selected in picks])
    contributions = torch.cat((menu_credit, consistency[:, None], correction[:, None]), dim=1)
    costs = contributions.sum(1) / active_weight
    (costs.sum() * (scale / macro_size)).backward()
    terms = (contributions.detach() / active_weight[:, None]).sum(0)
    return (menu.detach(), costs.detach().sum() / macro_size, edits,
            terms, sum(bool(p) for p in picks))


def edited_credit(anchors, picks, probability, scorer, reward, margin):
    """Batch only selected edits and keep the clause-removed controls detached."""
    requests = [(i, int(anchors[i]), *edit) for i, selected in enumerate(picks) for edit in selected]
    if not requests:
        return probability.new_zeros(len(picks)), 0
    controls = [(r, owner, peer, kind) for _, r, owner, peer, kind, _ in requests if kind == 'listed']
    positives = [(r, owner, peer, kind) for _, _, owner, peer, kind, r in requests]
    additions = [(r, owner, peer, kind) for _, r, owner, peer, kind, _ in requests if kind != 'listed']
    live = list(dict.fromkeys(positives + additions))
    edit_scores = dict(zip(live, scorer.edited_many(live).sigmoid().unbind(), strict=True))
    extra = [r for r in dict.fromkeys(controls) if r not in edit_scores]
    if extra:
        with torch.no_grad():
            edit_scores.update(zip(extra, scorer.edited_many(extra).sigmoid().unbind(), strict=True))
    control_values = [edit_scores[request].detach() for request in controls]
    positive_values = [edit_scores[request] for request in positives]
    addition_values = [edit_scores[request] for request in additions]
    off_iter, true_iter, add_iter = iter(control_values), iter(positive_values), iter(addition_values)
    i = [req[0] for req in requests]
    owners = [req[2] for req in requests]
    original = probability[i, owners]
    listed = [req[4] == 'listed' for req in requests]
    on = torch.stack([base if is_listed else next(add_iter) for base, is_listed in zip(original, listed, strict=True)])
    off = torch.stack([next(off_iter) if is_listed else base for base, is_listed in zip(original, listed, strict=True)])
    deficit = edited_deficit(on, off, torch.stack(positive_values), reward, margin)
    result, cursor = [], 0
    for selected in picks:
        size = len(selected)
        result.append(deficit[cursor:cursor+size].mean() if size else deficit.new_zeros(()))
        cursor += size
    return torch.stack(result), cursor


def recording_requests(rows, columns, reuse_recordings):
    rows = np.asarray(rows).reshape(-1)
    if not reuse_recordings or not len(rows):
        return [(int(r), columns) for r in rows], None
    _, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
    if len(first) == len(rows):
        return [(int(row), columns) for row in rows], None
    order = np.argsort(first)
    return [(int(r), columns) for r in rows[first[order]]], np.argsort(order)[inverse]


def restore_recordings(scores, inverse):
    return scores if inverse is None else scores.index_select(0, torch.as_tensor(inverse, device=scores.device))


def score_recording_menus(scorer, rows, columns, *, grouped, reuse_recordings):
    """One score per distinct recording, restored to episode order."""
    requests, inverse = recording_requests(rows, columns, reuse_recordings)
    scores = (scorer.menus(requests) if grouped or not requests else
              torch.cat([scorer.menus([request]) for request in requests]))
    return restore_recordings(scores, inverse)


def stage_recording_menus(scorer, rows, columns, *, grouped, reuse_recordings, check_prefix=False):
    """Reuse immutable collation across KL trials, with fresh logits at every trial."""
    if not grouped:
        raise ValueError('staged inputs require grouped scoring')
    requests, inverse = recording_requests(rows, columns, reuse_recordings)
    if not check_prefix:
        score = scorer.stage_menus(requests)
        return lambda: restore_recordings(score(), inverse)

    # Use one original position per unique recording as a subset of the full
    # KL denominator. No assumption is needed about the other occurrences.
    first = None if inverse is None else np.unique(inverse, return_index=True)[1]
    score = scorer.stage_menus(requests, check_prefix=True)

    def checked(reject):
        def check(logits, indices):
            if first is not None:
                width = len(columns)
                indices = first[indices // width] * width + indices % width
            return reject(logits, indices)

        logits = score(check)
        return None if logits is None else restore_recordings(logits, inverse)

    return checked


def kl_search_start(config, previous):
    if config is None or previous is None:
        return 0
    # One larger dyadic step is worth trying after a comfortably accepted step.
    grow = previous['kl'] <= config['max_step_kl'] * config['growth_kl_fraction']
    return max(0, previous['step_halvings'] - int(grow))


@torch.no_grad()
def average_gradients(master, average, max_bytes):
    """Reduce contiguous FP32 buckets while keeping the existing rank mean."""
    bucket, size = [], 0

    def reduce_bucket():
        if len(bucket) == 1:
            gradient = bucket[0]
            gradient.copy_(average(gradient))
        elif bucket:
            flat = torch.cat([gradient.reshape(-1) for gradient in bucket])
            reduced = average(flat)
            for gradient, value in zip(bucket, reduced.split([g.numel() for g in bucket]), strict=True):
                gradient.copy_(value.view_as(gradient))

    for parameter in master:
        gradient = parameter.grad
        nbytes = gradient.numel() * gradient.element_size()
        if size + nbytes > max_bytes:
            reduce_bucket()
            bucket, size = [], 0
        bucket.append(gradient)
        size += nbytes
    reduce_bucket()


@torch.no_grad()
def bounded_update(params, master, previous, old, score, global_mean, *,
                   max_step_kl, negative_tolerance, max_backtracks, start=0, early_rejection=False):
    """Check the exact updated policy and return the accepted scores for EMA/replay."""
    if not 0 <= start <= max_backtracks:
        raise ValueError('invalid KL search start')
    delta = [value - before for value, before in zip(master, previous, strict=True)]
    base_prob = old.sigmoid()
    base_partition = softplus(old)
    checks = []
    prefix_rejections = []
    prefix_lower_bound = 0.
    before_cpu = old.flatten().cpu().double() if early_rejection else None

    def reject(logits, indices):
        nonlocal prefix_lower_bound
        # Pinsker: KL(Ber(p) || Ber(q)) >= 2 * (p-q)^2. The prefix covers
        # a subset of real cells and uses the full global denominator.
        before = before_cpu.index_select(0, torch.as_tensor(indices))
        delta = before.sigmoid() - logits.cpu().double().sigmoid()
        prefix_lower_bound = float(global_mean(2 * delta.square().sum()))
        return prefix_lower_bound > max_step_kl + negative_tolerance

    accepted = False
    try:
        for halvings in range(start, max_backtracks + 1):
            for p, value, before, change in zip(params, master, previous, delta, strict=True):
                value.copy_(before + 2.**(-halvings) * change)
                p.copy_(value)
            new = score(reject) if early_rejection else score()
            if new is None:
                prefix_rejections.append(dict(step_halvings=halvings, kl_lower_bound=prefix_lower_bound))
                continue
            if new.shape != old.shape:
                raise ValueError('updated menu does not match the original roster')
            # KL(Bernoulli(old) || Bernoulli(new)); global_mean keeps true row weights.
            kl = float(global_mean((softplus(new) - base_partition - base_prob * (new - old)).sum()))
            checks.append(kl)
            if -negative_tolerance <= kl <= max_step_kl:
                accepted = True
                return new, dict(kl=kl, step_halvings=halvings, kl_checks=len(checks),
                                 kl_search_start=start, kl_trace=checks,
                                 kl_prefix_rejections=prefix_rejections)
        last = checks[-1] if checks else prefix_rejections[-1]['kl_lower_bound']
        raise ValueError(f'global KL exceeded after {len(checks) + len(prefix_rejections)} trials; '
                         f'last full KL or lower bound={last}')
    finally:
        if not accepted:
            for p, value, before in zip(params, master, previous, strict=True):
                value.copy_(before)
                p.copy_(value)
