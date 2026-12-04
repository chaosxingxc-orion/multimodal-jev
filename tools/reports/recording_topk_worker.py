"""Train against the actor's strongest rivals within each recording's frozen shortlist."""
from time import perf_counter

import numpy as np
import torch

from multimodal_jev.bucket_menu_training import RecordingScorer
from multimodal_jev.contract_select_training import epoch_batches, optimizer_step
from multimodal_jev.recording_topk import TERMS, COUNTERS, nominate, batch_objective
from tools.reports.card_scoring_benchmark import render


class StepTiming:
    fields = ('source_read', 'scan_and_transfer', 'host_topk', 'selected_forward',
              'threshold_and_loss', 'backward_and_grad_setup', 'gradient_reduce',
              'optimizer', 'stats')

    def __init__(self, device):
        self.sync = getattr(torch, device.type).synchronize if device.type != 'cpu' else lambda: None
        self.sync()
        self.start = self.last = perf_counter()
        self.seconds = {}

    def mark(self, name):
        self.sync()
        now = perf_counter()
        self.seconds[name] = now - self.last
        self.last = now

    def report(self, rank, world, anchors, device, sum_tensor):
        rows = torch.zeros((world, len(self.fields)), device=device)
        rows[rank] = rows.new_tensor([self.seconds.get(k, 0.) for k in self.fields])
        values = sum_tensor(rows).cpu().numpy()
        totals = values.sum(axis=1)
        slow = int(totals.argmax())
        # Component maxima from different ranks must never be added together.
        wall = float(totals[slow])
        return dict(rank=slow, seconds=dict(zip(self.fields, values[slow].tolist())),
                    macro_seconds=wall, anchors_per_second=anchors / wall)


class RecordingTopKRun:
    def __init__(self, inputs, design, pairs, support, pack, model, tiles, opt, parent, device):
        self.cfg = design['recording_topk']
        self.timing_steps = design['trainer'].get('timing_steps', [])
        if not isinstance(self.timing_steps, list) or any(type(i) is not int or i < 1 for i in self.timing_steps):
            raise ValueError('invalid timing step selection')
        self.geometry = design['bucket_training']
        self.ids = sorted(pairs)
        self.full = self.cfg.get('mode') == 'global_actor_harness'
        self.dual = self.cfg.get('mode') == 'global_actor_dual'
        self.full |= self.dual
        if self.full:
            from multimodal_jev.harness_topk import validate, TERMS as terms
            if self.dual:
                from multimodal_jev.harness_topk import validate_dual as validate, DUAL_TERMS as terms
            from tools.reports.build_stage2_contract_select import load
            labels = load(inputs/'menu-order.json')
            if set(labels) != tiles.keys() or len(set(labels)) != len(labels) or not pairs or any(
                    pairs[u]['positive'] != support[u]['positive'] for u in self.ids):
                raise ValueError('invalid full actor menu or source TRAIN labels')
            validate(self.cfg,len(labels))
            self.gold = np.array([labels.index(pairs[u]['positive']) for u in self.ids])
            self.terms, self.width = terms, len(labels)-1
        else:
            with np.load(inputs/'prior.npz', allow_pickle=False) as f:
                labels, ids = f['labels'].tolist(), f['ids'].tolist()
                if (len(set(labels)) != len(labels) or set(labels) != tiles.keys() or
                        len(set(ids)) != len(ids) or set(ids) != support.keys() or
                        not pairs.keys() <= support.keys() or not pairs):
                    raise ValueError('mismatched TRAIN priors, anchors or compiled cards')
                index = {uid: i for i, uid in enumerate(ids)}
                if any(pairs[u]['positive'] != support[u]['positive'] for u in self.ids):
                    raise ValueError('anchor labels differ from support')
                self.gold = np.array([labels.index(pairs[u]['positive']) for u in self.ids])
                self.candidates = nominate(f['probs'][[index[u] for u in self.ids]], self.gold, self.cfg)
            self.terms, self.width = TERMS, self.cfg['candidate_width']
        self.tiles = [tiles[label] for label in labels]
        lens = np.array([sum(map(len, tile)) for tile in self.tiles])
        frames = np.array([pack.entries[u][4] for u in self.ids])
        self.lengths = dict(enumerate((frames + (lens.max() if self.full else np.maximum(lens[self.gold], lens[self.candidates].max(1)))).tolist()))
        self.pack, self.model, self.opt, self.pid, self.device = pack, model, opt, parent['policy_id'], device

    def epoch(self, *, seed, epoch, bounds, micros, world, rank, limit, finite, params, master,
              optimizer, clip, reduce_grads, sum_tensor, trace, seen, probe_batches=None):
        if max(self.lengths.values()) > limit:
            raise ValueError('shortlisted pair exceeds context limit')
        if probe_batches is not None and (finite or world != 1 or not self.dual):
            raise ValueError('matched timing schedules require an isolated dual-objective lane')
        batches = (epoch_batches(self.lengths, bounds, micros, world, seed + epoch)
                   if probe_batches is None else probe_batches)
        if finite:
            full = [row for row in batches if len(row[1]) == micros[row[0]] * world]
            tails = [row for row in batches if len(row[1]) < micros[row[0]] * world and (world == 1 or len(row[1]) % world)]
            if not full or not tails:
                raise ValueError('finite acceptance requires a full and an uneven macro')
            batches = [max(full, key=lambda row: sum(self.lengths[i] for i in row[1])), min(tails, key=lambda row: len(row[1]))]
        for bucket, macro in batches:
            timer = (StepTiming(self.device) if self.dual and self.timing_steps
                     and (finite or len(trace)+1 in self.timing_steps) else None)
            shard = macro[rank::world]
            if shard:
                scorer = RecordingScorer(self.model, self.pack, [self.ids[i] for i in shard], [], None,
                    self.opt, self.pid, self.device, self.cfg['forward_row_cap'], render,
                    recompute=self.geometry['activation_checkpointing'], compact_inputs=True,
                    exact_length_attention=self.geometry['exact_length_attention'])
                if self.dual:
                    from multimodal_jev.harness_topk import selected_logits
                    if timer:
                        scorer.prime_recordings()
                        timer.mark('source_read')
                    pos, neg, _, counts = selected_logits(scorer, self.tiles, self.gold[shard], self.cfg,
                                                          timer.mark if timer else None)
                elif self.full:
                    from multimodal_jev.harness_topk import batch_objective as full_objective
                    parts, loss, counts = full_objective(scorer,self.tiles,self.gold[shard],self.cfg,len(macro))
                else:
                    parts, loss, counts = batch_objective(scorer, self.tiles, self.gold[shard],
                        self.candidates[shard], self.cfg, len(macro))
            else:
                parts = torch.zeros(len(self.terms), device=self.device)
                loss, counts = parts.sum(), (0,) * len(COUNTERS)
            if self.dual:
                from multimodal_jev.harness_topk import macro_threshold, dual_objective
                if not shard:
                    pos = parts.new_empty(0)
                    neg = parts.new_empty((0,self.cfg['top_k']))
                previous = trace[-1]['threshold'] if trace else self.cfg['initial_threshold']
                raw, threshold = macro_threshold(pos, neg, len(macro), rank, world, previous, self.cfg['ema_beta'], sum_tensor)
                parts, loss = dual_objective(pos, neg, self.cfg, len(macro), threshold)
            def timed_reduce(values):
                timer.mark('backward_and_grad_setup')
                reduce_grads(values)
                timer.mark('gradient_reduce')

            if timer:
                timer.mark('threshold_and_loss')
            _, norm = optimizer_step(None, shard, params, master, optimizer, clip, macro_count=len(macro),
                                     reduce_sum=timed_reduce if timer else reduce_grads, objective=loss)
            if timer:
                timer.mark('optimizer')
            if shard:
                scorer.clear()
            stats = sum_tensor(torch.cat((loss.detach()[None], parts.detach(), parts.new_tensor(counts)))).tolist()
            row = dict(step=len(trace)+1, epoch=epoch, bucket=bucket, anchors=len(macro), loss=stats[0], norm=float(norm),
                       top_k=self.cfg['top_k'], candidate_width=self.width,
                       **dict(zip(self.terms, stats[1:1+len(self.terms)], strict=True)),
                       **dict(zip(COUNTERS, map(int, stats[1+len(self.terms):]), strict=True)))
            if self.dual:
                row.update(raw_threshold=raw, threshold=threshold)
            if timer:
                timer.mark('stats')
                row['timing'] = timer.report(rank, world, len(macro), self.device, sum_tensor)
            trace.append(row)
            seen.extend(self.ids[i] for i in macro)
            if rank == 0:
                print('stage2-recording-topk', row, flush=True)
