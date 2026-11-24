"""Time host collation on reconstructed tensors with archived per-pair geometry."""
import argparse
from collections import defaultdict
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.context_audio_collate import collate_card_text, collate_context_audio
from multimodal_jev.local_checkpoint import commit_json
from tools.reports.audit_card_latency import percentile


def make_rows(neighbors, config, mels):
    rows = []
    audio = {}
    chunk = config['audio_chunk_size']
    for item in neighbors:
        uid = item['id'].rsplit(':', 1)[0]
        frames, padded = item['valid_frames'], item['padded_frames']
        if uid not in audio:
            audio[uid] = (torch.randn(1, mels, padded), (torch.arange(padded) < frames)[None].long())
        features, mask = audio[uid]
        if features.shape[-1] != padded or int(mask.sum()) != frames:
            raise ValueError('sibling audio geometry differs')
        full, tail = divmod(frames, chunk)
        count = full * ((chunk + 7) // 8) + (tail + 7) // 8
        tokens = torch.ones(1, item['tokens'], dtype=torch.long)
        tokens[0, :count] = config['audio_token_id']
        tokens[0, -1] = config['decision_token_id']
        rows.append(dict(request_id=item['id'], policy_id='cpu-shape', positions=torch.tensor([[tokens.numel()-1]]),
                         inputs=dict(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                     input_features=features, input_features_mask=mask)))
    return rows


def benchmark(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    audit = json.loads(args.audit.read_bytes())
    entry = json.loads(args.worker.read_bytes())['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    model = json.loads(args.model.read_bytes())
    audio = model['audio_config']
    config = dict(pad_token_id=model['pad_token_id'], audio_chunk_size=audio['n_window']*2,
                  audio_infer_window=audio['n_window_infer'], policy_id='cpu-shape')
    encoding = entry['single_card']['encoding']
    config.update({key:encoding[key] for key in ('audio_token_id','decision_token_id')})
    summaries = defaultdict(list)
    discarded = defaultdict(int)
    for name, digest in audit['receipts'].items():
        f = args.audit.parent/'ops'/name
        if file_hash(f) != digest:
            raise ValueError('original receipt changed')
        for record in json.loads(f.read_bytes())['diagnostic']:
            if record['dataset'] != audit['dataset']:
                continue
            arm = record['arm']
            for batch in record['batches']:
                rows = make_rows(batch['neighbors'], config, audio['num_mel_bins'])
                packed, positions = collate_context_audio(rows, **config)
                text, markers = collate_card_text(rows, **config)
                if (set(text) != {'input_ids','position_ids','attention_mask'} or
                        any(not torch.equal(t, packed[k]) for k,t in text.items()) or
                        not torch.equal(markers, positions)):
                    raise ValueError('packed text or readout positions changed')
                discarded[arm] += sum(packed[k].nbytes for k in ('input_features','input_features_mask'))
                del packed, text
                funcs = [('full',collate_context_audio), ('text_only',collate_card_text)]
                times = defaultdict(list)
                for rnd in range(args.rounds):
                    for label, fn in funcs[::1 if rnd % 2 == 0 else -1]:
                        tick = perf_counter_ns()
                        outputs = fn(rows, **config)
                        times[label].append((perf_counter_ns()-tick)/1e6)
                        del outputs
                summaries[arm].append(times)
    if set(summaries) != set(audit['endpoints']):
        raise ValueError('missing endpoint')
    results = {}
    for arm, batches in summaries.items():
        expected, = {r['batches'] for r in audit['endpoints'][arm].values()}
        if len(batches) != expected:
            raise ValueError('incomplete batch coverage')
        results[arm] = dict(batches=expected, avoided_packed_audio_bytes=discarded[arm])
        for k in ('full','text_only'):
            values = [v for b in batches for v in b[k]]
            results[arm][k] = dict(p50_ms=percentile(values,.5), p95_ms=percentile(values,.95),
                                   mean_sum_ms=sum(values)/args.rounds)
    return dict(scope='CPU shape replay with synthetic float32 mel values, excluding I/O and model execution',
                host=platform.node(), torch_version=str(torch.__version__), threads=args.threads, rounds=args.rounds,
                model_config_sha256=file_hash(args.model), worker_config_sha256=file_hash(args.worker),
                geometry_audit_sha256=file_hash(args.audit), endpoints=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('audit', 'worker', 'model', 'output'):
        p.add_argument(key, type=Path)
    p.add_argument('--threads', type=int, required=True)
    p.add_argument('--rounds', type=int, required=True)
    args = p.parse_args()
    if args.threads < 1 or args.rounds < 2 or args.rounds % 2:
        p.error('positive thread count and even paired rounds required')
    commit_json(args.output, benchmark(args))
