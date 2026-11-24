"""Aggregate bounded operator traces without double-counting nested NPU events."""
import argparse
from collections import defaultdict
import math
from pathlib import Path

from multimodal_jev import evaluation_blocks as blocks
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json


def summarize(root):
    ops = root/'ops'
    spec = blocks.read(root/'package/entry/block-plan.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    probe = spec['single_card_probe']
    if blocks.read(ops/'terminal.json') != dict(exit_code=0,status='declared_stages_finished'):
        raise ValueError('operator replay did not finish')
    digest = blocks.read(ops/'block-plan-collected.json')['plan_sha256']
    expected = set(probe['trace_blocks'])
    receipts, aggregate = {}, {}
    for path in sorted(ops.glob('block-worker-*-collected.json')):
        row = blocks.read(path)
        if row['plan_sha256'] != digest or row['labels_used'] is not False or row['npu_executed'] is not True:
            raise ValueError('invalid worker receipt')
        receipts[path.name] = file_hash(path)
        for record in row['diagnostic']:
            expected.remove(record['block'])
            if len(record['batches']) != probe['batches_per_block']:
                raise ValueError('incomplete registered batches')
            group = aggregate.setdefault(record['arm'],{})
            for batch in record['batches']:
                trace = batch['operators']
                if trace['pairs'] != len(batch['neighbors']) or set(trace['modes']) != set(probe['operator_probe']):
                    raise ValueError('operator replay differs from the registered inputs')
                for mode, profile in trace['modes'].items():
                    sums=group.setdefault(mode,dict(pairs=0, batches=0, input_ready_seconds=0.,
                        wall_ms=0., host_submit_ms=0., logit_differences=0, probability_differences=0,
                        locations=defaultdict(lambda:dict(calls=0,stream_ms=0.,host_ms=0.))))
                    sums['pairs'] += trace['pairs']
                    sums['batches'] += 1
                    sums['input_ready_seconds'] += batch['input_ready_seconds']
                    sums['wall_ms'] += profile['instrumented_host_visible_ms']
                    sums['host_submit_ms'] += profile['host_submit_ms']
                    for field in ('logit_differences','probability_differences'):
                        sums[field] += profile[field]
                    for name, loc in profile['locations'].items():
                        # Keep audio.encoder and attention parent spans distinct from
                        # their children. Only disjoint layers of the same type sum.
                        parts=name.split('.')
                        if len(parts)>=3 and parts[1]=='layer' and parts[2].isdecimal():
                            name='.'.join(parts[:2]+['all']+parts[3:])
                        count=sums['locations'][name]
                        if loc['calls'] < 1 or any(not math.isfinite(loc[k]) or loc[k]<0 for k in ('stream_ms','host_ms')):
                            raise ValueError('invalid operator events')
                        for k in count:
                            count[k] += loc[k]
    if expected or not receipts:
        raise ValueError('missing operator reports')
    return dict(scope='instrumented host and device-stream intervals; nested locations overlap',
                plan_sha256=digest, receipts=receipts, endpoints=aggregate)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--wait-for-driver', action='store_true')
    args=p.parse_args()
    if args.wait_for_driver:
        from tools.reports.finalize_context_infonce import wait_exact
        wait_exact(blocks.read(args.root/'ops.started.json'), args.root/'ops/terminal.json')
    commit_json(args.output,summarize(args.root))
