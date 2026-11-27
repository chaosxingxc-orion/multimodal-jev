"""Compare Stage2 optimizer exposure on the pinned projected targets; CPU, no actor updates."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import torch

from multimodal_jev.baseline import file_hash
from multimodal_jev.card_tpo_schedule import check_batches, balanced_batches


def summary(batches, config, world):
    bins=defaultdict(list)
    for b in batches:
        bins[b['bucket']].append(b['real'])
    n=sum(map(sum,bins.values()))
    return [{ 'bucket':k, 'cap':world*config['buckets'][k]['batch_size_per_rank'],
              'rows':sum(v),'updates':len(v),'min_real':min(v),'max_real':max(v),
              'equal_update_mass_vs_recording_mass':len(v)/len(batches)/(sum(v)/n)}
            for k,v in sorted(bins.items())]


def audit(entry):
    load=lambda path: json.loads(path.read_bytes())
    m=load(entry/'targets/MANIFEST.json')
    t=load(entry/'finite.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']['training']
    p=load(entry/'optimizer-buckets.json')
    if (file_hash(entry/'optimizer-buckets.json')!=t['optimizer_sha'] or
        file_hash(entry/'targets/MANIFEST.json')!=p['target_sha'] or
        t['target_sha']!=p['target_sha'] or file_hash(entry/'targets/batches.json')!=m['files']['batches.json']):
        raise ValueError('frozen optimizer or targets differ')
    design=p['design']; world=p['world']; lengths=p['lengths'];epochs=p['epochs']
    projected=load(entry/'targets/batches.json')
    old=p['updates']
    check_batches(old,lengths,design,world,epochs)
    # Already have metadata for every admitted row. Looking at all lengths costs
    # no extra audio I/O. Use the smallest number of updates per length bucket,
    # splitting its recordings evenly, in their unchanged shuffled order.
    new=balanced_batches(projected,lengths,design,world,epochs)
    check_batches(new,lengths,design,world,epochs)
    return dict(parent_optimizer=t['optimizer_sha'],parent_targets=t['target_sha'],
        measured_before=summary(old,design,world),proposed_after=summary(new,design,world),
        updates_before=len(old),updates_after=len(new),same_population=True,npu_executed=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('entry',type=Path)
    torch.set_num_threads(1); print(json.dumps(audit(ap.parse_args().entry),indent=2))
