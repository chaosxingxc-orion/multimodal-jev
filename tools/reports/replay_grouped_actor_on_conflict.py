"""Release a forward-only actor replay only for a verified original mixed-batch conflict."""
import argparse
from pathlib import Path
import subprocess
import sys

from multimodal_jev import evaluation_blocks as blocks
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from tools.reports.finalize_context_infonce import wait_exact


def run(settings):
    cfg = blocks.read(settings)
    root = settings.parent
    source = Path(cfg['original'])
    wait_exact(blocks.read(source/'ops.started.json'), source/'ops/terminal.json')
    if blocks.read(source/'ops/terminal.json') != dict(exit_code=0, status='declared_stages_finished'):
        raise ValueError('original actor probe did not collect')
    mode = cfg['mode']
    conflict = False
    receipts = {}
    for job in cfg['jobs']:
        original = blocks.read(source/f'package/entry/{job}.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
        new = blocks.read(root/f'package/entry/{job}.json')['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
        if (new['devices'] != original['devices'] or new['devices'] != cfg['devices'] or len(new['devices']) != 2
                or new['single_card_probe'] != original['single_card_probe']
                or new['actor_probe'] != dict(original['actor_probe'], aligned_actor=True)
                or any(new[k] != original[k] for k in ('trained','binding','updates','parent_sha','endpoints'))):
            raise ValueError('conditional probe differs from its control')
        f = source/f'ops/{job}-collected.json'
        proof = blocks.read(f)
        receipts[job] = file_hash(f)
        if (proof['world_size'] != len(new['devices']) or proof['optimizer_steps'] != 0
                or len(proof['observations']) != new['actor_probe']['batches']):
            raise ValueError('invalid control coverage')
        for row in proof['observations']:
            s = row['parity'][mode]
            if (row['arm'] != original['actor_probe']['arm'] or not row['ids'] or row['execution_dtype'] != ['bfloat16']
                    or s['candidate_logit_differences'] or s['candidate_probability_differences']):
                raise ValueError('candidate already differs from singleton; diagnose before actor replay')
            conflict |= bool(s['actor_mixed_logit_differences'] or s['actor_mixed_probability_differences'])
    if not conflict:
        return dict(status='not_needed', receipts=receipts)
    subprocess.run([sys.executable, '-B','-m','tools.reports.native_seal_operations',
        '--config','configs/portable/operations/native-seal-operations.json','--local',
        str(root/'package/operations-local.json')],check=True)
    if blocks.read(root/'ops/terminal.json') != dict(exit_code=0, status='declared_stages_finished'):
        raise ValueError('grouped actor replay did not finish')
    outcomes = {}
    for job in cfg['jobs']:
        f = root/f'ops/{job}-collected.json'
        new, old = blocks.read(f), blocks.read(source/f'ops/{job}-collected.json')
        records = new['observations']
        if (new['world_size'] != old['world_size'] or new['optimizer_steps'] != 0
                or any({k:v for k,v in r.items() if k != 'aligned_actor'} != o
                       for r,o in zip(records,old['observations'],strict=True))):
            raise ValueError('independent control changed under replay')
        fields = ('logit_differences','probability_differences','singleton_logit_differences','singleton_probability_differences')
        outcomes[job] = dict(receipt=file_hash(f), pairs=sum(len(r['ids']) for r in records),
                             **{k:sum(r['aligned_actor'][mode][k] for r in records) for k in fields})
    return dict(status='collected', mode=mode, receipts=receipts, outcomes=outcomes,
                passed=all(not any(v[k] for k in fields) for v in outcomes.values()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('settings',type=Path)
    c = p.parse_args()
    try:
        receipt = run(c.settings)
    except Exception as exc:
        commit_json(c.settings.parent/'conditional-terminal.json', dict(status='failed', error=str(exc)))
        raise
    commit_json(c.settings.parent/'conditional-terminal.json',receipt)
    raise SystemExit(0 if receipt.get('passed',True) else 1)
