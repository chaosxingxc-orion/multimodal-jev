"""Bind directed sampler priors to audited source TRAIN blocks, excluding the reserved roster."""
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_file
from tools.reports.audit_card_scoring_benchmark import validate_block
from tools.reports.build_stage2_contract_select import load, pinned
from tools.reports.card_scoring_multihost import block_tasks


def prepare(score, view, support, stage1, output, sources):
    audit = load(score/'audit.json')
    full = pinned(score/'entry/full.json', audit['full_sha256'])
    spec = pinned(score/'entry/score.json', audit['score_sha256'])['macros']['NATIVE_SEAL_CONTAINER_CONFIG']
    manifest = load(view/'MANIFEST.json')
    hold = pinned(view/'calibration.json', manifest['files']['calibration.json'])
    rows = {r['id']:r for r in full['rows']}
    labels = full['labels']
    if (not audit['passed'] or not audit['container_exited'] or audit['policy_id'] != stage1
            or manifest['source_policy'] != stage1 or audit['labels'] != labels
            or set(support) != rows.keys()-{r['id'] for r in hold}):
        raise ValueError('incompatible source TRAIN and calibration partition')
    ids = sorted(support)
    index = {uid:i for i,uid in enumerate(ids)}
    probs = np.full((len(ids),len(labels)), np.nan, dtype=np.float32)
    for digest,path,lineage,keys,menu,width,settings in block_tasks(score,spec,full,audit):
        if file_hash(path) != digest:
            raise ValueError('TRAIN scoring block changed')
        for uid,p in zip(keys,validate_block((path,lineage,keys,menu,width,settings)),strict=True):
            if uid in index:
                probs[index[uid]] = p
    if not np.isfinite(probs).all() or any(rows[k]['intent'] != support[k]['positive'] or
            rows[k]['audio_sha256'] != support[k]['audio_sha256'] for k in ids):
        raise ValueError('invalid member, gold or prior')
    from tools.reports.build_card_tpo_targets import read_pin, jsonl, pinned as file_pin
    real = Path(sources['release']['path'])
    real_manifest = read_pin(dict(path=real/'MANIFEST.json',sha256=sources['release']['sha256']))
    meta = {row['id']:row for row in (*jsonl(file_pin(real,real_manifest,'learning.jsonl')),
                                      *read_pin(sources['synthetic']))}
    if any(not meta[k]['source_group'] or meta[k]['audio_sha256'] != rows[k]['audio_sha256']
           or meta[k]['intent'] != rows[k]['intent'] for k in ids):
        raise ValueError('source group binding differs')
    arrays = dict(ids=ids, labels=labels, probs=probs, groups=[meta[k]['source_group'] for k in ids])
    if not output.exists():
        commit_file(output, lambda f: np.savez(f,**arrays))
    else:
        with np.load(output,allow_pickle=False) as prior:
            if set(prior.files)!=set(arrays) or any(not np.array_equal(prior[k],v) for k,v in arrays.items()):
                raise ValueError('existing prior differs from source scores')
    return file_hash(output)
