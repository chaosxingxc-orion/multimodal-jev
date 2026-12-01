import json
import shutil

import numpy as np
import pytest
import torch

from multimodal_jev import local_checkpoint

from multimodal_jev.baseline import file_hash
from tools.reports.business_confirmation_shards import collect


def test_uneven_interleaved_blocks_match_reference_and_reject_swapped_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(local_checkpoint, "check_paths", lambda _: None)
    root = tmp_path
    src = root/'remote'
    dest = root/'probe-0'
    src.mkdir()
    dest.mkdir()
    def dump(path, doc):
        path.write_text(json.dumps(doc))
    for name in ('run.json', 'source.tgz'):
        (root/name).write_bytes(b'frozen')
    dump(root/'panel.json', dict(hold_offset=1, source_policy='stage1'))
    scores = np.arange(22, dtype=np.float32).reshape(11, 2)/22
    np.savez(root/'panel.npz', baseline=np.vstack((scores[:1], scores)))
    bind = dict(arm='m', run=file_hash(root/'run.json'), source=file_hash(root/'source.tgz'),
                panel=file_hash(root/'panel.npz'), metadata=file_hash(root/'panel.json'))
    torch.save({'p':torch.ones(1)},src/'m_0.pt')
    weight=file_hash(src/'m_0.pt')
    dump(src/'m_0.json',dict(binding=bind,weights=weight,trace=[[1]]))
    for shard in range(4):
        dump(src/f'm_0-shard-{shard}.json',dict(binding=bind,weights=weight,shard=shard,
             parity={'initial':0.,'m_0':0.},parity_examples=[1,5],peak_bytes=100,device='test'))
    for start in range(0,len(scores),2):
        stem=f'm_0-confirm-{start+1}'
        np.save(src/(stem+'.npy'),scores[start:start+2])
        dump(src/(stem+'.json'),dict(binding=bind,weights=weight,start=start+1,
             stop=1+min(len(scores),start+2),sha256=file_hash(src/(stem+'.npy'))))
    cfg=dict(fold_tasks=[dict(arm='m',fold=0)],confirmation_shards=4,eval_block=2,projection_parity=1e-6)
    fetch=lambda path:shutil.copyfile(src/path.split('/')[-1],root/path)
    collect(cfg, root, 0, fetch)
    with np.load(dest/'predictions.npz') as predictions:
        np.testing.assert_array_equal(scores,predictions['m_0'])
    p=src/'m_0-shard-1.json'
    dump(p,dict(json.loads(p.read_bytes()),weights='other'))
    with pytest.raises(ValueError,match='checkpoint'):
        collect(cfg, root, 0, fetch)
