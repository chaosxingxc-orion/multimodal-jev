from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.reports import audit_card_training_endpoint as auditor
from tools.reports import pooled_stage1
from tools.reports.experiment_package import check_runtime_image


def test_completed_multihost_collect_recovers_only_the_verified_prefix(tmp_path, monkeypatch):
    from multimodal_jev import local_checkpoint
    monkeypatch.setattr(local_checkpoint, "check_paths", lambda _: None)  # test fixture may be tmpfs

    def put(p, value):
        p.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(value).encode()
        p.write_bytes(raw)
        return sha256(raw).hexdigest()

    root = tmp_path/'remote'
    entry = tmp_path/'package/entry'
    pins = {n: put(entry/n, []) for n in ('synthetic.json', 'native-lengths.json')}
    card = put(root/'entry/cards', [])
    ac = put(root/'entry/acoustics', {})
    contract = {'base_id': 'base'}
    put(root/'entry/source/MANIFEST.json', dict(policy_id='src', contract=contract))
    end = put(root/'policy/MANIFEST.json', {'policy_id': 'end'})
    cfg = dict(base_id='base', source_policy_id='src', source_contract=contract, start_update=0,
               single_card=dict(path='/jev-entry/cards', sha256=card),
               layout_cache=dict(path='/jev-entry/acoustics', sha256=ac),
               source_policy='/jev-entry/source', stop_update=2)
    cfg_sha = put(root/'formal/config.json', cfg)
    nodes = []
    for i in range(2):
        op = tmp_path/f'node-{i}'
        d = dict(host=f'host-{i}', remote_root=str(root), operations=str(op))
        nodes.append(dict(node=str(i), ranks=[i], deployment=d))
        put(op/'formal-launch.json', dict(d, container_id=str(i), argv=[]))
        put(op/'formal-inspect.json', {'Id': str(i)})
        put(op/'formal-admission.json', dict(entry_pins=pins))
        put(op/'formal-collected.json', dict(updates=2, epoch_end_updates=[2], replicated_ranks=[i],
                                             config_sha256=cfg_sha))
        put(op/'formal-wait.json', dict(exit_code=i))
    monkeypatch.setattr(auditor, 'remote', lambda host, cmd, path: SimpleNamespace(stdout=Path(path).read_bytes()))
    monkeypatch.setattr(auditor, 'inspect', lambda h: dict(Id=h['container_id'], State=dict(
        Status='exited', Running=False, Pid=0, ExitCode=0)))
    monkeypatch.setattr(auditor, 'verify_memory', lambda *args: None)
    monkeypatch.setattr(auditor, 'endpoint', lambda *args: dict(policy=str(root/'policy'), manifest_sha256=end))
    out = tmp_path/'endpoint'
    c = dict(output=str(out), operations=nodes[0]['deployment']['operations'], replicated_nodes=nodes,
             package=str(entry.parent), updates=2, hash_timeout_seconds=2)
    with pytest.raises(ValueError, match='common endpoint'):
        auditor.audit(c)
    assert not out.exists()
    put(out/'training.json', cfg)
    put(tmp_path/'node-1/formal-wait.json', dict(exit_code=0))
    auditor.audit(c)
    assert json.loads((out/'receipt.json').read_text())['ranks'] == 2
    inputs = json.loads((out/'inputs.json').read_text())
    assert all(Path(inputs[k]['path']).is_file() for k in ('training', 'cards', 'acoustics'))
    assert (Path(inputs['policy'])/'MANIFEST.json').exists()


def test_formal_handle_never_relaunches(tmp_path, monkeypatch):
    (tmp_path/'pool.json').write_text('[]')
    (tmp_path/'formal-launch.json').touch()
    nodes = [dict(node='test', deployment=dict(operations=str(tmp_path)))]
    monkeypatch.setattr(pooled_stage1, 'audit_plan', lambda _: nodes)
    from tools.reports import native_seal_operations
    monkeypatch.setattr(native_seal_operations, 'run_pool', lambda *a, **k: pytest.fail('relaunch'))
    with pytest.raises(ValueError, match='do not redispatch'):
        pooled_stage1.execute(dict(output=str(tmp_path)))
    (tmp_path/'training-finished.json').write_text(json.dumps(dict(passed=True, nodes=['test'])))
    seen = []
    monkeypatch.setattr(pooled_stage1, 'collect_endpoint', lambda c, n: seen.append(n))
    pooled_stage1.execute(dict(output=str(tmp_path)))
    assert seen == [nodes]


def test_fixed_image_rejects_node_and_stage_drift():
    a, b = ['sha256:'+x*64 for x in 'ab']
    cfg = dict(deployment=dict(image=a), node_bindings={'node': {}})
    plan = dict(nodes=[dict(node='node')])
    assert check_runtime_image(cfg, plan, None) == a
    with pytest.raises(ValueError):
        check_runtime_image(cfg, plan, b)
    cfg['node_bindings']['node']['image'] = b
    with pytest.raises(ValueError):
        check_runtime_image(cfg, plan, a)
