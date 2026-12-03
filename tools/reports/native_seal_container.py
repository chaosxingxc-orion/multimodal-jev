"""Run a fixed stage on an isolated native evaluation container."""
import argparse
import json
import os
from pathlib import Path
import sys

from multimodal_jev.baseline import file_hash
from multimodal_jev.local_config import load_config
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.source_snapshot import verify
from tools.reports.prepare_native_seal_cache import run as cache_run
from tools.reports.run_native_seal_endpoint import run as endpoint_run


def endpoint_config(c):
    endpoint = dict(c['endpoint'])
    for key, path in c.get('evidence', {}).items():
        endpoint[key] = dict(path=path, sha256=file_hash(path))
    return endpoint


def run_services(c, args):
    from context_process_supervisor import supervise_services
    specs = []
    def env(name, ordinal):
        path = Path(os.environ['TMPDIR'])/name
        path.mkdir()
        result = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=ordinal)
        for key in ('TMPDIR','HF_HOME','XDG_CACHE_HOME','TORCHINDUCTOR_CACHE_DIR',
                    'TRITON_CACHE_DIR','ASCEND_WORK_PATH','ASCEND_CACHE_PATH','VLLM_RPC_BASE_PATH'):
            result[key] = str(path)
        return result

    for service in c['services']:
        config = json.loads(Path(service['config']).read_text())
        output = Path(service['output'])
        exchange = config['exchange']
        Path(exchange).mkdir(parents=True)
        specs.append(dict(name=service['name'], ready_path=output/'ready.json',
                          socket_path=Path(config['socket_path']),
                          env=env(service['name'],config['policy']['process_device_scope']['visible_ordinal']),
                          command=[sys.executable, '-B','-m','tools.reports.context_replica_runtime',
                                   '--config',service['config'],'--output',str(output)]))
    result = supervise_services(services=specs,
        actor_command=[sys.executable,'-B','-m','tools.reports.native_seal_container',
                       '--config',args.config,'--local',args.local,'--client'],
        actor_env=env('client',''),output=c['supervision'])
    if not result['passed']:
        raise ValueError('exact inference service/client lifecycle failed')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--local', required=True)
    p.add_argument('--client', action='store_true')
    a = p.parse_args()
    c, provenance = load_config(a.config, a.local)
    source = c['source']
    verify(source['root'], manifest_sha256=source['sha256'], io_workers=c['io_workers'])
    if c['phase'] == 'card_stage1':
        from tools.reports.card_stage1_window import run
        print(json.dumps(run(c)))
        return
    if c['phase'] == 'projected_audio':
        from tools.jev.build_projected_audio import run
        result = run(c['projection'], Path(c['output']))
        commit_json(Path(c['output'])/'receipt.json', result)
        print(json.dumps(result))
        return
    if c['phase'] == 'dynamic_menu_training':
        import subprocess

        cluster_rank = int(os.environ['JEV_STAGE1_NODE_RANK'])
        address, port = os.environ['JEV_STAGE1_RENDEZVOUS'].rsplit(':', 1)
        input_root = Path(c['inputs'])
        work = Path(c['work'])
        for name, digest in c['pins'].items():
            path = input_root/name
            if file_hash(path) != digest:
                raise ValueError('Stage2 training input changed: ' + name)
        from tools.reports.dynamic_menu_worker import train
        args = [sys.executable, '-m', 'torch.distributed.run',
                f"--nnodes={c['nodes']}", f'--node-rank={cluster_rank}',
                f'--master-addr={address}', f'--master-port={port}',
                f"--nproc-per-node={c['devices_per_node']}", '--module',
                train.__module__, c['arm'], '--inputs', str(input_root), '--work', str(work)]
        if c['finite']:
            args.append('--finite')
        subprocess.run(args, check=True)
        return
    if c['phase'] == 'card_scoring_benchmark':
        from tools.reports.card_scoring_benchmark import run
        result = run(c)
    elif c['phase'] == 'card_speech_embeddings':
        from tools.reports.card_speech_embeddings import run
        result = run(c)
        result = {k: v for k, v in result.items() if k != 'ids'}
    elif c['phase'] == 'model_provider_probe':
        from tools.reports.probe_audio_model_provider import run
        result = run(c['probe'])
        if not result['passed']:
            print(json.dumps(result))
            raise SystemExit(1)
    elif c['phase'] in {'tpo_eval_block_plan', 'tpo_eval_block_worker', 'tpo_eval_block_parity'}:
        from tools.reports import tpo_evaluation_blocks
        from tools.reports.card_evaluation_replicas import run as run_card_replicas
        handler = {
            'tpo_eval_block_plan': tpo_evaluation_blocks.build,
            'tpo_eval_block_worker': run_card_replicas,
            'tpo_eval_block_parity': tpo_evaluation_blocks.parity,
        }[c['phase']]
        result = handler(c)
    elif c['phase'] == 'tpo_curve_score':
        from tools.reports.score_tpo_curve import run
        result = run(c)
    elif c['phase'] == 'initialize_jev_policy':
        from tools.reports.initialize_context_stage1_policy import run
        output = Path(c['output'])
        try:
            result = run(c['initialize'], output)
            commit_json(output/'result.json', result)
        except Exception as exc:
            commit_json(output/'terminal.json', dict(exit_code=1, error=repr(exc)))
            raise
        commit_json(output/'terminal.json', dict(exit_code=0))
    elif c['phase'] in ('encode_train', 'verify_train'):
        from tools.jev.prepare_context_learning_cache import run
        cache = c['cache']
        output = Path(cache['output'])
        verify_train = c['phase'] == 'verify_train'
        if not verify_train:
            output.mkdir(parents=True, exist_ok=False)
        result = run(cache, output, verify=verify_train)
        if verify_train:
            commit_json(output/'VERIFIED.json', result)
    elif c['phase'] == 'tpo_score':
        from tools.reports.evaluate_tpo_endpoints import collect
        result = collect(c)
    elif c['phase'] == 'tpo_eval':
        from tools.reports.evaluate_tpo_endpoints import run
        result = run(c)
    elif c['phase'] == 'joint_tpo':
        from tools.reports.joint_tpo_window import run
        result = run(c)
    elif c['phase'] == 'card_tpo_parity':
        from tools.reports.card_tpo_batches import check_inference
        result = check_inference(c)
    elif c['phase'] == 'tpo_train':
        from tools.reports.tpo_training_window import run
        result = run(c)
    elif c['phase'] in ('publish_eval_cache', 'preflight_eval_cache'):
        from multimodal_jev.cached_context_preparation import processor_cache_identity
        from tools.reports.native_evaluation_cache import materialize, preflight
        cache = c['cache']
        if processor_cache_identity(cache['processor']['policy']) != cache['processor']['sha256']:
            raise ValueError('evaluation processor differs from the sealed cache identity')
        if c['phase'] == 'publish_eval_cache':
            result = materialize(cache, provenance, run=cache_run, io_workers=c['io_workers'])
        else:
            result = preflight(cache, io_workers=c['io_workers'])
    elif c['phase'] in ('encode', 'verify'):
        cache = c['cache']
        result = cache_run(cache, provenance, verify=c['phase']=='verify')
        if c['phase']=='verify':
            commit_json(Path(cache['output'])/'VERIFIED.json', result)
    elif c.get('services') and not a.client:
        result = run_services(c, a)
    else:
        result = endpoint_run(endpoint_config(c), provenance, c['phase'])
    if c['phase'] in ('publish_eval_cache', 'preflight_eval_cache'):
        commit_json(Path(c['result_path']), dict(result, cache_root=c['cache']['output']))
    print(json.dumps({k: v for k,v in result.items() if k!='records'}))


if __name__=='__main__':
    main()
