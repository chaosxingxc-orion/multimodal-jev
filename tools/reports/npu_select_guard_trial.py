"""Prepare frozen factors locally, then fit a single preregistered round on Ascend."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from tools.reports.probe_select_choice_guard import RankingRepair, local_panel, prepare
from tools.reports.confirm_stage2_business_rewards import protected_fit
from tools.reports.extend_business_reward_pilot import reward
from tools.reports.pilot_stage2_business_rewards import load


def prepare_inputs(args):
    cfg = load(args.config)
    ext = load(Path(cfg['population']))
    pilot = load(Path(ext['pilot_config']))
    torch.set_num_threads(pilot['threads'])
    data,gold,ix,_,ids,groups,folds,_,proof = prepare(args,cfg,ext,pilot)
    packed = dict(prob=data[0].numpy(), x=data[1].numpy(), h=data[2].numpy(), gold=gold.numpy(),
                  ids=ids, groups=groups, folds=folds)
    for k,v in ix['train']['pairs'].items():
        packed['pair_'+k] = v.numpy()
    args.output.mkdir(parents=True,exist_ok=True)
    np.savez(args.output/'inputs.npz',**packed)
    manifest = dict(policies=proof, input_sha256=digest(args.output/'inputs.npz'), config_sha256=digest(args.config))
    (args.output/'manifest.json').write_text(json.dumps(manifest))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(args):
    import torch_npu
    dev = torch.device('npu:0')
    torch.npu.set_device(dev)
    torch.npu.matmul.allow_hf32 = False
    cfg = load(args.config)
    ext = load(Path(cfg['population']))
    manifest = load(args.input/'manifest.json')
    assert digest(args.input/'inputs.npz') == manifest['input_sha256']
    assert digest(args.config) == manifest['config_sha256']
    pilot,rev,credit,weights = [load(Path(ext[k])) for k in ('pilot_config','actor_config','credit_config','reward_config')]
    weights.update(select_member_share=ext['select_member_share'])
    torch.set_num_threads(pilot['threads'])
    with np.load(args.input/'inputs.npz',allow_pickle=False) as bundle:
        p,x,h,truth = [torch.from_numpy(bundle[k]) for k in ('prob','x','h','gold')]
        selected = torch.from_numpy(np.flatnonzero(bundle['folds']==args.round))
        panel = local_panel(selected,{k[5:]:torch.from_numpy(bundle[k]) for k in bundle.files if k.startswith('pair_')},len(truth))
    train = [p[selected],x[selected],h]
    # Four forward comparisons and two parameter-gradient comparisons against CPU on real inputs.
    parity = []
    for i in range(4):
        xx, hh = x[selected[i:i+4]], h
        init = torch.linspace(-.01,.01,xx.shape[1]*hh.shape[1]).reshape(xx.shape[1],hh.shape[1])
        def finite(device):
            param = init.to(device).requires_grad_()
            result = ((xx.to(device)@param)@hh.to(device).T + p[selected[i:i+4]].logit().to(device)).sigmoid()
            grad = torch.autograd.grad(result.sum(),param)[0] if i < 2 else None
            return result.detach().cpu(), None if grad is None else grad.cpu()
        cpu,gcpu = finite('cpu')
        npu,gnpu = finite(dev)
        assert torch.equal(cpu.argmax(1),npu.argmax(1))
        torch.testing.assert_close(cpu,npu,atol=1e-6,rtol=0)
        if gcpu is not None:
            torch.testing.assert_close(gcpu,gnpu,atol=5e-6,rtol=1e-4)
        parity.append([float((npu-cpu).abs().max()),None if gcpu is None else float((gnpu-gcpu).abs().max())])
    preds = {}
    history = {}
    start = time.monotonic()
    for arm in cfg['arms']:
        fix = RankingRepair(train[0],truth[selected],cfg['trigger_forgetting_rate'] if arm=='guard' else 0.)
        repair = arm in ('guard','repair')
        _,_,model,steps = protected_fit(train,truth[selected],panel,weights,pilot,rev,credit,
                                         'select' if arm=='select' else 'joint', {},
                                         reward_fn=fix.cost if repair else reward,
                                         choice_enabled=fix.enabled if repair else None,actor_device=dev)
        with torch.no_grad():
            model = model.to(dev)
            preds[arm] = model(p.logit().to(dev),x.to(dev),h.to(dev)).sigmoid().cpu().numpy()
        history[arm] = dict(additional_updates=len(steps),trace=fix.trajectory)
    torch.npu.synchronize()
    args.output.mkdir(parents=True,exist_ok=True)
    stem = 'round-'+str(args.round)
    np.savez(args.output/(stem+'.npz'),**preds)
    record = dict(round=args.round,device=torch.npu.get_device_name(dev),torch=str(torch.__version__),
                  torch_npu=str(torch_npu.__version__),seconds=time.monotonic()-start,
                  peak_allocated=int(torch.npu.max_memory_allocated(dev)),iterations=pilot['iterations'],
                  history=history,parity=parity,inputs=manifest['input_sha256'],sha256=digest(args.output/(stem+'.npz')))
    (args.output/(stem+'.json')).write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    subs=cli.add_subparsers(dest='mode',required=True)
    prep=subs.add_parser('prepare')
    for name in ('package','speech','annotation','speakers','cards','release','previous','config','output'):
        prep.add_argument(name,type=Path)
    trial=subs.add_parser('fit')
    for name in ('input','config','output'):
        trial.add_argument(name,type=Path)
    trial.add_argument('round',type=int)
    args=cli.parse_args()
    (prepare_inputs if args.mode=='prepare' else fit)(args)
