"""Recompute NPU trial business decisions against saved CPU predictions."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.reports.npu_select_guard_trial import digest
from tools.reports.probe_select_choice_guard import bootstrap


def check(config, directory, cpu_report, output):
    cfg = json.loads(config.read_bytes())
    cpu = json.loads(cpu_report.read_bytes())
    assert cpu['config_sha256'] == digest(config) and cpu['prediction_sha256'] == digest(directory/'predictions.npz')
    report = dict(cpu_sha256=cpu['prediction_sha256'],protocol_sha256=digest(config),rounds=[])
    maximum = 0.
    with np.load(directory/'predictions.npz',allow_pickle=False) as ref:
        truth, base, ci, cal = (ref[k] for k in ('gold','baseline','confirm','calibrate'))
        ids = np.arange(base.shape[1])
        keep = base[ci].argmax(1) == truth[ci]
        winners = {k:[] for k in cfg['arms']}
        winners['baseline'] = [base[ci].argmax(1)]
        for r in range(cfg['rounds']):
            path = directory/'output'/f'round-{r}.npz'
            meta = json.loads(path.with_suffix('.json').read_bytes())
            assert digest(path)==meta['sha256'] and int(meta['peak_allocated'])>0
            assert meta['inputs']==digest(directory/'npu-input'/'inputs.npz')
            res = dict(round=r,train_n=cpu['rounds'][r]['n'],device=meta['device'],seconds=meta['seconds'],
                       peak_bytes=meta['peak_allocated'],source_sha256=meta['sha256'],arms={})
            with np.load(path,allow_pickle=False) as raw:
                for arm in cfg['arms']:
                    p = raw[arm]
                    c = cpu['rounds'][r]['arms'][arm]
                    err = float(np.max(abs(p-ref[f'{arm}_{r}'])))
                    maximum = max(maximum,err)
                    assert err<=1e-6
                    assert c['additional_updates']==meta['history'][arm]['additional_updates']
                    if arm in ('guard','repair'):
                        assert meta['history'][arm]['trace']==c['training_trace']
                    neg = np.sort(p[cal][ids != truth[cal,None]].astype('d'))[::-1]
                    t = np.nextafter(neg[int(len(neg)*cfg['negative_card_false_accept_budget'])],np.inf)
                    row = dict(threshold=float(t),additional_updates=c['additional_updates'],max_abs=err)
                    winners[arm].append(p[ci].argmax(1))
                    for phase in ('confirm','historical'):
                        panel = ref[phase]
                        y = truth[panel]
                        preds = p[panel].argmax(1)
                        baseline_ok = base[panel].argmax(1)==y
                        good = preds == y
                        f1 = np.mean([2*((y==j)&good).sum()/((y==j).sum()+(preds==j).sum()) for j in np.unique(y)])
                        accepted = p[panel].astype('d') >= t
                        tp = int((accepted & (ids==y[:,None])).sum())
                        fp = int(accepted.sum()-tp)
                        stats = dict(n=len(panel),correct=int(good.sum()),f1=float(f1),
                                     lost=int((baseline_ok & ~good).sum()),fixed=int((~baseline_ok & good).sum()),
                                     base_correct=int(baseline_ok.sum()),tp=tp,fp=fp,negatives=len(panel)*(len(ids)-1))
                        target = c[phase]
                        assert np.array_equal(preds,ref[f'{arm}_{r}'][panel].argmax(1))
                        assert abs(f1-target['f1'])<1e-12 and stats['lost']==target['transitions']['total']['lost']
                        assert stats['fixed']==target['transitions']['total']['fixed']
                        cp = ref[f'{arm}_{r}'][panel].astype('d')
                        cpu_threshold = c['calibration']['threshold']
                        cpu_accept = cp >= cpu_threshold
                        mismatch = accepted != cpu_accept
                        assert np.all(abs(cp[mismatch]-cpu_threshold) <= err + abs(t-cpu_threshold) + 1e-12)
                        assert int((cpu_accept & (ids==y[:,None])).sum())==target['true_accepts']
                        assert int((cpu_accept & (ids!=y[:,None])).sum())==target['false_accepts']
                        stats['cpu_harness_differences']=int(mismatch.sum())
                        cells = {}
                        for cell, arr in target['cells'].items():
                            i,j,k = ref[phase+'_'+cell].T
                            correct_a = (p[i,k].astype('d')>=t)==(truth[i]==k)
                            correct_b = (p[j,k].astype('d')>=t)==(truth[j]==k)
                            cells[cell]=[int((correct_a&correct_b).sum()),len(i)]
                            assert len(i)==arr['n']
                            pos = ref[f'{arm}_{r}']
                            cpu_both = ((pos[i,k].astype('d')>=cpu_threshold)==(truth[i]==k)) & ((pos[j,k].astype('d')>=cpu_threshold)==(truth[j]==k))
                            assert int(cpu_both.sum())==arr['both_correct']
                        row[phase]=dict(**stats,cells=cells,by_initial_gap=target['transitions']['by_gap'],
                                        by_label=target['transitions']['by_label'])
                    res['arms'][arm]=row
            report['rounds'].append(res)
        report['forgetting_delta_vs_select']=bootstrap(winners,truth[ci],ref['group'][ci],cfg)
        assert report['forgetting_delta_vs_select']==cpu['forgetting_delta_vs_select']
        report['initially_correct']=int(keep.sum())
        # All rounds score the same recordings. Bootstrap groups once per draw across all arms.
        rng=np.random.default_rng(cfg['seed'])
        names,grp=np.unique(ref['group'][ci],return_inverse=True)
        k=base.shape[1]
        confusions=[]
        for arm in ('select','choice','repair','guard'):
            rounds=[]
            for win in winners[arm]:
                y=truth[ci]; match=win==y
                hist=np.zeros((len(names),3,k),dtype=np.int32)
                for col,cl,group in [(0,y,grp),(1,win,grp),(2,y[match],grp[match])]:
                    np.add.at(hist[:,col,:],(group,cl),1)
                rounds.append(hist)
            confusions.append(rounds)
        matrices=np.array(confusions).transpose(2,0,1,3,4).reshape(len(names),-1).astype('f')
        vals=[]
        for block in np.array_split(np.arange(cfg['interval_draws']),max(1,cfg['interval_draws']//100)):
            multiplicities=np.array([np.bincount(rng.integers(len(names),size=len(names)),minlength=len(names)) for _ in block],dtype='f')
            counts=(multiplicities@matrices).reshape(len(block),4,cfg['rounds'],3,k)
            sup,returned,tp=(counts[:,:,:,j,:] for j in range(3))
            f1=(np.where(sup>0,2*tp/np.maximum(1,sup+returned),0).sum(-1)/(sup>0).sum(-1)).mean(-1)
            vals.extend(f1[:,1:]-f1[:,:1])
        report['paired_f1_delta_ci95']={arm:list(bounds) for arm,bounds in
            zip(('choice','repair','guard'),np.quantile(vals,[.025,.975],axis=0).T,strict=True)}
    report['max_probability_difference']=maximum
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ('config','directory','cpu_report','output'):
        cli.add_argument(name,type=Path)
    check(**vars(cli.parse_args()))
