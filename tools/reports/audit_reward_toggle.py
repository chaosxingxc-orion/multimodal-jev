"""Compare matched probed endpoints by changing one registered reward switch."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np

from multimodal_jev.baseline import file_hash
from multimodal_jev.equal_coverage import evaluate


def toggle_contrasts(options, factor, predictions, gold, ids, groups, statistics):
    """Matched endpoints differing only by one registered switch; no retraining."""
    if set(options) != set(predictions):
        raise ValueError('incomplete matched endpoint population')
    out = {}
    for left, switches in options.items():
        enabled = copy.deepcopy(switches)
        node = enabled
        keys = factor.split('.')
        for key in keys[:-1]:
            node = node[key]
        value = node[keys[-1]]
        if value is True:
            continue
        if value is not False:
            raise ValueError('expected boolean switch')
        node[keys[-1]] = True
        right, = [name for name, other in options.items() if other == enabled]
        a,b = (np.asarray(predictions[key],dtype=float) for key in (left,right))
        scores = np.stack([v.max(1) for v in (a,b)])
        errors = np.stack([v.argmax(1) != gold for v in (a,b)])
        v = evaluate(ids, groups, scores, errors, **statistics)
        ref, fixed, cand = v['errors']
        # For each regression compare the SAME newly winning rival at both endpoints.
        index = np.flatnonzero(~errors[0] & errors[1])
        rival = b[index].argmax(1)
        truth = gold[index]
        dg = b[index,truth] - a[index,truth]
        dr = b[index,rival] - a[index,rival]
        tie = b[index,truth] == b[index,rival]
        out[left+'->'+right] = dict(regressions={
                    'gold_down_rival_not_up':int(((dg<0)&(dr<=0)).sum()),
                    'rival_up_gold_not_down':int(((dr>0)&(dg>=0)).sum()),
                    'gold_down_rival_up':int(((dg<0)&(dr>0)).sum()),
                    'neither':int(((dg>=0)&(dr<=0)).sum()),'final_gold_tied_winner':int(tie.sum())},
                    population=len(gold), accepted=v['accepted'],
                    correct=[int((~e).sum()) for e in errors], repaired=int((errors[0]&~errors[1]).sum()),
                    lost=int((~errors[0]&errors[1]).sum()), errors=[ref,cand], answer_delta=fixed-ref,
                    membership_delta=cand-fixed, risk=v['differences'], groups=v['groups'])
    if not out or 2*len(out) != len(options):
        raise ValueError('unpaired experimental switch')
    return out


def source_contrasts(root, receipt, factors):
    read = lambda path: json.loads(path.read_bytes())
    proof, audit, run = read(receipt)['result'], read(root/'audit.json'), read(root/'run.json')
    if (proof['status'] != 'audited' or audit['audited'] is not True
            or {'file':'audit.json','sha256':file_hash(root/'audit.json')} not in proof['evidence']
            or audit['predictions'] != file_hash(root/'predictions.npz')
            or file_hash(root/'panel.json') != run['panel_sha'] or file_hash(root/'panel.npz') != run['arrays_sha']):
        raise ValueError('unverified source screen')
    fold, = run['rounds']
    h = read(root/'panel.json')['hold_offset']
    with np.load(root/'panel.npz', allow_pickle=False) as f, np.load(root/'predictions.npz', allow_pickle=False) as pred:
        ids, groups, y = (f[k][h:] for k in ('ids','groups','gold'))
        if (not np.array_equal(pred['baseline'],f['baseline'][h:]) or
                set(pred.files) != {'baseline',*(f'{arm}_{fold}' for arm in run['arms'])}):
            raise ValueError('reference or candidate collection differs')
        scores = {arm:pred[f'{arm}_{fold}'] for arm in run['arms']}
        for arm,p in scores.items():
            if (p.shape != pred['baseline'].shape or not np.isfinite(p).all() or ((p<0)|(p>1)).any()
                    or int((p.argmax(1)==y).sum()) != audit['results'][arm][0]['correct']):
                raise ValueError('incomplete or inconsistent candidate')
        return dict(audit_sha256=file_hash(root/'audit.json'),predictions=audit['predictions'],fold=fold,
                    contrasts={key:toggle_contrasts(run['arms'],key,scores,y,ids,groups,run['statistics'])
                               for key in factors})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('receipt', type=Path)
    parser.add_argument('factors', nargs='+')
    args = parser.parse_args()
    print(json.dumps(source_contrasts(**vars(args)), indent=2, allow_nan=False))
