"""Recompute the common shift only on control rows; apply it frozen to the blind rows."""
from pathlib import Path

import torch
from multimodal_jev.baseline import file_hash
from multimodal_jev.local_checkpoint import commit_json
from multimodal_jev.context_tpo_membership import losses
from multimodal_jev.frozen_probability import reference_logits, transform
from tools.reports.build_membership_tpo import checked, read
from tools.reports.membership_control import inputs,select
from tools.reports.membership_readout import decide


def compare(z0,z1,u,y,w,hard,spec,shift):
    w=w/w.sum(); index=torch.arange(len(w))
    def stats(z):
        m,b=losses(z,u,spec)
        q=transform(z,spec['scale']).sigmoid()
        other=torch.ones_like(z,dtype=torch.bool);other[index,y]=False
        gap=z[index,y]-z.masked_fill(~other,-torch.inf).amax(-1)
        a=lambda v:float(w@v.double())
        return dict(loss=a(m+spec['competition_weight']*b),member=a(m),competition=a(b),
                    positive_brier=a((1-q[index,y]).square()),negative_brier=a(q[other].reshape(len(y),-1).square().mean(-1)),
                    top1=a(z.argmax(-1)==y),hard_logit_gap=float(gap[hard].mean()))
    cx=z0-z0.mean(1,keepdim=True); den=cx.square().sum(1)
    if (den<=0).any(): raise ValueError('unidentified scale')
    slope=(cx*(z1-z1.mean(1,keepdim=True))).sum(1)/den
    if (slope<=0).any(): raise ValueError('affine rank control not monotone')
    def rank(z):
        g=z[index,y,None]
        return 1+(z>g).sum(1)+((z==g)&(torch.arange(z.shape[1])[None,:]<y[:,None])).sum(1)
    parent,endpoint,corrected=stats(z0),stats(z1),stats(z1-shift)
    r0,r1=rank(z0),rank(z1)
    if not torch.equal(r1,rank(z1-shift)): raise ValueError('a constant shift changed ranks')
    affine=stats(z1.mean(1,keepdim=True)+slope[:,None]*cx)
    return dict(parent=parent,endpoint=endpoint,corrected=corrected,rows=len(y),hard_rows=int(hard.sum()),
        hard_ranks_better=int((r1[hard]<r0[hard]).sum()),hard_ranks_worse=int((r1[hard]>r0[hard]).sum()),
        hard_ranks_equal=int((r1[hard]==r0[hard]).sum()),ess=float(1/w.square().sum()),
        hard_gap_beyond_positive_affine=endpoint['hard_logit_gap']-affine['hard_logit_gap'],
        fixes=int(((z0.argmax(1)!=y)&(z1.argmax(1)==y)).sum()),regressions=int(((z1.argmax(1)!=y)&(z0.argmax(1)==y)).sum()),
        all_logits_moved_down=int((z1<z0).sum()),pairs=z0.numel(),common_shift=float(w@(z1-z0).mean(1)))


def collect(c):
    torch.set_num_threads(c['cpu_threads'])
    proof,base,m,rows,plans=inputs(c);pkg=Path(c['output']);ops=pkg/'ops';entry=pkg/'entry'
    book=read(pkg/'plan.json')
    checked(pkg/'operations-local.json',book['config_sha'])
    panel=read(checked(entry/'panels.json',book['panels_sha']))
    if select(rows,plans,c['sizes'],c['seed'])!=panel:raise ValueError('panel or weights changed')
    if read(ops/'terminal.json')!={'exit_code':0,'status':'declared_stages_finished'}:raise ValueError('incomplete inference')
    ids=[v['id'] for vs in panel.values() for v in vs]; rec={};pins={};parity=[]
    for i,dev in enumerate(c['devices']):
        role=f'read-{i}'; launch=read(ops/(role+'-launch.json')); obs=read(ops/(role+'-inspect.json'))
        src=ops/(role+'-collected.json');r=read(src)
        if (obs['Id']!=launch['container_id'] or (obs['State']['Status'],obs['State']['ExitCode'])!=('exited',0)
                or r['endpoint']!=proof['endpoint'] or r['device']!=dev or r['source']!=file_hash(entry/'source/FILES.json')
                or r['anchors']!=proof['binding']['world_size'] or max(r['raw_error'],r['calibrated_error'])>c['max_error']
                or [v['id'] for v in r['records']]!=ids[i::len(c['devices'])]):
            raise ValueError('invalid shard, endpoint or parity')
        pins[role]=file_hash(src);rec.update((v['id'],v['z']) for v in r['records'])
        parity.append([r['raw_error'],r['calibrated_error']])
    data=base/'targets';spec=m['membership_objective']
    load=lambda f:torch.load(checked(data/f,m['files'][f]),weights_only=True,map_location='cpu')
    ref=load('reference.pt');target,=load('targets.pt')
    def tensors(vs):
        keys=[v['id'] for v in vs];ix=[rows[k]['index'] for k in keys]
        z0=reference_logits(ref[ix],spec['scale']);z1=torch.tensor([rec[k] for k in keys],dtype=torch.float64)
        if z0.shape!=z1.shape or not torch.isfinite(z1).all(): raise ValueError('invalid paired target geometry')
        return (z0,z1,target[ix],torch.tensor([rows[k]['gold'] for k in keys]),torch.tensor([v['weight'] for v in vs],dtype=torch.float64),
                torch.tensor([rows[k]['stratum']=='rank_error' for k in keys]))
    a=tensors(panel['control']);shift=float((a[4]/a[4].sum())@(a[1]-a[0]).mean(1))
    b=compare(*tensors(panel['blind']),spec,shift)
    gate=decide(b['parent'],b['corrected'],c['tolerance'])
    gate['checks']['hard_gap_beyond_affine_improves']=b['hard_gap_beyond_positive_affine']>0
    gate['checks']['more_hard_ranks_gain_than_lose']=b['hard_ranks_better']>b['hard_ranks_worse']
    gate['passed']=all(gate['checks'].values())
    commit_json(pkg/'review.json',dict(scope='source TRAIN; read-only endpoint, one fixed offset applied offline',
        audited=True,endpoint=proof['endpoint'],parent=m['source_policy'],trainable_updates=0,shards=pins,
        numerical_parity=parity,panels_sha=book['panels_sha'],raw_logit_drift_estimated_on_control=shift,
        control_rows=len(a[0]),blind=b,assessment=gate))
