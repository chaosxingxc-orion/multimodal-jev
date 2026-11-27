import torch
from tools.reports.membership_control import select
from tools.reports.membership_control_audit import compare


def test_cross_source_wording_isolated_too():
    rows={str(i):dict(group=str(i),audio_sha256=str(i),wording=str(i//2),stratum='s',population_weight=1) for i in range(12)}
    plan=dict(finite=[0],updates=[dict(slots=[dict(id='0',padding=False)])],membership_readout=[])
    panels=select(rows,[plan],{'control':{'s':3},'blind':{'s':2}},1)
    a,b=[{rows[x['id']]['wording'] for x in group} for group in panels.values()]
    assert not a&b and '0' not in a|b


def test_pure_common_drop_cannot_create_rank_gains():
    z=torch.tensor([[.5,1.,-.5],[2.,1.,-1.]],dtype=torch.float64)
    y=torch.tensor([0,0]); s=dict(competition_weight=1/3,scale=dict(a=2.,b=-1.))
    u=.5*((z*2-1).sigmoid()+torch.nn.functional.one_hot(y,3))
    r=compare(z,z-.125,u,y,torch.ones(2,dtype=torch.float64),torch.tensor([True,False]),s,-.125)
    assert r['corrected']==r['parent'] and r['hard_ranks_equal']==1
    assert abs(r['hard_gap_beyond_positive_affine'])<1e-12
