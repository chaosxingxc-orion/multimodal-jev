import torch
from multimodal_jev.contract_select_training import epoch_batches, select_loss


def test_negative_side_mass_is_independent_of_contract_size():
    z = torch.zeros(7, requires_grad=True)
    loss = select_loss(z,[2,5])
    loss.backward()
    assert loss.item() == .25
    assert z.grad[0] == z.grad[2] < 0
    assert z.grad[1] == z.grad[3:].sum() > 0


def test_tail_batches_keep_real_anchors():
    lengths = dict(a=2,b=4,c=3,d=8,e=10)
    batches = epoch_batches(lengths,[4],[2,1],2,91)
    assert sorted(k for _,uids in batches for k in uids) == sorted(lengths)
    assert all(all((lengths[k] > 4) == b for k in uids) for b,uids in batches)


def test_one_way_gradient_and_low_probability_recovery():
    from multimodal_jev.contract_select_training import macro_objective
    z = torch.tensor([-10.,0.,2.,0.],requires_grad=True)
    parts, loss = macro_objective(z,[2,2],[0,1],z[[0,2]].detach(),[(0,1)],[.5,.5,.1])
    aux, = torch.autograd.grad(parts[2],z,retain_graph=True)
    assert aux[0] < -.8 and torch.all(aux[1:] == 0)
    loss.backward()
    assert z.grad[0] < -.24 and z.grad[2] < 0 and z.grad[1] > 0


def test_uneven_rank_gradients_sum_to_serial_objective():
    from multimodal_jev.contract_select_training import macro_objective, same_card_pairs
    params = torch.tensor([-.8,.5],requires_grad=True)
    xs = [torch.tensor(v) for v in ([[1.,2.],[2.,0.]], [[-2.,0.],[1.,1.],[1.,3.]], [[0.,1.],[-1.,2.]])]
    widths = list(map(len,xs)); whole = torch.stack([(v@params)[0].detach() for v in xs]); labels=['A','A','Z']
    peers=same_card_pairs(labels,['one','two','three']);assert peers==[(0,1)]
    def objective(ids):
        logits=torch.cat([xs[i]@params for i in ids]) if ids else params[:0]
        return macro_objective(logits,[widths[i] for i in ids],ids,whole,peers,[.5,.5,.1])[1]
    for partitions in (([0,2],[1]),([0],[1],[2],[])):
        torch.testing.assert_close(sum(objective(r) for r in partitions),objective([0,1,2]))
        ref=torch.autograd.grad(objective([0,1,2]),params)[0]
        got=sum(torch.autograd.grad(objective(r),params)[0] for r in partitions)
        torch.testing.assert_close(got,ref)


def test_full_source_support_respects_edge_direction_and_aliases():
    from multimodal_jev.contract_partner_sampling import PartnerPool,episode_rows
    rows = {u:dict(positive=k,negative=[v],audio_sha256=h) for u,k,v,h in (
        ('x','A','B','1'),('alias','A','B','1'),('y','A','B','2'),
        ('out','B','C','3'),('in','C','A','4'))}
    pool=PartnerPool(rows)
    draw=pool.epoch({'x':rows['x']},16,0)['x']
    assert draw==('y','in')
    assert episode_rows('x',rows['x'],draw)==([('x','A'),('y','A')],[('x','B'),('in','A')])


def test_support_loss_side_reduction_and_weak_end_direction():
    from multimodal_jev.contract_select_training import support_objective
    z=torch.tensor([-2.,1.,0.,0.,-.2,2.],requires_grad=True)
    parts,total=support_objective(z,[(2,2),(1,1)],2,1,[.5,.5,.1],negative_loss='mean_contract_negative_probability_squared')
    grad=torch.autograd.grad(parts[2],z,retain_graph=True)[0]
    assert grad[0]<0 and torch.all(grad[1:]==0)
    split=sum(support_objective(x,[w],2,1,[.5,.5,.1],negative_loss='mean_contract_negative_probability_squared')[1] for x,w in zip(z.split([4,2]),[(2,2),(1,1)]))
    torch.testing.assert_close(split,total)
    torch.testing.assert_close(torch.autograd.grad(split,z)[0],torch.autograd.grad(total,z)[0])


def test_high_confidence_negative_gradient_and_global_weighting():
    import pytest
    from multimodal_jev.contract_select_training import support_objective
    z = torch.tensor([1., 1000., -1000., -2., 4.59512], requires_grad=True)
    def obj(x, w, mode):
        return support_objective(x, w, 2, 0, [.5,.5,.1], negative_loss=mode)[1]
    mode = 'mean_contract_negative_softplus_logit'
    loss = obj(z, [(1,2),(1,1)], mode)
    split = obj(z[:3], [(1,2)], mode) + obj(z[3:], [(1,1)], mode)
    torch.testing.assert_close(loss, split)
    g = torch.autograd.grad(loss, z)[0]
    assert torch.isfinite(loss) and torch.isfinite(g).all()
    torch.testing.assert_close(g[[1,2,4]], z.detach()[[1,2,4]].sigmoid()*torch.tensor([.125,.125,.25]))
    assert g[4] > 45 * torch.autograd.grad(obj(z, [(1,2),(1,1)], 'mean_contract_negative_probability_squared'), z)[0][4]
    with pytest.raises(ValueError, match='unknown contract negative loss'):
        obj(z, [(1,2),(1,1)], 'typo')
