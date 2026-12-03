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
