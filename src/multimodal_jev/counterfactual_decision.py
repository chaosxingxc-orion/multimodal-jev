"""Expected two-action reward and its exact counterfactual Bernoulli policy gradient."""
import torch


def paired_utility(correct_prob, joint):
    """Last axis is the two correct-action probabilities for an intervention."""
    left, right = correct_prob.unbind(-1)
    if not joint:
        return (left + right) / 2
    # R=1 iff both actions are correct. Holding the other decision fixed, the
    # advantage of switching from incorrect to correct is its success probability.
    return left * right


def crossed_edges(p, gold, pairs):
    i, j = pairs.T
    a, b = gold[i], gold[j]
    aa, ab, ba, bb = p[i,a], p[i,b], p[j,a], p[j,b]
    return torch.stack([torch.stack([aa,1-ab],-1), torch.stack([bb,1-ba],-1),
                        torch.stack([aa,1-ba],-1), torch.stack([bb,1-ab],-1)],1)


def validate_credit():
    # Independently enumerate all four actions, including a negative member.
    z = torch.tensor([-.7,1.1],dtype=torch.double,requires_grad=True)
    p = z.sigmoid()
    signs = torch.tensor([1.,-1.],dtype=torch.double)
    correct = torch.stack((p[0],1-p[1]))
    value = paired_utility(correct,True)
    expected_grad = torch.zeros_like(z)
    expected_return = 0.
    for a in (0,1):
        for b in (0,1):
            action = p.new_tensor([a,b])
            prob = torch.where(action.bool(),p,1-p).prod().detach()
            reward = float((a,b)==(1,0))
            expected_return += float(prob)*reward
            expected_grad += prob*reward*(action-p.detach())
    grad, = torch.autograd.grad(value,z)
    credit = signs * correct.detach().flip([0])*p.detach()*(1-p.detach())
    torch.testing.assert_close(grad, expected_grad)
    torch.testing.assert_close(grad, credit)
    if abs(expected_return-value.item())>1e-12:
        raise ValueError('enumerated reward differs')
    return float((grad-credit).abs().max())
