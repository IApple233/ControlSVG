import torch
import torch.nn.functional as F

from controlsvg.loss import neighbor_ids, spatial_loss


def test_spatial_loss_matches_reference_and_gradients():
    torch.manual_seed(0)
    z = torch.randn(1, 5, 23, dtype=torch.double, requires_grad=True)
    y = torch.tensor([[-100, 2, 4, 12, 20]])

    loss, _ = spatial_loss(z, y, offset=4, width=3, radius=1, chunk_size=2)

    logp = z[0, :-1].log_softmax(-1)
    terms = []
    for i, target in enumerate(y[0, 1:]):
        term = -logp[i, target]
        if 4 <= target < 13:
            q = int(target) - 4
            near = [
                4 + xx + 3 * yy
                for yy in range(3)
                for xx in range(3)
                if max(abs(xx - q % 3), abs(yy - q // 3)) <= 1
            ]
            term = term - torch.logsumexp(logp[i, near], 0)
        terms.append(term)
    expected = torch.stack(terms).mean()

    torch.testing.assert_close(loss, expected)
    grad_actual = torch.autograd.grad(loss, z, retain_graph=True)[0]
    grad_expected = torch.autograd.grad(expected, z)[0]
    torch.testing.assert_close(grad_actual, grad_expected)


def test_zero_ncce_matches_cross_entropy():
    z = torch.randn(2, 7, 24, requires_grad=True)
    y = torch.randint(0, 24, (2, 7))
    y[:, 0] = -100
    y[0, -1] = -100

    loss, _ = spatial_loss(z, y, offset=4, width=3, ce_weight=1.0, ncce_weight=0.0)
    ref = F.cross_entropy(z[:, :-1].reshape(-1, 24), y[:, 1:].reshape(-1), ignore_index=-100)
    torch.testing.assert_close(loss, ref)


def test_neighbor_boundary_no_wrap():
    ids, valid = neighbor_ids(torch.tensor([4, 6, 12]), offset=4, width=3, radius=1)
    assert set(ids[0][valid[0]].tolist()) == {4, 5, 7, 8}
    assert 7 not in ids[1][valid[1]].tolist()
    assert set(ids[2][valid[2]].tolist()) == {8, 9, 11, 12}


def test_near_prediction_penalized_less_than_far():
    a = torch.zeros(1, 1, 30)
    a[0, 0, 5] = 5.0
    b = torch.zeros(1, 1, 30)
    b[0, 0, 20] = 5.0
    y = torch.tensor([[4]])

    la, _ = spatial_loss(a, y, offset=4, width=4, radius=1, causal_shift=False)
    lb, _ = spatial_loss(b, y, offset=4, width=4, radius=1, causal_shift=False)
    assert la < lb
