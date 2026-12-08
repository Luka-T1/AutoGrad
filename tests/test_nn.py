import numpy as np
import pytest

from micro_autograd import Tensor, gradcheck, nn
from micro_autograd import functional as F


def test_softmax_rows_sum_to_one_and_is_stable(rng):
    x = Tensor(rng.normal(size=(5, 4)) * 500.0)  # would overflow a naive exp
    p = F.softmax(x, axis=1)
    np.testing.assert_allclose(p.data.sum(axis=1), 1.0)
    assert np.isfinite(p.data).all()


def test_log_softmax_gradient(rng):
    x = Tensor(rng.normal(size=(4, 3)))
    assert gradcheck(lambda x: F.log_softmax(x, axis=1), [x])


def test_cross_entropy_matches_numpy_and_gradient(rng):
    logits = Tensor(rng.normal(size=(6, 3)))
    y = np.array([0, 2, 1, 1, 0, 2])
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    expected = -(z - np.log(np.exp(z).sum(axis=1, keepdims=True)))[np.arange(6), y].mean()
    assert F.cross_entropy(logits, y).item() == pytest.approx(expected)
    assert gradcheck(lambda z_: F.cross_entropy(z_, y), [logits])


def test_cross_entropy_validates_shapes():
    with pytest.raises(ValueError):
        F.cross_entropy(Tensor(np.zeros((3, 2))), np.array([0, 1]))


def test_mse_loss_value_and_gradient(rng):
    pred, target = Tensor(rng.normal(size=(4, 2))), rng.normal(size=(4, 2))
    assert F.mse_loss(pred, target).item() == pytest.approx(np.mean((pred.data - target) ** 2))
    assert gradcheck(lambda p: F.mse_loss(p, target), [pred])


def test_linear_shapes_and_parameter_discovery(rng):
    layer = nn.Linear(3, 5, rng=rng)
    assert layer(Tensor(np.zeros((7, 3)))).shape == (7, 5)
    assert [p.shape for p in layer.parameters()] == [(3, 5), (1, 5)]


def test_mlp_parameter_count_and_determinism():
    a, b = nn.MLP(2, [8, 8], 3, seed=1), nn.MLP(2, [8, 8], 3, seed=1)
    assert a.num_parameters() == (2 * 8 + 8) + (8 * 8 + 8) + (8 * 3 + 3)
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        np.testing.assert_array_equal(pa.data, pb.data)


@pytest.mark.parametrize("activation", ["relu", "tanh", "sigmoid"])
def test_mlp_parameter_gradients_match_finite_differences(rng, activation):
    model = nn.MLP(3, [4], 2, activation=activation, seed=3)
    x, y = Tensor(rng.normal(size=(5, 3))), np.array([0, 1, 1, 0, 1])
    params = model.parameters()
    assert gradcheck(lambda *_: F.cross_entropy(model(x), y), params)


def test_mlp_rejects_unknown_activation():
    with pytest.raises(ValueError):
        nn.MLP(2, [4], 1, activation="swish")


def test_zero_grad_clears_all_parameters(rng):
    model = nn.MLP(2, [4], 1)
    F.mse_loss(model(Tensor(rng.normal(size=(3, 2)))), np.zeros((3, 1))).backward()
    assert any(np.any(p.grad != 0) for p in model.parameters())
    model.zero_grad()
    assert all(np.all(p.grad == 0) for p in model.parameters())
