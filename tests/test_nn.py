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


def test_train_and_eval_apply_to_nested_modules():
    inner = nn.Sequential(nn.Dropout(0.5))
    model = nn.Sequential(nn.Linear(2, 2), inner)
    assert model.training and inner.layers[0].training
    assert model.eval() is model
    assert not any(m.training for m in (model, model.layers[0], inner, inner.layers[0]))
    model.train()
    assert all(m.training for m in (model, model.layers[0], inner, inner.layers[0]))


def test_dropout_rate_and_inverted_scaling(rng):
    out = nn.Dropout(0.3, rng=rng)(Tensor(np.ones((200, 200)))).data
    assert np.mean(out == 0.0) == pytest.approx(0.3, abs=0.01)
    np.testing.assert_allclose(out[out != 0.0], 1.0 / 0.7)
    assert out.mean() == pytest.approx(1.0, abs=0.02)


def test_dropout_gradient_uses_the_forward_mask(rng):
    x = Tensor(np.ones((6, 5)), requires_grad=True)
    out = nn.Dropout(0.4, rng=rng)(x)
    out.sum().backward()
    np.testing.assert_array_equal(x.grad, out.data)


def test_dropout_is_identity_in_eval_mode_and_for_zero_p(rng):
    x = Tensor(rng.normal(size=(4, 3)))
    np.testing.assert_array_equal(nn.Dropout(0.9).eval()(x).data, x.data)
    np.testing.assert_array_equal(nn.Dropout(0.0)(x).data, x.data)


def test_dropout_is_reproducible_with_a_fixed_seed():
    x = Tensor(np.ones((10, 10)))
    a, b = (nn.Dropout(0.5, rng=np.random.default_rng(7)) for _ in range(2))
    first = a(x).data
    np.testing.assert_array_equal(first, b(x).data)
    assert not np.array_equal(first, a(x).data)  # a new mask on every call


@pytest.mark.parametrize("p", [-0.1, 1.0, 1.5, float("nan")])
def test_dropout_rejects_invalid_p(p):
    with pytest.raises(ValueError, match="p must satisfy"):
        nn.Dropout(p)


def test_layer_norm_normalises_last_axis(rng):
    out = nn.LayerNorm(16)(Tensor(rng.normal(3.0, 5.0, size=(2, 4, 16)))).data
    np.testing.assert_allclose(out.mean(axis=-1), 0.0, atol=1e-12)
    np.testing.assert_allclose(out.std(axis=-1), 1.0, atol=1e-4)


def test_layer_norm_is_finite_for_constant_input():
    np.testing.assert_array_equal(nn.LayerNorm(3)(Tensor(np.full((2, 3), 4.0))).data, 0.0)


@pytest.mark.parametrize("shape", [(5, 4), (2, 3, 4)])
def test_layer_norm_gradients(rng, shape):
    layer = nn.LayerNorm(4)
    layer.weight.data[:] = rng.normal(size=4)
    layer.bias.data[:] = rng.normal(size=4)
    x = Tensor(rng.normal(size=shape))
    assert len(layer.parameters()) == 2
    assert gradcheck(lambda *_: layer(x), [x, *layer.parameters()])


def test_layer_norm_rejects_wrong_feature_count():
    with pytest.raises(ValueError, match="last axis of size 4"):
        nn.LayerNorm(4)(Tensor(np.zeros((2, 3))))


def test_dropout_and_layer_norm_inside_sequential(rng):
    model = nn.Sequential(
        nn.Linear(3, 8, rng=rng), nn.LayerNorm(8), nn.ReLU(), nn.Dropout(0.5, rng=rng)
    )
    x = Tensor(rng.normal(size=(4, 3)))
    assert len(model.parameters()) == 4
    model(x).sum().backward()
    assert all(np.any(p.grad != 0) for p in model.parameters())
    model.eval()
    np.testing.assert_array_equal(model(x).data, model(x).data)
