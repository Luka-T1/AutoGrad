import numpy as np
import pytest

from micro_autograd import Tensor, no_grad
from micro_autograd.gradcheck import GradCheckError, gradcheck


def rand(rng, *shape):
    return Tensor(rng.normal(size=shape))


def test_scalar_chain_rule():
    x = Tensor(3.0, requires_grad=True)
    y = (x * x + 2.0 * x) / 4.0  # (x^2 + 2x) / 4 -> (2x + 2) / 4 = 2 at x = 3
    y.backward()
    assert y.item() == pytest.approx(3.75)
    assert x.grad == pytest.approx(2.0)


def test_reused_node_accumulates_gradient():
    x = Tensor(2.0, requires_grad=True)
    y = x * x * x  # x used three times -> 3 x^2
    y.backward()
    assert x.grad == pytest.approx(12.0)


def test_broadcast_add_and_mul_gradients(rng):
    a, b = rand(rng, 4, 3), rand(rng, 3)
    assert gradcheck(lambda a, b: a + b, [a, b])
    assert gradcheck(lambda a, b: a * b, [a, b])
    assert gradcheck(lambda a, b: a - b, [a, b])


def test_division_and_pow(rng):
    a = Tensor(rng.uniform(1.0, 2.0, size=(3, 2)))
    b = Tensor(rng.uniform(1.0, 2.0, size=(3, 2)))
    assert gradcheck(lambda a, b: a / b, [a, b])
    assert gradcheck(lambda a: a**3, [a])
    assert gradcheck(lambda a: a**-0.5, [a])


def test_reflected_operators(rng):
    a = Tensor(rng.uniform(1.0, 2.0, size=(2, 2)))
    assert gradcheck(lambda a: 2.0 - a, [a])
    assert gradcheck(lambda a: 3.0 / a, [a])
    assert gradcheck(lambda a: np.ones((2, 2)) + a, [a])  # ndarray on the left


def test_matmul_gradient(rng):
    a, b = rand(rng, 5, 3), rand(rng, 3, 4)
    assert gradcheck(lambda a, b: a @ b, [a, b])


@pytest.mark.parametrize(
    ("shape_a", "shape_b"),
    [
        ((4, 2, 3), (4, 3, 5)),  # equal batch shapes
        ((2, 4, 2, 3), (2, 4, 3, 2)),  # several batch axes
        ((4, 2, 3), (1, 3, 5)),  # size-1 batch axis on the right
        ((1, 2, 3), (4, 3, 5)),  # size-1 batch axis on the left
        ((2, 1, 2, 3), (4, 3, 2)),  # both operands are broadcast
        ((4, 2, 3), (3, 5)),  # batch @ matrix
        ((2, 3), (4, 3, 5)),  # matrix @ batch
        ((4, 1, 3), (4, 3, 1)),  # size-1 matrix axes are not batch axes
    ],
)
def test_batched_matmul(rng, shape_a, shape_b):
    a, b = rand(rng, *shape_a), rand(rng, *shape_b)
    np.testing.assert_allclose((a @ b).data, np.matmul(a.data, b.data))
    assert gradcheck(lambda a, b: a @ b, [a, b])


def test_batched_matmul_matches_a_loop_over_the_batch(rng):
    x = rng.normal(size=(4, 2, 3))
    batched = Tensor(rng.normal(size=(3, 5)), requires_grad=True)
    looped = Tensor(batched.data, requires_grad=True)
    ((Tensor(x) @ batched) ** 2).sum().backward()
    for sample in x:
        ((Tensor(sample) @ looped) ** 2).sum().backward()
    np.testing.assert_allclose(batched.grad, looped.grad)


def test_matmul_with_batched_ndarray_on_the_left(rng):
    x = rng.normal(size=(4, 2, 3))
    assert gradcheck(lambda w: x @ w, [rand(rng, 3, 5)])


@pytest.mark.parametrize(
    ("shape_a", "shape_b"), [((3,), (3,)), ((2, 3), (3,)), ((3,), (3, 2)), ((), (2, 2))]
)
def test_matmul_rejects_operands_below_2d(shape_a, shape_b):
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        Tensor(np.ones(shape_a)) @ Tensor(np.ones(shape_b))


@pytest.mark.parametrize(
    ("shape_a", "shape_b"),
    [((2, 3), (4, 2)), ((5, 2, 3), (5, 4, 2)), ((4, 2, 3), (5, 3, 2))],
)
def test_matmul_rejects_incompatible_shapes(shape_a, shape_b):
    with pytest.raises(ValueError):
        Tensor(np.ones(shape_a)) @ Tensor(np.ones(shape_b))


@pytest.mark.parametrize("axis", [None, 0, 1, (0, 1)])
@pytest.mark.parametrize("keepdims", [False, True])
def test_sum_and_mean(rng, axis, keepdims):
    a = rand(rng, 3, 4)
    assert gradcheck(lambda a: a.sum(axis=axis, keepdims=keepdims), [a])
    assert gradcheck(lambda a: a.mean(axis=axis, keepdims=keepdims), [a])


def test_max_gradient_and_ties():
    a = Tensor([[1.0, 5.0, 2.0], [4.0, 3.0, 9.0]])
    assert gradcheck(lambda a: a.max(axis=1), [a])
    tie = Tensor([2.0, 2.0, 1.0], requires_grad=True)
    tie.max().backward()
    np.testing.assert_allclose(tie.grad, [0.5, 0.5, 0.0])


@pytest.mark.parametrize("name", ["exp", "tanh", "sigmoid", "relu"])
def test_activations(rng, name):
    a = rand(rng, 4, 3)
    assert gradcheck(lambda a: getattr(a, name)(), [a])


def test_log(rng):
    a = Tensor(rng.uniform(0.5, 2.0, size=(3, 3)))
    assert gradcheck(lambda a: a.log(), [a])


def test_sigmoid_is_stable_for_large_inputs():
    out = Tensor([-1000.0, 0.0, 1000.0]).sigmoid()
    np.testing.assert_allclose(out.data, [0.0, 0.5, 1.0])


def test_reshape_transpose_indexing(rng):
    a = rand(rng, 2, 3, 4)
    assert gradcheck(lambda a: a.reshape(6, 4), [a])
    assert gradcheck(lambda a: a.transpose(2, 0, 1), [a])
    assert gradcheck(lambda a: a[:, 1, ::2], [a])
    assert gradcheck(lambda a: a[np.array([0, 1, 1]), np.array([2, 0, 0])], [a])  # repeated rows


def test_no_grad_blocks_graph_recording():
    x = Tensor([1.0, 2.0], requires_grad=True)
    with no_grad():
        y = x * 2.0
    assert not y.requires_grad and y._prev == ()


def test_backward_errors():
    with pytest.raises(RuntimeError):
        Tensor([1.0]).backward()  # does not require grad
    with pytest.raises(RuntimeError):
        (Tensor([1.0, 2.0], requires_grad=True) * 2.0).backward()  # non-scalar without seed


def test_non_scalar_backward_with_seed():
    x = Tensor([1.0, 2.0], requires_grad=True)
    (x * 3.0).backward(np.array([1.0, 10.0]))
    np.testing.assert_allclose(x.grad, [3.0, 30.0])


def test_deep_graph_does_not_overflow_recursion():
    x = Tensor(1.0, requires_grad=True)
    y = x
    for _ in range(5000):
        y = y + 1.0
    y.backward()
    assert x.grad == pytest.approx(1.0)


def test_gradcheck_detects_wrong_gradient():
    def broken(a):
        out = a * 2.0
        out._backward = lambda: a._accum(out.grad * 3.0)  # wrong: should be 2
        return out

    with pytest.raises(GradCheckError):
        gradcheck(broken, [Tensor([1.0, 2.0])])
    assert gradcheck(broken, [Tensor([1.0, 2.0])], raise_on_fail=False) is False
