import numpy as np
import pytest

from micro_autograd import Tensor, optim


def minimise(opt_factory, steps=300):
    """Minimise f(w) = sum((w - target)^2) and return the final parameters."""
    target = np.array([3.0, -2.0])
    w = Tensor([0.0, 0.0], requires_grad=True)
    opt = opt_factory([w])
    for _ in range(steps):
        opt.zero_grad()
        ((w - target) * (w - target)).sum().backward()
        opt.step()
    return w.data, target


def test_sgd_converges():
    w, target = minimise(lambda p: optim.SGD(p, lr=0.1))
    np.testing.assert_allclose(w, target, atol=1e-4)


def test_sgd_momentum_converges():
    w, target = minimise(lambda p: optim.SGD(p, lr=0.05, momentum=0.9))
    np.testing.assert_allclose(w, target, atol=1e-3)


def test_adam_converges():
    w, target = minimise(lambda p: optim.Adam(p, lr=0.1), steps=500)
    np.testing.assert_allclose(w, target, atol=1e-2)


def test_sgd_single_step_matches_formula():
    w = Tensor([1.0, 2.0], requires_grad=True)
    w.grad[...] = [0.5, -1.0]
    optim.SGD([w], lr=0.1).step()
    np.testing.assert_allclose(w.data, [0.95, 2.1])


def test_adam_first_step_is_lr_times_sign():
    # With bias correction the first Adam step is ~ lr * sign(grad).
    w = Tensor([0.0, 0.0], requires_grad=True)
    w.grad[...] = [4.0, -0.01]
    optim.Adam([w], lr=0.1).step()
    np.testing.assert_allclose(w.data, [-0.1, 0.1], atol=1e-6)


def test_optimizer_validation():
    with pytest.raises(ValueError):
        optim.SGD([], lr=0.1)
    with pytest.raises(ValueError):
        optim.Adam([Tensor(1.0, requires_grad=True)], lr=0.0)
