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


def record_lrs(scheduler, steps):
    """Learning rates before the first step and after each of ``steps`` steps."""
    lrs = [scheduler.optimizer.lr]
    for _ in range(steps):
        scheduler.step()
        lrs.append(scheduler.optimizer.lr)
    return lrs


@pytest.fixture(params=[optim.SGD, optim.Adam], ids=["sgd", "adam"])
def opt(request):
    return request.param([Tensor([1.0], requires_grad=True)], lr=0.4)


def test_step_lr_matches_closed_form(opt):
    lrs = record_lrs(optim.StepLR(opt, step_size=3, gamma=0.5), 7)
    np.testing.assert_allclose(lrs, [0.4, 0.4, 0.4, 0.2, 0.2, 0.2, 0.1, 0.1])


def test_cosine_lr_matches_closed_form(opt):
    lrs = record_lrs(optim.CosineAnnealingLR(opt, t_max=8, min_lr=0.1), 8)
    np.testing.assert_allclose(lrs, 0.1 + 0.3 * (1 + np.cos(np.pi * np.arange(9) / 8)) / 2)
    np.testing.assert_allclose([lrs[0], lrs[4], lrs[8]], [0.4, 0.25, 0.1])


def test_cosine_lr_stays_at_minimum(opt):
    lrs = record_lrs(optim.CosineAnnealingLR(opt, t_max=2, min_lr=0.1), 5)
    np.testing.assert_allclose(lrs[2:], 0.1)


def test_scheduled_lr_is_used_by_the_optimizer():
    w = Tensor([1.0], requires_grad=True)
    sgd = optim.SGD([w], lr=1.0)
    optim.StepLR(sgd, step_size=1, gamma=0.1).step()
    w.grad[...] = [2.0]
    sgd.step()
    np.testing.assert_allclose(w.data, [0.8])


def test_scheduler_validation(opt):
    with pytest.raises(ValueError, match="step_size"):
        optim.StepLR(opt, step_size=0)
    with pytest.raises(ValueError, match="gamma"):
        optim.StepLR(opt, step_size=1, gamma=0.0)
    with pytest.raises(ValueError, match="t_max"):
        optim.CosineAnnealingLR(opt, t_max=0)
    for min_lr in (-0.1, 0.5):
        with pytest.raises(ValueError, match="min_lr"):
            optim.CosineAnnealingLR(opt, t_max=1, min_lr=min_lr)
