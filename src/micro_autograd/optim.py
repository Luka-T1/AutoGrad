"""First-order optimizers that update ``Tensor.data`` in place, and learning-rate schedulers."""

from __future__ import annotations

import math
from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from micro_autograd.tensor import Tensor

__all__ = ["SGD", "Adam", "CosineAnnealingLR", "LRScheduler", "Optimizer", "StepLR"]


class Optimizer:
    """Base class holding the parameter list."""

    def __init__(self, params: Iterable[Tensor], lr: float) -> None:
        self.params = list(params)
        if not self.params:
            raise ValueError("optimizer got an empty parameter list")
        if lr <= 0:
            raise ValueError("lr must be positive")
        self.lr = lr

    def zero_grad(self) -> None:
        """Zero all parameter gradients."""
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        """Apply one update using the current gradients."""
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic gradient descent with optional momentum and L2 weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 0.01,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self._velocity: list[NDArray[np.float64]] = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for p, v in zip(self.params, self._velocity, strict=True):
            g = p.grad + self.weight_decay * p.data
            v *= self.momentum
            v += g
            p.data -= self.lr * v


class Adam(Optimizer):
    """Adam (Kingma & Ba, 2015) with bias correction and optional L2 weight decay."""

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        super().__init__(params, lr)
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self._t = 0
        self._m = [np.zeros_like(p.data) for p in self.params]
        self._v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        self._t += 1
        c1 = 1.0 - self.beta1**self._t
        c2 = 1.0 - self.beta2**self._t
        for p, m, v in zip(self.params, self._m, self._v, strict=True):
            g = p.grad + self.weight_decay * p.data
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            p.data -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


class LRScheduler:
    """Base class that sets ``optimizer.lr`` from the number of ``step()`` calls so far.

    The learning rate of the optimizer at construction time is the base rate. Call ``step()``
    once per epoch (or once per batch, with the schedule length counted in batches).
    """

    def __init__(self, optimizer: Optimizer) -> None:
        self.optimizer = optimizer
        self.base_lr = optimizer.lr
        self.t = 0

    def get_lr(self) -> float:
        """Learning rate after ``self.t`` steps."""
        raise NotImplementedError

    def step(self) -> None:
        """Advance the schedule by one step and update the optimizer."""
        self.t += 1
        self.optimizer.lr = self.get_lr()


class StepLR(LRScheduler):
    """Multiply the learning rate by ``gamma`` every ``step_size`` steps."""

    def __init__(self, optimizer: Optimizer, step_size: int, gamma: float = 0.1) -> None:
        if step_size < 1:
            raise ValueError("step_size must be at least 1")
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        super().__init__(optimizer)
        self.step_size = step_size
        self.gamma = gamma

    def get_lr(self) -> float:
        return self.base_lr * self.gamma ** (self.t // self.step_size)


class CosineAnnealingLR(LRScheduler):
    """Decay from the base rate to ``min_lr`` along half a cosine over ``t_max`` steps.

    After ``t_max`` steps the learning rate stays at ``min_lr``.
    """

    def __init__(self, optimizer: Optimizer, t_max: int, min_lr: float = 0.0) -> None:
        if t_max < 1:
            raise ValueError("t_max must be at least 1")
        if not 0 <= min_lr <= optimizer.lr:
            raise ValueError("min_lr must be between 0 and the optimizer's learning rate")
        super().__init__(optimizer)
        self.t_max = t_max
        self.min_lr = min_lr

    def get_lr(self) -> float:
        progress = min(self.t / self.t_max, 1.0)
        return self.min_lr + (self.base_lr - self.min_lr) * (1 + math.cos(math.pi * progress)) / 2
