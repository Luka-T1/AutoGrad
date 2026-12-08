"""Tiny synthetic datasets so the examples need nothing beyond NumPy."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["make_moons", "make_sine"]


def make_moons(
    n_samples: int = 200, noise: float = 0.15, seed: int | None = 0
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Two interleaving half circles (the classic non-linearly-separable toy problem).

    Returns:
        ``X`` of shape ``(n_samples, 2)`` and integer labels ``y`` of shape ``(n_samples,)``.
    """
    rng = np.random.default_rng(seed)
    n_upper = n_samples // 2
    n_lower = n_samples - n_upper
    t_upper = np.linspace(0.0, np.pi, n_upper)
    t_lower = np.linspace(0.0, np.pi, n_lower)
    upper = np.stack([np.cos(t_upper), np.sin(t_upper)], axis=1)
    lower = np.stack([1.0 - np.cos(t_lower), 0.5 - np.sin(t_lower)], axis=1)
    X = np.concatenate([upper, lower]) + rng.normal(scale=noise, size=(n_samples, 2))
    y = np.concatenate([np.zeros(n_upper), np.ones(n_lower)]).astype(np.int64)
    order = rng.permutation(n_samples)
    return X[order], y[order]


def make_sine(
    n_samples: int = 80, noise: float = 0.1, seed: int | None = 0
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Noisy samples of ``y = sin(x)`` on ``[-pi, pi]`` with shapes ``(N, 1)`` each."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-np.pi, np.pi, size=(n_samples, 1))
    return x, np.sin(x) + rng.normal(scale=noise, size=x.shape)
