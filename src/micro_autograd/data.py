"""Mini-batch loading and tiny synthetic datasets, using nothing beyond NumPy."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = ["DataLoader", "make_moons", "make_sine"]


class DataLoader:
    """Iterate over one or more arrays in aligned mini-batches along the first axis.

    Every iteration is one epoch and yields a tuple with one batch per array, also when there
    is only a single array. With ``shuffle=True`` each epoch uses a new order drawn from the
    loader's own generator, so two loaders with the same seed produce the same sequence.

    Args:
        *arrays: Arrays of equal, non-zero length.
        batch_size: Number of samples per batch.
        shuffle: Reorder the samples at the start of every epoch.
        drop_last: Skip the final batch when it has fewer than ``batch_size`` samples.
        seed: Seed of the shuffling generator.
    """

    def __init__(
        self,
        *arrays: NDArray[Any],
        batch_size: int = 32,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int | None = None,
    ) -> None:
        if not arrays:
            raise ValueError("DataLoader needs at least one array")
        self.arrays = tuple(np.asarray(a) for a in arrays)
        if any(a.ndim == 0 for a in self.arrays):
            raise ValueError("arrays must have at least one dimension")
        lengths = [len(a) for a in self.arrays]
        if len(set(lengths)) != 1:
            raise ValueError(f"arrays must have equal lengths, got {lengths}")
        if lengths[0] == 0:
            raise ValueError("arrays must not be empty")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.n_samples = lengths[0]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        """Number of batches per epoch."""
        if self.drop_last:
            return self.n_samples // self.batch_size
        return -(-self.n_samples // self.batch_size)

    def __iter__(self) -> Iterator[tuple[NDArray[Any], ...]]:
        order = np.arange(self.n_samples)
        if self.shuffle:
            self._rng.shuffle(order)
        for i in range(len(self)):
            batch = order[i * self.batch_size : (i + 1) * self.batch_size]
            yield tuple(a[batch] for a in self.arrays)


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
