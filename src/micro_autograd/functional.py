"""Stateless helper functions: softmax family and loss functions."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from micro_autograd.tensor import Tensor

__all__ = ["cross_entropy", "log_softmax", "mse_loss", "softmax"]


def log_softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Numerically stable ``log(softmax(x))``.

    The row maximum is subtracted as a constant; this does not change the result (the
    function is shift-invariant) so it needs no gradient.
    """
    shifted = x - Tensor(x.data.max(axis=axis, keepdims=True))
    return shifted - shifted.exp().sum(axis=axis, keepdims=True).log()


def softmax(x: Tensor, axis: int = -1) -> Tensor:
    """Softmax along ``axis``; the entries sum to one."""
    return log_softmax(x, axis=axis).exp()


def mse_loss(prediction: Tensor, target: Tensor | ArrayLike) -> Tensor:
    """Mean squared error over all elements."""
    diff = prediction - target
    return (diff * diff).mean()


def cross_entropy(logits: Tensor, targets: ArrayLike) -> Tensor:
    """Mean cross-entropy of ``logits`` ``(N, C)`` against integer class labels ``(N,)``."""
    labels = np.asarray(targets, dtype=np.int64)
    if logits.ndim != 2 or labels.shape != (logits.shape[0],):
        raise ValueError("expected logits of shape (N, C) and integer targets of shape (N,)")
    picked = log_softmax(logits, axis=1)[np.arange(labels.size), labels]
    return -picked.mean()
