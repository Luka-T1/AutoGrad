"""Verify analytic gradients against central finite differences.

Finite differences are slow but independent of the backward code, which makes them the
standard way to catch mistakes in hand-written derivatives.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from micro_autograd.tensor import Tensor

__all__ = ["GradCheckError", "gradcheck", "numerical_grad"]


class GradCheckError(AssertionError):
    """Raised when analytic and numerical gradients disagree."""


def _to_scalar(out: Tensor, weights: np.ndarray) -> Tensor:
    """Reduce a tensor to a scalar with a fixed random projection (so every entry matters)."""
    return out if out.size == 1 else (out * Tensor(weights)).sum()


def numerical_grad(
    fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    index: int,
    eps: float = 1e-6,
    seed: int = 0,
) -> np.ndarray:
    """Central-difference gradient of ``fn(*inputs)`` with respect to ``inputs[index]``."""
    probe = fn(*inputs)
    weights = np.random.default_rng(seed).normal(size=probe.shape)
    target = inputs[index]
    grad = np.zeros_like(target.data)
    flat, gflat = target.data.reshape(-1), grad.reshape(-1)  # views into the arrays
    for i in range(flat.size):
        original = flat[i]
        flat[i] = original + eps
        plus = _to_scalar(fn(*inputs), weights).item()
        flat[i] = original - eps
        minus = _to_scalar(fn(*inputs), weights).item()
        flat[i] = original
        gflat[i] = (plus - minus) / (2.0 * eps)
    return grad


def gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    eps: float = 1e-6,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    seed: int = 0,
    raise_on_fail: bool = True,
) -> bool:
    """Compare ``backward()`` gradients of ``fn`` with finite differences.

    Args:
        fn: Function taking the ``inputs`` tensors and returning a tensor. Non-scalar outputs
            are reduced with a fixed random projection so all output entries contribute.
        inputs: Tensors to differentiate with respect to (``requires_grad`` is enabled).
        eps: Finite-difference step.
        atol, rtol: Tolerances for ``np.allclose``.
        seed: Seed for the random output projection.
        raise_on_fail: Raise :class:`GradCheckError` instead of returning ``False``.

    Returns:
        ``True`` if every input's analytic gradient matches the numerical one.
    """
    for t in inputs:
        t.requires_grad = True
        t.zero_grad()
    out = fn(*inputs)
    weights = np.random.default_rng(seed).normal(size=out.shape)
    _to_scalar(out, weights).backward()

    ok = True
    for i, t in enumerate(inputs):
        numeric = numerical_grad(fn, inputs, i, eps=eps, seed=seed)
        if not np.allclose(t.grad, numeric, atol=atol, rtol=rtol):
            ok = False
            if raise_on_fail:
                worst = float(np.max(np.abs(t.grad - numeric)))
                raise GradCheckError(
                    f"gradient mismatch for input {i}: max abs error {worst:.3e}\n"
                    f"analytic:\n{t.grad}\nnumerical:\n{numeric}"
                )
    return ok
