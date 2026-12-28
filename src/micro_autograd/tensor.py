"""A NumPy-backed tensor with reverse-mode automatic differentiation.

Every operation on a :class:`Tensor` records its inputs and a small closure that
knows how to push the output gradient back to those inputs. Calling
:meth:`Tensor.backward` walks the recorded graph in reverse topological order
and accumulates ``d(loss)/d(tensor)`` into each tensor's ``grad`` attribute.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["Tensor", "is_grad_enabled", "no_grad"]

_GRAD_ENABLED = True


def is_grad_enabled() -> bool:
    """Return ``True`` if operations are currently recorded for differentiation."""
    return _GRAD_ENABLED


@contextmanager
def no_grad() -> Iterator[None]:
    """Context manager that disables graph recording (useful for evaluation)."""
    global _GRAD_ENABLED
    previous = _GRAD_ENABLED
    _GRAD_ENABLED = False
    try:
        yield
    finally:
        _GRAD_ENABLED = previous


def _unbroadcast(grad: NDArray[np.float64], shape: tuple[int, ...]) -> NDArray[np.float64]:
    """Sum ``grad`` over the axes that NumPy broadcasting expanded, to match ``shape``."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


def _make(data: ArrayLike, children: Sequence[Tensor], op: str) -> Tensor:
    """Create an op result, recording its parents only if gradients are needed."""
    needs_grad = _GRAD_ENABLED and any(c.requires_grad for c in children)
    return Tensor(data, requires_grad=needs_grad, _children=children if needs_grad else (), _op=op)


class Tensor:
    """An n-dimensional ``float64`` array that remembers how it was computed.

    Args:
        data: Anything NumPy can turn into an array. It is copied and cast to float64.
        requires_grad: Track operations on this tensor and fill ``grad`` on ``backward()``.
        name: Optional label, shown by the graph visualizer.

    Example:
        >>> x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
        >>> y = (x * x).sum()
        >>> y.backward()
        >>> x.grad
        array([2., 4., 6.])
    """

    # Make NumPy defer to our reflected operators (``ndarray + Tensor`` -> ``Tensor.__radd__``).
    __array_ufunc__ = None

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        name: str = "",
        _children: Sequence[Tensor] = (),
        _op: str = "",
    ) -> None:
        self.data: NDArray[np.float64] = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad: NDArray[np.float64] = np.zeros_like(self.data)
        self.name = name
        self._prev: tuple[Tensor, ...] = tuple(_children)
        self._op = _op
        self._backward: Callable[[], None] = lambda: None

    # ------------------------------------------------------------------ basics
    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the underlying array."""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self.data.ndim

    @property
    def size(self) -> int:
        """Total number of elements."""
        return self.data.size

    def item(self) -> float:
        """Return the value of a single-element tensor as a Python float."""
        return float(self.data.item())

    def numpy(self) -> NDArray[np.float64]:
        """Return a copy of the data as a NumPy array."""
        return self.data.copy()

    def detach(self) -> Tensor:
        """Return a new tensor with the same values that is cut off from the graph."""
        return Tensor(self.data)

    def zero_grad(self) -> None:
        """Reset the accumulated gradient to zero (in place)."""
        self.grad.fill(0.0)

    def __repr__(self) -> str:
        tag = f", name={self.name!r}" if self.name else ""
        flag = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor({np.array2string(self.data, precision=4)}{flag}{tag})"

    def _accum(self, grad: NDArray[np.float64]) -> None:
        if self.requires_grad:
            self.grad += grad

    # ---------------------------------------------------------------- backward
    def backward(self, grad: ArrayLike | None = None) -> None:
        """Back-propagate from this tensor.

        Args:
            grad: Upstream gradient with the same shape as ``self``. May be omitted only
                when ``self`` has a single element (a scalar loss), in which case it is 1.

        Gradients are *accumulated* into ``.grad``; call ``zero_grad()`` between steps.
        """
        if not self.requires_grad:
            raise RuntimeError("backward() called on a tensor that does not require grad")
        if grad is None:
            if self.size != 1:
                raise RuntimeError("grad must be given for non-scalar tensors")
            seed = np.ones_like(self.data)
        else:
            seed = np.broadcast_to(np.asarray(grad, dtype=np.float64), self.shape)

        topo: list[Tensor] = []
        visited: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:  # iterative post-order DFS, safe for very deep graphs
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
            elif id(node) not in visited:
                visited.add(id(node))
                stack.append((node, True))
                stack.extend((child, False) for child in node._prev)

        self.grad += seed
        for node in reversed(topo):
            node._backward()

    # -------------------------------------------------------------- arithmetic
    def __add__(self, other: Any) -> Tensor:
        other = _as_tensor(other)
        out = _make(self.data + other.data, (self, other), "add")

        def _backward() -> None:
            self._accum(_unbroadcast(out.grad, self.shape))
            other._accum(_unbroadcast(out.grad, other.shape))

        out._backward = _backward
        return out

    def __mul__(self, other: Any) -> Tensor:
        other = _as_tensor(other)
        out = _make(self.data * other.data, (self, other), "mul")

        def _backward() -> None:
            self._accum(_unbroadcast(other.data * out.grad, self.shape))
            other._accum(_unbroadcast(self.data * out.grad, other.shape))

        out._backward = _backward
        return out

    def __neg__(self) -> Tensor:
        out = _make(-self.data, (self,), "neg")

        def _backward() -> None:
            self._accum(-out.grad)

        out._backward = _backward
        return out

    def __sub__(self, other: Any) -> Tensor:
        other = _as_tensor(other)
        out = _make(self.data - other.data, (self, other), "sub")

        def _backward() -> None:
            self._accum(_unbroadcast(out.grad, self.shape))
            other._accum(_unbroadcast(-out.grad, other.shape))

        out._backward = _backward
        return out

    def __truediv__(self, other: Any) -> Tensor:
        other = _as_tensor(other)
        out = _make(self.data / other.data, (self, other), "div")

        def _backward() -> None:
            self._accum(_unbroadcast(out.grad / other.data, self.shape))
            other._accum(_unbroadcast(-out.grad * self.data / other.data**2, other.shape))

        out._backward = _backward
        return out

    def __pow__(self, exponent: float) -> Tensor:
        if not isinstance(exponent, int | float):
            raise TypeError("only int/float exponents are supported")
        out = _make(self.data**exponent, (self,), f"pow{exponent:g}")

        def _backward() -> None:
            self._accum(exponent * self.data ** (exponent - 1) * out.grad)

        out._backward = _backward
        return out

    def __matmul__(self, other: Any) -> Tensor:
        """Matrix product over the last two axes, ``(..., N, K) @ (..., K, M) -> (..., N, M)``.

        Both operands need at least two dimensions. Leading batch axes broadcast by NumPy's
        rules, so a plain matrix can be combined with a batch on either side. Their gradients
        are summed over the axes that were broadcast.
        """
        other = _as_tensor(other)
        if self.ndim < 2 or other.ndim < 2:
            raise ValueError(
                "matmul needs operands with at least 2 dimensions, "
                f"got shapes {self.shape} and {other.shape}"
            )
        out = _make(self.data @ other.data, (self, other), "matmul")

        def _backward() -> None:
            grad_self = out.grad @ np.swapaxes(other.data, -1, -2)
            grad_other = np.swapaxes(self.data, -1, -2) @ out.grad
            self._accum(_unbroadcast(grad_self, self.shape))
            other._accum(_unbroadcast(grad_other, other.shape))

        out._backward = _backward
        return out

    def __radd__(self, other: Any) -> Tensor:
        return self + other

    def __rmul__(self, other: Any) -> Tensor:
        return self * other

    def __rsub__(self, other: Any) -> Tensor:
        return _as_tensor(other) - self

    def __rtruediv__(self, other: Any) -> Tensor:
        return _as_tensor(other) / self

    def __rmatmul__(self, other: Any) -> Tensor:
        return _as_tensor(other) @ self

    # -------------------------------------------------------------- reductions
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """Sum over ``axis`` (all axes by default)."""
        out = _make(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward() -> None:
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(np.broadcast_to(g, self.shape))

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        """Arithmetic mean over ``axis`` (all axes by default)."""
        count = self.size if axis is None else int(np.prod(np.take(self.shape, axis)))
        return self.sum(axis=axis, keepdims=keepdims) / float(count)

    def max(self, axis: int | None = None, keepdims: bool = False) -> Tensor:
        """Maximum over ``axis``. When several entries tie, the gradient is split evenly."""
        out = _make(self.data.max(axis=axis, keepdims=keepdims), (self,), "max")

        def _backward() -> None:
            peak = self.data.max(axis=axis, keepdims=True)
            mask = (self.data == peak).astype(np.float64)
            mask /= mask.sum(axis=axis, keepdims=True)
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._accum(mask * g)

        out._backward = _backward
        return out

    # ------------------------------------------------------------- elementwise
    def exp(self) -> Tensor:
        """Element-wise exponential."""
        out = _make(np.exp(self.data), (self,), "exp")

        def _backward() -> None:
            self._accum(out.data * out.grad)

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        """Element-wise natural logarithm."""
        out = _make(np.log(self.data), (self,), "log")

        def _backward() -> None:
            self._accum(out.grad / self.data)

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        """Rectified linear unit, ``max(x, 0)``."""
        out = _make(np.maximum(self.data, 0.0), (self,), "relu")

        def _backward() -> None:
            self._accum((self.data > 0.0) * out.grad)

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        """Element-wise hyperbolic tangent."""
        out = _make(np.tanh(self.data), (self,), "tanh")

        def _backward() -> None:
            self._accum((1.0 - out.data**2) * out.grad)

        out._backward = _backward
        return out

    def sigmoid(self) -> Tensor:
        """Element-wise logistic sigmoid, computed in a numerically stable way."""
        z = np.exp(-np.abs(self.data))
        value = np.where(self.data >= 0, 1.0 / (1.0 + z), z / (1.0 + z))
        out = _make(value, (self,), "sigmoid")

        def _backward() -> None:
            self._accum(out.data * (1.0 - out.data) * out.grad)

        out._backward = _backward
        return out

    # ------------------------------------------------------------- shape / view
    def reshape(self, *shape: int) -> Tensor:
        """Return a tensor with the same data viewed with a new shape."""
        out = _make(self.data.reshape(*shape), (self,), "reshape")

        def _backward() -> None:
            self._accum(out.grad.reshape(self.shape))

        out._backward = _backward
        return out

    def transpose(self, *axes: int) -> Tensor:
        """Permute axes (reverses them if none are given)."""
        perm = axes or tuple(reversed(range(self.ndim)))
        out = _make(self.data.transpose(perm), (self,), "transpose")

        def _backward() -> None:
            self._accum(out.grad.transpose(np.argsort(perm)))

        out._backward = _backward
        return out

    @property
    def T(self) -> Tensor:
        """Shorthand for ``transpose()`` with reversed axes."""
        return self.transpose()

    def __getitem__(self, index: Any) -> Tensor:
        """Basic and advanced NumPy indexing; gradients scatter back with ``np.add.at``."""
        out = _make(self.data[index], (self,), "getitem")

        def _backward() -> None:
            g = np.zeros_like(self.data)
            np.add.at(g, index, out.grad)
            self._accum(g)

        out._backward = _backward
        return out


def _as_tensor(value: Any) -> Tensor:
    return value if isinstance(value, Tensor) else Tensor(value)
