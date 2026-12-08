"""Small neural-network building blocks on top of :class:`~micro_autograd.tensor.Tensor`."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import ClassVar

import numpy as np

from micro_autograd.tensor import Tensor

__all__ = ["MLP", "Linear", "Module", "ReLU", "Sequential", "Sigmoid", "Tanh"]


class Module:
    """Base class: anything with parameters and a ``forward`` method.

    Parameters are discovered automatically: every ``Tensor`` attribute with
    ``requires_grad=True`` and every sub-``Module`` (also inside lists/tuples).
    """

    def forward(self, *args: Tensor) -> Tensor:
        raise NotImplementedError

    def __call__(self, *args: Tensor) -> Tensor:
        return self.forward(*args)

    def _children(self) -> Iterator[Tensor | Module]:
        for value in vars(self).values():
            items = value if isinstance(value, list | tuple) else [value]
            for item in items:
                if isinstance(item, Module) or (isinstance(item, Tensor) and item.requires_grad):
                    yield item

    def parameters(self) -> list[Tensor]:
        """All trainable tensors of this module and its sub-modules, without duplicates."""
        found: dict[int, Tensor] = {}
        for child in self._children():
            if isinstance(child, Module):
                found.update({id(p): p for p in child.parameters()})
            else:
                found[id(child)] = child
        return list(found.values())

    def zero_grad(self) -> None:
        """Zero the gradients of all parameters."""
        for p in self.parameters():
            p.zero_grad()

    def num_parameters(self) -> int:
        """Total number of scalar parameters."""
        return sum(p.size for p in self.parameters())


class Linear(Module):
    """Fully connected layer ``y = x @ W + b`` for inputs of shape ``(N, in_features)``.

    Weights use He-normal initialisation by default (good for ReLU); pass ``gain`` to
    rescale, e.g. ``gain=1.0`` with ``init="xavier"`` for tanh/sigmoid networks.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rng: np.random.Generator | None = None,
        init: str = "he",
    ) -> None:
        rng = rng or np.random.default_rng()
        if init == "he":
            std = np.sqrt(2.0 / in_features)
        elif init == "xavier":
            std = np.sqrt(2.0 / (in_features + out_features))
        else:
            raise ValueError("init must be 'he' or 'xavier'")
        self.weight = Tensor(
            rng.normal(0.0, std, size=(in_features, out_features)), requires_grad=True, name="W"
        )
        self.bias = Tensor(np.zeros((1, out_features)), requires_grad=True, name="b")

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight + self.bias


class ReLU(Module):
    """Element-wise ``max(x, 0)``."""

    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Tanh(Module):
    """Element-wise hyperbolic tangent."""

    def forward(self, x: Tensor) -> Tensor:
        return x.tanh()


class Sigmoid(Module):
    """Element-wise logistic sigmoid."""

    def forward(self, x: Tensor) -> Tensor:
        return x.sigmoid()


class Sequential(Module):
    """Apply modules one after another."""

    def __init__(self, *layers: Module) -> None:
        self.layers = list(layers)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class MLP(Sequential):
    """Multi-layer perceptron: ``Linear -> activation`` repeated, then a plain ``Linear``.

    Args:
        in_features: Input width.
        hidden: Widths of the hidden layers, e.g. ``[16, 16]``.
        out_features: Output width (logits / regression targets, no activation).
        activation: ``"relu"``, ``"tanh"`` or ``"sigmoid"``.
        seed: Seed for reproducible initialisation.
    """

    _ACTIVATIONS: ClassVar[dict[str, type[Module]]] = {
        "relu": ReLU,
        "tanh": Tanh,
        "sigmoid": Sigmoid,
    }

    def __init__(
        self,
        in_features: int,
        hidden: Sequence[int],
        out_features: int,
        activation: str = "relu",
        seed: int | None = 0,
    ) -> None:
        if activation not in self._ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(self._ACTIVATIONS)}")
        rng = np.random.default_rng(seed)
        init = "he" if activation == "relu" else "xavier"
        sizes = [in_features, *hidden, out_features]
        layers: list[Module] = []
        for i, (n_in, n_out) in enumerate(itertools.pairwise(sizes)):
            layers.append(Linear(n_in, n_out, rng=rng, init=init))
            if i < len(sizes) - 2:
                layers.append(self._ACTIVATIONS[activation]())
        super().__init__(*layers)
