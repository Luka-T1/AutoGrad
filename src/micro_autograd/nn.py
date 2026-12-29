"""Small neural-network building blocks on top of :class:`~micro_autograd.tensor.Tensor`."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Sequence
from typing import ClassVar, TypeVar

import numpy as np

from micro_autograd.tensor import Tensor

__all__ = [
    "MLP",
    "Dropout",
    "LayerNorm",
    "Linear",
    "Module",
    "ReLU",
    "Sequential",
    "Sigmoid",
    "Tanh",
]

M = TypeVar("M", bound="Module")


class Module:
    """Base class: anything with parameters and a ``forward`` method.

    Parameters are discovered automatically: every ``Tensor`` attribute with
    ``requires_grad=True`` and every sub-``Module`` (also inside lists/tuples).

    A module starts in training mode. ``eval()`` and ``train()`` switch the mode of the
    module and all its sub-modules.
    """

    training: bool = True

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

    def train(self: M, mode: bool = True) -> M:
        """Set training mode on this module and all sub-modules, and return ``self``."""
        self.training = mode
        for child in self._children():
            if isinstance(child, Module):
                child.train(mode)
        return self

    def eval(self: M) -> M:
        """Set evaluation mode on this module and all sub-modules, and return ``self``."""
        return self.train(False)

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


class Dropout(Module):
    """Randomly zero entries with probability ``p`` during training.

    Kept entries are scaled by ``1 / (1 - p)``, so the expected value is unchanged and the
    layer is the identity in evaluation mode.

    Args:
        p: Probability of dropping an entry, ``0 <= p < 1``.
        rng: Random generator for the masks; pass a seeded one for reproducible runs.
    """

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None) -> None:
        if not 0.0 <= p < 1.0:
            raise ValueError(f"p must satisfy 0 <= p < 1, got {p}")
        self.p = p
        self.rng = rng or np.random.default_rng()

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        return x * Tensor((self.rng.random(x.shape) < keep) / keep)


class LayerNorm(Module):
    """Normalise the last axis to zero mean and unit variance, then scale and shift.

    Args:
        features: Size of the last axis.
        eps: Added to the variance to avoid division by zero.
    """

    def __init__(self, features: int, eps: float = 1e-5) -> None:
        self.features = features
        self.eps = eps
        self.weight = Tensor(np.ones(features), requires_grad=True, name="scale")
        self.bias = Tensor(np.zeros(features), requires_grad=True, name="shift")

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.shape[-1] != self.features:
            raise ValueError(f"expected last axis of size {self.features}, got shape {x.shape}")
        centered = x - x.mean(axis=-1, keepdims=True)
        variance = (centered * centered).mean(axis=-1, keepdims=True)
        return centered / (variance + self.eps) ** 0.5 * self.weight + self.bias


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
