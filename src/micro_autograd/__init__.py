"""micro-autograd: a tiny reverse-mode autograd engine on NumPy tensors."""

from micro_autograd import functional, nn, optim
from micro_autograd.gradcheck import gradcheck
from micro_autograd.tensor import Tensor, is_grad_enabled, no_grad

__version__ = "0.2.0"

__all__ = [
    "Tensor",
    "__version__",
    "functional",
    "gradcheck",
    "is_grad_enabled",
    "nn",
    "no_grad",
    "optim",
]
