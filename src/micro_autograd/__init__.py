"""micro-autograd: a tiny reverse-mode autograd engine on NumPy tensors."""

__version__ = "0.1.0"

from micro_autograd.tensor import Tensor, is_grad_enabled, no_grad

__all__ = ["Tensor", "__version__", "is_grad_enabled", "no_grad"]
