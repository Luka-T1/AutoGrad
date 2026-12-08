"""Build a tiny expression, back-propagate, and render its computation graph.

Run:  python examples/graph_demo.py       (writes docs/assets/graph.svg, prints Mermaid)
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

from micro_autograd import Tensor
from micro_autograd.viz import save_graph, to_mermaid


def main() -> None:
    x = Tensor([[1.0, -2.0]], requires_grad=True, name="x")
    w = Tensor([[0.5], [0.3]], requires_grad=True, name="w")
    b = Tensor([[0.1]], requires_grad=True, name="b")
    loss = ((x @ w + b).tanh() - 0.5) ** 2
    loss.name = "loss"
    loss.backward()

    print(to_mermaid(loss, show_grad=True))
    print("dloss/dw =", w.grad.ravel())
    print(f"saved {save_graph(loss, 'docs/assets/graph.svg', show_grad=True)}")


if __name__ == "__main__":
    main()
