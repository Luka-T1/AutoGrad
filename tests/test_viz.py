import matplotlib
import numpy as np

matplotlib.use("Agg")

from micro_autograd import Tensor
from micro_autograd.viz import save_graph, to_mermaid, trace


def build():
    x = Tensor([[1.0, 2.0]], requires_grad=True, name="x")
    w = Tensor([[0.5], [0.25]], requires_grad=True, name="w")
    return (x @ w).tanh() * 2.0


def test_trace_is_topological_and_complete():
    out = build()
    nodes, edges = trace(out)
    assert nodes[-1] is out
    assert {n._op for n in nodes} >= {"matmul", "tanh", "mul", ""}
    position = {id(n): i for i, n in enumerate(nodes)}
    assert all(position[id(a)] < position[id(b)] for a, b in edges)


def test_mermaid_output_lists_nodes_and_edges():
    text = to_mermaid(build())
    assert text.startswith("flowchart LR")
    assert "matmul" in text and "tanh" in text and "-->" in text
    assert text.count("-->") == 5  # x->matmul, w->matmul, matmul->tanh, tanh->mul, const->mul


def test_save_graph_writes_svg_and_png(tmp_path):
    for name in ("g.svg", "nested/g.png"):
        path = save_graph(build(), tmp_path / name)
        assert path.exists() and path.stat().st_size > 500
    assert "<svg" in (tmp_path / "g.svg").read_text(encoding="utf-8")[:400]


def test_graph_of_untracked_tensor_is_a_single_node():
    nodes, edges = trace(Tensor(np.ones(3)))
    assert len(nodes) == 1 and edges == []
