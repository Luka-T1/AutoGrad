"""Visualise the computation graph behind a tensor, without Graphviz.

Two outputs are offered:

* :func:`to_mermaid` returns Mermaid flowchart text (renders natively on GitHub).
* :func:`save_graph` / :func:`plot_graph` draw the graph with Matplotlib (PNG, SVG, ...).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from micro_autograd.tensor import Tensor

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["plot_graph", "save_graph", "to_mermaid", "trace"]


def trace(root: Tensor) -> tuple[list[Tensor], list[tuple[Tensor, Tensor]]]:
    """Collect all tensors reachable from ``root`` and the ``(input, output)`` edges.

    Nodes are returned in topological order (inputs first, ``root`` last).
    """
    order: list[Tensor] = []
    edges: list[tuple[Tensor, Tensor]] = []
    visited: set[int] = set()
    stack: list[tuple[Tensor, bool]] = [(root, False)]
    while stack:
        node, expanded = stack.pop()
        if expanded:
            order.append(node)
        elif id(node) not in visited:
            visited.add(id(node))
            stack.append((node, True))
            for child in node._prev:  # edge: input -> output
                edges.append((child, node))
                stack.append((child, False))
    return order, edges


def _label(node: Tensor, show_grad: bool) -> str:
    title = node.name or node._op or ("param" if node.requires_grad else "const")
    if node.name and node._op:
        title = f"{node.name} = {node._op}"
    lines = [title, str(tuple(node.shape))]
    if node.size == 1:
        lines.append(f"value {node.item():.4g}")
        if show_grad and node.requires_grad:
            lines.append(f"grad {float(node.grad.item()):.4g}")
    return "\n".join(lines)


def to_mermaid(root: Tensor, show_grad: bool = False, direction: str = "LR") -> str:
    """Return a Mermaid ``flowchart`` describing the graph that produced ``root``.

    Paste the result into a ```mermaid code block (GitHub, GitLab, Obsidian, ...).
    """
    nodes, edges = trace(root)
    ids = {id(n): f"n{i}" for i, n in enumerate(nodes)}
    out = [f"flowchart {direction}"]
    for n in nodes:
        text = _label(n, show_grad).replace("\n", "<br/>")
        shape = ("([", "])") if n._op else ("[", "]")
        out.append(f'    {ids[id(n)]}{shape[0]}"{text}"{shape[1]}')
    out.extend(f"    {ids[id(a)]} --> {ids[id(b)]}" for a, b in edges)
    return "\n".join(out)


def _levels(nodes: list[Tensor]) -> dict[int, int]:
    level: dict[int, int] = {}
    for n in nodes:  # topological order guarantees parents are placed first
        level[id(n)] = 1 + max((level[id(c)] for c in n._prev), default=-1)
    return level


def plot_graph(root: Tensor, ax: Axes | None = None, show_grad: bool = False) -> Figure:
    """Draw the computation graph left-to-right with Matplotlib and return the figure."""
    import matplotlib.pyplot as plt

    nodes, edges = trace(root)
    level = _levels(nodes)
    columns: dict[int, list[Tensor]] = {}
    for n in nodes:
        columns.setdefault(level[id(n)], []).append(n)
    pos: dict[int, tuple[float, float]] = {}
    for lv, members in columns.items():
        for row, n in enumerate(members):
            pos[id(n)] = (lv * 2.6, -(row - (len(members) - 1) / 2) * 1.5)

    if ax is None:
        width = 2.6 * len(columns) + 1.0
        height = 1.5 * max(len(m) for m in columns.values()) + 0.8
        fig, ax = plt.subplots(figsize=(width, height))
    else:
        fig = ax.figure  # type: ignore[assignment]

    for src, dst in edges:
        ax.annotate(
            "",
            xy=pos[id(dst)],
            xytext=pos[id(src)],
            arrowprops={"arrowstyle": "-|>", "color": "#6b7280", "shrinkA": 30, "shrinkB": 34},
        )
    for n in nodes:
        x, y = pos[id(n)]
        color = "#fde68a" if n.requires_grad and not n._op else "#dbeafe" if n._op else "#e5e7eb"
        ax.text(
            x,
            y,
            _label(n, show_grad),
            ha="center",
            va="center",
            fontsize=8,
            family="monospace",
            bbox={"boxstyle": "round,pad=0.4", "fc": color, "ec": "#374151"},
        )
    ax.set_xlim(-1.4, max(x for x, _ in pos.values()) + 1.4)
    ys = [y for _, y in pos.values()]
    ax.set_ylim(min(ys) - 1.0, max(ys) + 1.0)
    ax.axis("off")
    return fig


def save_graph(root: Tensor, path: str | Path, show_grad: bool = False) -> Path:
    """Render the graph to ``path``; the extension (``.png``, ``.svg``, ...) picks the format."""
    import matplotlib.pyplot as plt

    fig = plot_graph(root, show_grad=show_grad)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    return path
