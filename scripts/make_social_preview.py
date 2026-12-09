"""Generate docs/assets/social-preview.png (1280x640) for the repository."""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

NAME = "micro-autograd"
DESCRIPTION = (
    "A tiny reverse-mode autograd engine on NumPy tensors, with a small nn module, "
    "optimizers and a graph visualizer."
)
BG = "#0d1117"
FG = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
ORANGE = "#d29922"
PURPLE = "#bc8cff"
EDGE = "#30363d"

OUT = Path(__file__).resolve().parent.parent / "docs" / "assets" / "social-preview.png"


def draw_graph(ax: plt.Axes) -> None:
    """Computation graph for loss = relu(w * x + b) ** 2, with values and gradients."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.set_aspect("equal")
    ax.axis("off")
    nodes = {
        "x": (0.9, 4.9, BLUE, "x\n2.0", "grad 1.5"),
        "w": (0.9, 3.0, BLUE, "w\n0.5", "grad 6.0"),
        "b": (0.9, 1.1, BLUE, "b\n0.5", "grad 3.0"),
        "mul": (3.5, 4.0, ORANGE, "*", ""),
        "add": (5.5, 2.4, ORANGE, "+", ""),
        "relu": (7.3, 2.4, PURPLE, "relu", ""),
        "loss": (9.2, 2.4, GREEN, "loss\n2.25", ""),
    }
    edges = [
        ("x", "mul"),
        ("w", "mul"),
        ("mul", "add"),
        ("b", "add"),
        ("add", "relu"),
        ("relu", "loss"),
    ]
    radius = 0.62
    for src, dst in edges:
        x0, y0 = nodes[src][:2]
        x1, y1 = nodes[dst][:2]
        ax.add_patch(
            FancyArrowPatch(
                (x0, y0),
                (x1, y1),
                arrowstyle="-|>",
                mutation_scale=16,
                color=MUTED,
                lw=1.8,
                shrinkA=radius * 36,
                shrinkB=radius * 36,
                zorder=1,
            )
        )
    for x, y, color, label, grad in nodes.values():
        ax.add_patch(Circle((x, y), radius, facecolor=BG, edgecolor=color, lw=2.6, zorder=2))
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            color=FG,
            fontsize=13,
            family="monospace",
            zorder=3,
            linespacing=1.15,
        )
        if grad:
            ax.text(
                x,
                y - radius - 0.32,
                grad,
                ha="center",
                va="center",
                color=color,
                fontsize=10.5,
                family="monospace",
            )
    ax.text(5.0, 5.7, "forward: values", ha="center", color=MUTED, fontsize=11, family="monospace")
    ax.text(
        5.0, 0.35, "backward: gradients", ha="center", color=MUTED, fontsize=11, family="monospace"
    )


def main() -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor=BG)
    fig.text(0.06, 0.80, NAME, color=FG, fontsize=50, fontweight="bold", va="center")
    fig.add_artist(
        FancyBboxPatch(
            (0.062, 0.675),
            0.07,
            0.008,
            boxstyle="square,pad=0",
            transform=fig.transFigure,
            facecolor=BLUE,
            edgecolor="none",
        )
    )
    fig.text(
        0.06,
        0.58,
        "\n".join(textwrap.wrap(DESCRIPTION, 36)),
        color=MUTED,
        fontsize=19,
        va="top",
        linespacing=1.45,
    )
    graph_ax = fig.add_axes([0.5, 0.04, 0.47, 0.62])
    draw_graph(graph_ax)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100, facecolor=BG)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
