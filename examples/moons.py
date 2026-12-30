"""Train an MLP on the two-moons dataset and plot its decision boundary.

Run:  python examples/moons.py            (writes docs/assets/moons_decision_boundary.png)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from micro_autograd import Tensor, no_grad
from micro_autograd import functional as F
from micro_autograd.data import DataLoader, make_moons
from micro_autograd.nn import MLP
from micro_autograd.optim import Adam, CosineAnnealingLR


def accuracy(model: MLP, X: np.ndarray, y: np.ndarray) -> float:
    with no_grad():
        return float((model(Tensor(X)).data.argmax(axis=1) == y).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("docs/assets/moons_decision_boundary.png"))
    args = parser.parse_args()

    X, y = make_moons(300, noise=0.2, seed=0)
    X_test, y_test = make_moons(300, noise=0.2, seed=1)
    model = MLP(2, [16, 16], 2, activation="tanh", seed=0)
    loader = DataLoader(X, y, batch_size=args.batch_size, shuffle=True, seed=0)
    opt = Adam(model.parameters(), lr=0.02)
    scheduler = CosineAnnealingLR(opt, t_max=args.epochs)

    losses = []
    for epoch in range(args.epochs):
        lr = opt.lr
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = F.cross_entropy(model(Tensor(xb)), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        scheduler.step()
        losses.append(total / len(X))
        if epoch % 20 == 0 or epoch == args.epochs - 1:
            print(
                f"epoch {epoch:4d}  lr {lr:.4f}  loss {losses[-1]:.4f}  "
                f"train acc {accuracy(model, X, y):.3f}"
            )
    train_acc, test_acc = accuracy(model, X, y), accuracy(model, X_test, y_test)
    print(f"final: train acc {train_acc:.3f}, test acc {test_acc:.3f}")

    # Decision boundary: probability of class 1 on a dense grid.
    gx, gy = np.meshgrid(np.linspace(-1.8, 2.8, 250), np.linspace(-1.6, 2.1, 250))
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
    with no_grad():
        p1 = F.softmax(model(Tensor(grid)), axis=1).data[:, 1].reshape(gx.shape)

    fig, (ax, ax_loss) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [3, 2]})
    ax.contourf(gx, gy, p1, levels=np.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.75)
    ax.contour(gx, gy, p1, levels=[0.5], colors="black", linewidths=1.5)
    ax.scatter(*X.T, c=y, cmap="RdBu_r", edgecolors="black", linewidths=0.6, s=22)
    ax.set_title(f"MLP 2-16-16-2 (tanh) on two moons\ntrain {train_acc:.1%} / test {test_acc:.1%}")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax_loss.plot(losses, color="#1d4ed8")
    ax_loss.set_title("Mini-batch loss (Adam, cosine lr)")
    ax_loss.set_xlabel("epoch")
    ax_loss.grid(alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
