"""Fit a noisy sine curve with a small tanh MLP (mean squared error + Adam).

Run:  python examples/regression.py       (writes docs/assets/regression_fit.png)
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
from micro_autograd.data import make_sine
from micro_autograd.nn import MLP
from micro_autograd.optim import Adam


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=800)
    parser.add_argument("--out", type=Path, default=Path("docs/assets/regression_fit.png"))
    args = parser.parse_args()

    x, y = make_sine(80, noise=0.1, seed=0)
    model = MLP(1, [32, 32], 1, activation="tanh", seed=0)
    opt = Adam(model.parameters(), lr=0.01)
    for epoch in range(args.epochs):
        opt.zero_grad()
        loss = F.mse_loss(model(Tensor(x)), y)
        loss.backward()
        opt.step()
        if epoch % 100 == 0 or epoch == args.epochs - 1:
            print(f"epoch {epoch:4d}  mse {loss.item():.5f}")

    grid = np.linspace(-np.pi, np.pi, 300).reshape(-1, 1)
    with no_grad():
        pred = model(Tensor(grid)).data
    rmse = float(np.sqrt(np.mean((pred - np.sin(grid)) ** 2)))
    print(f"RMSE against the noise-free sine: {rmse:.4f}")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(x, y, s=18, color="#6b7280", label="noisy samples")
    ax.plot(grid, np.sin(grid), "--", color="black", label="true sin(x)")
    ax.plot(grid, pred, color="#dc2626", linewidth=2, label="MLP 1-32-32-1")
    ax.set_title(f"Regression with micro-autograd (RMSE {rmse:.3f})")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
