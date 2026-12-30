# AutoGrad

A tiny reverse-mode autograd engine on NumPy tensors, small enough to read in one sitting and complete enough to train real networks.

[![CI](https://github.com/Luka-T1/AutoGrad/actions/workflows/ci.yml/badge.svg)](https://github.com/Luka-T1/AutoGrad/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

![Decision boundary of an MLP trained with micro-autograd on two moons](docs/assets/moons_decision_boundary.png)

## Why this is interesting

Scalar autograd toys are great for the idea but stop short of anything you would call a neural network. `micro-autograd` keeps the same core idea and lifts it to **n-dimensional tensors**: broadcasting, matrix multiplication, reductions, indexing and a numerically stable softmax/cross-entropy, all differentiated by hand and **verified against finite differences**.

- One readable file (`tensor.py`) holds the entire engine. Every op is a forward value plus a small `_backward` closure.
- `nn` (Linear, LayerNorm, Dropout, MLP, ReLU/Tanh/Sigmoid), `optim` (SGD with momentum, Adam, StepLR and CosineAnnealingLR schedulers), a mini-batch `DataLoader` and losses (MSE, cross-entropy) are thin layers on top.
- A graph visualizer emits **Mermaid** or an **SVG/PNG via Matplotlib**. No Graphviz install needed.
- `gradcheck` is a public utility: test your own new op in three lines.
- Fully typed, documented, 100+ tests.

## Quick start

From a clone of the repository (Python 3.10+):

```bash
pip install -e ".[dev]"      # numpy, matplotlib, pytest, ruff
python examples/moons.py     # trains an MLP, writes docs/assets/moons_decision_boundary.png
pytest                       # runs the test suite, including finite-difference gradient checks
```

```python
import numpy as np
from micro_autograd import Tensor, nn, optim, functional as F

x = Tensor(np.random.randn(8, 2))
labels = np.array([0, 1, 0, 1, 1, 0, 0, 1])
model = nn.MLP(2, [16, 16], 2, activation="tanh")
opt = optim.Adam(model.parameters(), lr=0.02)

opt.zero_grad()
loss = F.cross_entropy(model(x), labels)
loss.backward()  # fills .grad on every parameter
opt.step()
```

Mini-batches and a learning-rate schedule:

```python
from micro_autograd.data import DataLoader, make_moons

X, y = make_moons(300)
loader = DataLoader(X, y, batch_size=32, shuffle=True, seed=0)  # drop_last=False by default
scheduler = optim.CosineAnnealingLR(opt, t_max=100)  # or optim.StepLR(opt, step_size=30, gamma=0.1)

for epoch in range(100):
    for xb, yb in loader:  # a new order every epoch
        opt.zero_grad()
        F.cross_entropy(model(Tensor(xb)), yb).backward()
        opt.step()
    scheduler.step()  # updates opt.lr
```

`DataLoader` always yields a tuple, so a single array is unpacked with `for (xb,) in loader`.

## How it works

1. A `Tensor` wraps a `float64` NumPy array, a `grad` array of the same shape and the tensors it was computed from.
2. Each operation (`+`, `@`, `tanh`, `sum`, ...) computes its output eagerly and attaches a closure that maps the output gradient to the input gradients.
3. Broadcasting is undone in the backward pass by summing gradients over the expanded axes (`_unbroadcast`).
4. `loss.backward()` topologically sorts the graph (iteratively, so deep graphs are safe) and runs the closures in reverse, *accumulating* into `.grad`.
5. Optimizers read `.grad` and update `.data` in place; `no_grad()` turns recording off for evaluation.
6. `@` multiplies over the last two axes, `(..., N, K) @ (..., K, M) -> (..., N, M)`. Leading batch axes broadcast as in NumPy, so `(B, N, D) @ (D, H)` works without a loop. Operands need at least two dimensions.
7. Modules start in training mode. `model.eval()` turns `nn.Dropout` into the identity, `model.train()` turns it back on; both apply to all sub-modules. `nn.LayerNorm(features)` normalises the last axis and behaves the same in both modes.
8. `gradcheck(fn, inputs)` perturbs every input entry by plus/minus `eps` and compares the central difference with `backward()`.

```mermaid
flowchart LR
    x["x (N,2)"] --> mm(["matmul"])
    w["W (2,H)"] --> mm
    mm --> add(["add"])
    b["b (1,H)"] --> add
    add --> act(["tanh"])
    act --> loss(["cross_entropy"])
    loss -. "backward(): dL/dW, dL/db" .-> w
```

The visualizer renders any real graph, e.g. `python examples/graph_demo.py`:

![Computation graph rendered by micro_autograd.viz](docs/assets/graph.svg)

## Results

| Experiment | Model | Result |
| --- | --- | --- |
| Two moons classification (`examples/moons.py`) | MLP 2-16-16-2, tanh, Adam, batches of 32, cosine schedule | 99.7% train / 97.3% test accuracy, 100 epochs |
| Noisy sine regression (`examples/regression.py`) | MLP 1-32-32-1, tanh, Adam | RMSE 0.027 against the noise-free curve |
| Gradient check (2-8-8-2 tanh MLP, cross-entropy) | all parameters | max abs error vs. finite differences ~1e-10 |

![Regression fit](docs/assets/regression_fit.png)

Numbers come from the fixed seeds used in the examples and run in a few seconds on a laptop CPU.

## References

- A. Karpathy, [micrograd](https://github.com/karpathy/micrograd) and the video "The spelled-out intro to neural networks and backpropagation".
- A. Griewank, A. Walther, *Evaluating Derivatives* (SIAM, 2008): reverse-mode automatic differentiation.
- D. Rumelhart, G. Hinton, R. Williams, "Learning representations by back-propagating errors", Nature, 1986.
- D. Kingma, J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015.
- K. He et al., "Delving Deep into Rectifiers", ICCV 2015 (He initialisation).

## Ideas for future work

- `conv2d` with im2col.
- Higher-order derivatives (make backward closures themselves differentiable).
- Gradient clipping.
- A PyPI package.
- Float32 / mixed-precision support and an optional `einsum` primitive.
- Interactive graph viewer (HTML) and a step-by-step "backprop animation".

## Roadmap / Releases

- **v0.1.0 (current):** Tensor engine, nn (Linear, MLP, activations), SGD/Adam, MSE/cross-entropy, `gradcheck`, Mermaid/Matplotlib graph visualizer, moons and regression examples.
- **v0.2.0 (in progress):** batched matmul (done), Dropout/LayerNorm (done), mini-batch data loading and LR schedulers (done).

## License

[MIT](LICENSE) (c) Luka Tomašević
