import numpy as np

from micro_autograd import Tensor, no_grad
from micro_autograd import functional as F
from micro_autograd.data import DataLoader, make_moons, make_sine
from micro_autograd.nn import MLP
from micro_autograd.optim import SGD, Adam, CosineAnnealingLR


def test_moons_dataset_shape_and_balance():
    X, y = make_moons(100, seed=3)
    assert X.shape == (100, 2) and set(np.unique(y)) == {0, 1} and y.sum() == 50


def test_mlp_learns_moons():
    X, y = make_moons(200, noise=0.15, seed=0)
    model = MLP(2, [16, 16], 2, activation="tanh", seed=0)
    opt = Adam(model.parameters(), lr=0.02)
    first = None
    for _ in range(200):
        opt.zero_grad()
        loss = F.cross_entropy(model(Tensor(X)), y)
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    with no_grad():
        acc = (model(Tensor(X)).data.argmax(axis=1) == y).mean()
    assert loss.item() < first / 4 and acc > 0.95


def test_mlp_learns_moons_with_mini_batches():
    X, y = make_moons(200, noise=0.15, seed=0)
    model = MLP(2, [16, 16], 2, activation="tanh", seed=0)
    loader = DataLoader(X, y, batch_size=32, shuffle=True, seed=0)
    opt = Adam(model.parameters(), lr=0.02)
    scheduler = CosineAnnealingLR(opt, t_max=40)
    for _ in range(40):
        for xb, yb in loader:
            opt.zero_grad()
            F.cross_entropy(model(Tensor(xb)), yb).backward()
            opt.step()
        scheduler.step()
    with no_grad():
        acc = (model(Tensor(X)).data.argmax(axis=1) == y).mean()
    assert acc > 0.95


def test_mlp_regresses_sine_with_sgd_momentum():
    x, y = make_sine(60, noise=0.05, seed=0)
    model = MLP(1, [24], 1, activation="tanh", seed=0)
    opt = SGD(model.parameters(), lr=0.05, momentum=0.9)
    for _ in range(600):
        opt.zero_grad()
        F.mse_loss(model(Tensor(x)), y).backward()
        opt.step()
    with no_grad():
        mse = F.mse_loss(model(Tensor(x)), y).item()
    assert mse < 0.02
