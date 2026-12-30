# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-30

### Added

- `Tensor.__matmul__` accepts operands with two or more dimensions and broadcasts the leading
  batch axes by NumPy's rules.
- `nn.Dropout` with inverted scaling and `nn.LayerNorm` over the last axis.
- `Module.train()` and `Module.eval()`, applied to all sub-modules.
- `data.DataLoader` for aligned mini-batches over one or more arrays, with seeded shuffling and
  `drop_last`.
- `optim.StepLR` and `optim.CosineAnnealingLR` learning-rate schedulers.

### Changed

- The moons example trains on mini-batches with a cosine schedule.

## [0.1.0] - 2026-12-09

### Added

- `Tensor` with reverse-mode autograd: broadcasting, matmul, reductions, elementwise functions,
  shape ops and indexing.
- `gradcheck`, a finite-difference gradient checker.
- `nn` (`Linear`, `MLP`, ReLU/Tanh/Sigmoid), SGD with momentum and Adam, MSE and cross-entropy
  losses.
- Computation-graph visualizer with Mermaid and Matplotlib output (no Graphviz needed).
- Synthetic datasets and examples: two moons, regression and graph visualization.
- Test suite with finite-difference gradient checks, and CI running ruff and pytest.

### Changed

- Supports Python 3.10+ with `numpy>=1.24,<3`.
