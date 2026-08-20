<div align="center">

[![CI](https://github.com/RonMcKay/bnn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RonMcKay/bnn/actions/workflows/ci.yml?query=branch%3Amain) [![Coverage](https://codecov.io/gh/RonMcKay/bnn/branch/main/graph/badge.svg)](https://codecov.io/gh/RonMcKay/bnn)

[![](https://img.shields.io/badge/code%20style-ruff-d7ff64)](https://docs.astral.sh/ruff/) ![](https://img.shields.io/github/license/RonMcKay/bnn?label=license)

</div>

An implementation of bayesian neural networks which I use for research purposes.

# Installation

```
pip install bnn-pytorch
```

`bnn-pytorch` requires Python 3.11 or newer and is imported as `bnn`.

The following repositories were partly a basis for this package:

[Javier Antoran - Bayesian Neural Networks](https://github.com/JavierAntoran/Bayesian-Neural-Networks)  
[Kumar Shridhar - PyTorch Bayesian CNN](https://github.com/kumar-shridhar/PyTorch-BayesianCNN)

# Development

If you want to work on this repository, clone it (or your fork)

```
git clone https://github.com/RonMcKay/bnn.git
```

and install it using [uv](https://docs.astral.sh/uv/)

```
uv sync
```

Run the checks locally with:

```
make test
```

This runs Ruff formatting/linting and the unit tests with a minimum 95% coverage requirement for the reusable `bnn` package. The `bnn/examples` modules are reviewed and smoke-tested separately, but are excluded from that coverage threshold.

The coverage badge is provided by Codecov. Enable this repository in Codecov
once, create a repository upload token, and add it as the GitHub Actions secret
`CODECOV_TOKEN`. The CI workflow uses this secret to upload coverage reports.

Check the fully Bayesian example against the current public APIs without running its full training loop with:

```
make example-smoke
```

Please make all your pull requests against `main`.
