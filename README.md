<div align="center">

<img src="https://raw.githubusercontent.com/RonMcKay/bnn/main/.github/assets/banner.webp" alt="bnn: Bayesian neural networks for PyTorch" width="100%">

[![PyPI](https://img.shields.io/pypi/v/bnn-pytorch?label=PyPI&color=8b5cf6)](https://pypi.org/project/bnn-pytorch/)
[![Downloads](https://img.shields.io/pepy/dt/bnn-pytorch)](https://pepy.tech/projects/bnn-pytorch)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://pypi.org/project/bnn-pytorch/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)

[![CI](https://github.com/RonMcKay/bnn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RonMcKay/bnn/actions/workflows/ci.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/RonMcKay/bnn/branch/main/graph/badge.svg)](https://codecov.io/gh/RonMcKay/bnn)
[![License](https://img.shields.io/github/license/RonMcKay/bnn?label=license)](https://github.com/RonMcKay/bnn/blob/main/LICENSE)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-d7ff64)](https://docs.astral.sh/ruff/)

</div>

An implementation of bayesian neural networks which I use for research purposes.

# Installation

```
pip install bnn-pytorch
```

`bnn-pytorch` requires Python 3.11+ and PyTorch 2.0+, and is imported as `bnn`.

# Usage

`bnn` makes the parameters of a model Bayesian: each one gets a variational
posterior and a prior, and every forward pass samples new weights. The modules
keep their types, so this works for every PyTorch layer.

`bnn.convert` does this for an existing model, for example a pretrained one.
The weights become the means of the posteriors, so with mean sampling the
converted model gives the same outputs. Normalization layers stay as they are.

```python
from torchvision.models import resnet50

import bnn
from bnn.distributions.priors import DiagonalNormal

model = bnn.convert(
    resnet50(weights="IMAGENET1K_V2"),
    prior=lambda name, value: DiagonalNormal(value, 0.01),
)
```

The `prior` keeps the model close to the pretrained weights; without it, the
parameters get the default prior, centered at zero. To convert only some layers,
pass `include`, for example `include=lambda name, module: name == "fc"` for a
Bayesian last layer. `posterior` chooses the posteriors in the same way.

For a model built from scratch, `bnn` also provides Bayesian versions of the
PyTorch layers: `BLinear`, `BConv1d`, `BConv2d`, `BConv3d`, `BConvTranspose1d`,
`BConvTranspose2d` and `BConvTranspose3d`. They take the arguments of their
PyTorch layers and can be combined with any other module:

```python
from torch import nn

model = nn.Sequential(
    bnn.BLinear(4, 32),
    nn.ReLU(),
    bnn.BLinear(32, 3),
)
```

## Training and prediction

The loss is the likelihood cost plus the KL-Divergence of the posteriors from
the priors, `bnn.kl_divergence(model)`. It is computed in closed form where
`torch.distributions` has one, and otherwise estimated from the forward passes
in training mode since the last call.

`BayesNetTrainer` minimizes this loss, with the KL-Divergence weighted per
batch. `predict` averages several forward passes and returns, for
classification, the mean class probabilities together with the aleatoric and
epistemic uncertainty.

```python
from bnn.utils import BayesNetTrainer

trainer = BayesNetTrainer(model, learning_rate=1e-3, task="classification")

for epoch in range(10):
    for batch_idx, (x, y) in enumerate(train_loader):
        trainer.fit(x, y, batch_idx=batch_idx, total_batches=len(train_loader))

probabilities, aleatoric, epistemic = trainer.predict(x, samples=10)
```

`batch_idx` starts at 0. See
[`bnn/examples/fully_bayesian.py`](https://github.com/RonMcKay/bnn/blob/main/bnn/examples/fully_bayesian.py)
for a complete example.

## Mean sampling and deployment

With mean sampling, every forward pass uses the posterior means instead of
random weights, which makes the model deterministic:

```python
bnn.mean_sampling(model)  # use the posterior means
bnn.mean_sampling(model, enable=False)  # sample random weights again
```

There are two ways to deploy a trained model. To keep sampling, for example to
estimate uncertainties, drop the priors, which are only needed for training:

```python
model = bnn.drop_priors(model).eval()
```

If the model was Bayesian only for the regularization in training,
`bnn.to_deterministic` replaces every Bayesian parameter by its posterior mean.
The result is the plain PyTorch model, whose state dict fits the original
architecture:

```python
model = bnn.to_deterministic(model).eval()
```

## Saving and loading

A Bayesian model can not be pickled, so `torch.save(model)` fails. Save its
state dict instead, and load it into a model that was converted or built in the
same way:

```python
import torch

torch.save(model.state_dict(), "model.pt")
model.load_state_dict(torch.load("model.pt"))
```

# Acknowledgements

The following repositories were partly a basis for this package:

[Javier Antoran - Bayesian Neural Networks](https://github.com/JavierAntoran/Bayesian-Neural-Networks)  
[Kumar Shridhar - PyTorch Bayesian CNN](https://github.com/kumar-shridhar/PyTorch-BayesianCNN)

# Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/RonMcKay/bnn/blob/main/CONTRIBUTING.md) for how to set
up a development environment and run the checks.
