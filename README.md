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

`bnn` provides Bayesian versions of the PyTorch layers: `BLinear`, `BConv1d`,
`BConv2d`, `BConvTranspose1d` and `BConvTranspose2d`. Each forward pass samples
new weights from the layer's variational posterior. Build the model as a
`BModule`, for example with `bnn.Sequential`, so that it collects the
KL-Divergence of its layers. An existing `nn.Module` can be wrapped with
`bnn.BayesNetWrapper`.

```python
from torch import nn

import bnn

model = bnn.Sequential(
    bnn.BLinear(4, 32),
    nn.ReLU(),
    bnn.BLinear(32, 3),
)
```

## Training and prediction

`BayesNetTrainer` minimizes the likelihood cost plus the KL-Divergence, weighted
per batch. `predict` averages several forward passes and returns, for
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
model.mean_sampling()  # use the posterior means
model.mean_sampling(enable=False)  # sample random weights again
```

To prepare a model for deployment, drop what is only needed for random sampling
and for training. This enables mean sampling for good and can not be undone:

```python
model = model.drop_unused_parameters().drop_priors().eval()
```

Like `train()` and `eval()`, `mean_sampling()`, `drop_unused_parameters()` and
`drop_priors()` return the model, so calls can be chained.

## Converting an existing model

`bnn.convert` replaces the `nn.Linear`, `nn.Conv1d`, `nn.Conv2d`,
`nn.ConvTranspose1d` and `nn.ConvTranspose2d` layers of a model, for example a
pretrained one, by their Bayesian versions. The weights become the means of the
posteriors, so with mean sampling the converted model gives the same outputs.
Other modules, such as normalization layers and `nn.MultiheadAttention`, stay as
they are.

```python
from torchvision.models import resnet50

from bnn.distributions.priors import DiagonalNormal

model = bnn.convert(
    resnet50(weights="IMAGENET1K_V2"),
    prior=lambda weight: DiagonalNormal(weight, 0.01),
)
```

The `prior` keeps the model close to the pretrained weights; without it, the
layers get their default prior, centered at zero. To convert only some layers,
pass `include`, for example `include=lambda name, module: name == "fc"` for a
Bayesian last layer.

# Acknowledgements

The following repositories were partly a basis for this package:

[Javier Antoran - Bayesian Neural Networks](https://github.com/JavierAntoran/Bayesian-Neural-Networks)  
[Kumar Shridhar - PyTorch Bayesian CNN](https://github.com/kumar-shridhar/PyTorch-BayesianCNN)

# Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/RonMcKay/bnn/blob/main/CONTRIBUTING.md) for how to set
up a development environment and run the checks.
