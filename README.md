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

**bnn** turns PyTorch models into Bayesian neural networks. Every prediction comes
with an estimate of how uncertain the model is about it, split into the noise in
the data (aleatoric) and the model's own lack of knowledge (epistemic), so you can
tell when not to trust an output.

- **Convert existing models:** `bnn.convert` makes a pretrained model Bayesian in
  one call, with priors centered on its trained weights.
- **Drop-in layers:** `BLinear`, `BConv1d`, `BConv2d`, `BConvTranspose1d` and
  `BConvTranspose2d` take the place of their PyTorch counterparts.
- **Uncertainty built in:** `predict` returns the mean prediction together with
  its aleatoric and epistemic uncertainty.
- **Ready for deployment:** switch to the posterior means for deterministic
  outputs, and drop everything that is only needed for training.
- **Tested widely:** CI tests every PyTorch minor release since 2.0, every week
  and before each release.

# Installation

```
pip install bnn-pytorch
```

`bnn-pytorch` requires Python 3.11+ and PyTorch 2.0+, and is imported as `bnn`.

# Quick start

Make the last layer of a pretrained ResNet Bayesian, fine-tune it, and see how
sure it is about its predictions:

```python
from torchvision.models import resnet18

import bnn
from bnn.distributions.priors import DiagonalNormal
from bnn.utils import BayesNetTrainer

model = bnn.convert(
    resnet18(weights="IMAGENET1K_V1"),
    include=lambda name, module: name == "fc",
    prior=lambda name, weight: DiagonalNormal(weight, 0.01),
)
trainer = BayesNetTrainer(model, learning_rate=1e-4, task="classification")

for batch_idx, (x, y) in enumerate(train_loader):
    trainer.fit(x, y, batch_idx=batch_idx, total_batches=len(train_loader))

probabilities, aleatoric, epistemic = trainer.predict(x, samples=10)
```

A high epistemic uncertainty points to inputs that are unlike the training data:
a cue to hand the decision to a human, or to collect more data of that kind.

# Usage

## Building a model

Each forward pass through a Bayesian layer samples new weights from the layer's
variational posterior. Build the model as a `BModule`, for example with
`bnn.Sequential`, so that it collects the KL-Divergence of its layers. An
existing `nn.Module` can be wrapped with `bnn.BayesNetWrapper`.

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
per batch. `predict` averages several forward passes. For classification, it
returns the mean class probabilities together with the aleatoric and epistemic
uncertainty, both normalized to [0, 1]; for regression, the mean prediction and
its standard deviation.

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

## Converting an existing model

`bnn.convert` replaces the layers of a model, for example a pretrained one, by
their Bayesian versions. The weights become the means of the posteriors, so with
mean sampling the converted model gives the same outputs. Layers without a
Bayesian version, such as normalization layers, stay as they are.

```python
from torchvision.models import resnet50

from bnn.distributions.priors import DiagonalNormal

model = bnn.convert(
    resnet50(weights="IMAGENET1K_V2"),
    prior=lambda name, weight: DiagonalNormal(weight, 0.01),
)
```

The `prior` keeps the model close to the pretrained weights; without it, the
layers get their default prior, centered at zero. To convert only some layers,
pass `include`, for example `include=lambda name, module: name == "fc"` for a
Bayesian last layer.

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

# Related projects

`bnn` learns a distribution over the weights with variational inference (Bayes
by Backprop). Other PyTorch libraries for uncertainty take different routes:

- [laplace-torch](https://pypi.org/project/laplace-torch/) fits a Laplace
  approximation after training, without changing how the model is trained.
- [Pyro](https://pypi.org/project/pyro-ppl/) is a general probabilistic
  programming language, for models beyond Bayesian layers.
- [bayesian-torch](https://pypi.org/project/bayesian-torch/) and
  [BLiTZ](https://pypi.org/project/blitz-bayesian-pytorch/) are further libraries
  of variational Bayesian layers.

# Citing bnn

If you use `bnn` in your research, please cite it. The
[`CITATION.cff`](https://github.com/RonMcKay/bnn/blob/main/CITATION.cff) file
holds the citation, and the "Cite this repository" button on the
[GitHub page](https://github.com/RonMcKay/bnn) turns it into APA or BibTeX.

# Acknowledgements

The following repositories were partly a basis for this package:

[Javier Antoran - Bayesian Neural Networks](https://github.com/JavierAntoran/Bayesian-Neural-Networks)  
[Kumar Shridhar - PyTorch Bayesian CNN](https://github.com/kumar-shridhar/PyTorch-BayesianCNN)

# Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/RonMcKay/bnn/blob/main/CONTRIBUTING.md) for how to set
up a development environment and run the checks.
