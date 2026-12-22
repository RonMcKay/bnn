<div align="center">

<img src="https://raw.githubusercontent.com/RonMcKay/bnn/main/.github/assets/banner.webp" alt="bnn: Bayesian neural networks for PyTorch" width="100%">

[![PyPI](https://img.shields.io/pypi/v/bnn-pytorch?label=PyPI&color=8b5cf6)](https://pypi.org/project/bnn-pytorch/)
[![Downloads](https://img.shields.io/pepy/dt/bnn-pytorch)](https://pepy.tech/projects/bnn-pytorch)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://pypi.org/project/bnn-pytorch/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Docs](https://img.shields.io/badge/docs-ronmckay.github.io%2Fbnn-a78bfa)](https://ronmckay.github.io/bnn/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25501875-1682d4)](https://doi.org/10.5281/zenodo.25501875)

[![CI](https://github.com/RonMcKay/bnn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RonMcKay/bnn/actions/workflows/ci.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/RonMcKay/bnn/branch/main/graph/badge.svg)](https://codecov.io/gh/RonMcKay/bnn)
[![License](https://img.shields.io/github/license/RonMcKay/bnn?label=license)](https://github.com/RonMcKay/bnn/blob/main/LICENSE)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-d7ff64)](https://docs.astral.sh/ruff/)

</div>

<!-- --8<-- [start:intro] -->
**bnn** turns PyTorch models into Bayesian neural networks. Every prediction comes with an estimate of how uncertain the model is about it, split into the noise in the data (aleatoric) and the model's own lack of knowledge (epistemic), so you can tell when not to trust an output.

- **Convert existing models:** `bnn.convert` makes a pretrained model Bayesian in one call, with priors centered on its trained weights.
- **Drop-in layers:** Bayesian versions of the linear and convolutional layers take the place of their PyTorch counterparts.
- **Uncertainty built in:** `predict` returns the mean prediction together with its aleatoric and epistemic uncertainty.
- **Ready for deployment:** drop what is only needed for training, and optionally the random sampling, for a smaller, deterministic model.
- **Tested widely:** CI tests every PyTorch minor release since 2.1.

<!-- --8<-- [end:intro] -->

# Installation

<!-- --8<-- [start:installation] -->
```
pip install bnn-pytorch
```

`bnn-pytorch` requires Python 3.11+ and PyTorch 2.1+, and is imported as `bnn`.

<!-- --8<-- [end:installation] -->

# Quick start

<!-- --8<-- [start:quick-start] -->
Make the last layer of a pretrained ResNet Bayesian, fine-tune it, and see how sure it is about its predictions:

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

A high epistemic uncertainty points to inputs that are unlike the training data: a cue to hand the decision to a human, or to collect more data of that kind.

<!-- --8<-- [end:quick-start] -->

# Usage

The [documentation](https://ronmckay.github.io/bnn/) has the full user guide and the API reference.

## Building a model

Build the model from the Bayesian layers, which take the arguments of their PyTorch counterparts and combine with any other module. Each call of a Bayesian layer samples new weights from its variational posterior.

```python
from torch import nn

import bnn

model = nn.Sequential(
    bnn.BLinear(4, 32),
    nn.ReLU(),
    bnn.BLinear(32, 3),
)
```

If the model calls a layer several times per forward pass, as a recurrent network does, `model = bnn.convert(model)` makes it sample the layer once per forward pass.

## Training and prediction

`BayesNetTrainer` minimizes the likelihood cost plus the KL-Divergence, weighted per batch. `predict` averages several forward passes. For classification, it returns the mean class probabilities together with the aleatoric and epistemic uncertainty, both normalized to [0, 1]; for regression, the mean prediction and its epistemic uncertainty, as a standard deviation. With a network that also predicts the noise in the data, `regression_uncertainty` returns [both kinds for regression](https://ronmckay.github.io/bnn/latest/guide/training/#regression), too.

```python
from bnn.utils import BayesNetTrainer

trainer = BayesNetTrainer(model, learning_rate=1e-3, task="classification")

for epoch in range(10):
    for batch_idx, (x, y) in enumerate(train_loader):
        trainer.fit(x, y, batch_idx=batch_idx, total_batches=len(train_loader))

probabilities, aleatoric, epistemic = trainer.predict(x, samples=10)
```

`batch_idx` starts at 0. The trainer is optional: Bayesian models also train in [your own loop, with PyTorch Lightning or with the Hugging Face `Trainer`](https://ronmckay.github.io/bnn/latest/guide/training/). Two example notebooks, which also run on Colab, show [the uncertainty in regression](https://ronmckay.github.io/bnn/latest/examples/regression/) and [how a converted ResNet detects unfamiliar images](https://ronmckay.github.io/bnn/latest/examples/out-of-distribution/).

## Converting an existing model

`bnn.convert` makes the parameters of any model Bayesian, for example of a pretrained one. The layers keep their types, so this works for every PyTorch layer. The weights become the means of the posteriors, so with mean sampling the converted model gives the same outputs. Normalization layers stay as they are.

```python
from torchvision.models import resnet50

from bnn.distributions.priors import DiagonalNormal

model = bnn.convert(
    resnet50(weights="IMAGENET1K_V2"),
    prior=lambda name, weight: DiagonalNormal(weight, 0.01),
)
```

The `prior` keeps the model close to the pretrained weights; without it, the parameters get the default prior, centered at zero. To convert only some layers, pass `include`, for example `include=lambda name, module: name == "fc"` for a Bayesian last layer.

## Mean sampling and deployment

With mean sampling, every forward pass uses the posterior means instead of random weights, which makes the model deterministic:

```python
bnn.mean_sampling(model)  # use the posterior means
bnn.mean_sampling(model, enable=False)  # sample random weights again
```

The priors are only needed for training, so a deployed model can always drop them:

```python
model = bnn.drop_priors(model).eval()
```

If the deployed model should be deterministic, it can also become the plain PyTorch model with the posterior means as weights. This makes the model smaller and faster, but it can no longer quantify its uncertainty, and this can not be undone.

```python
model = bnn.to_deterministic(model).eval()
```

Save and load a Bayesian model with its state dict: `torch.save(model)` does not work for it.

# Citing bnn

If you use `bnn` in your research, please cite it. Every release is archived on [Zenodo](https://doi.org/10.5281/zenodo.25501875) with its own DOI, so you can cite the version you used. The [`CITATION.cff`](https://github.com/RonMcKay/bnn/blob/main/CITATION.cff) file holds the citation, and the "Cite this repository" button on the [GitHub page](https://github.com/RonMcKay/bnn) turns it into APA or BibTeX.

# Acknowledgements

The following repositories were partly a basis for this package:

[Javier Antoran - Bayesian Neural Networks](https://github.com/JavierAntoran/Bayesian-Neural-Networks)  
[Kumar Shridhar - PyTorch Bayesian CNN](https://github.com/kumar-shridhar/PyTorch-BayesianCNN)

# Contributing

Contributions are welcome. See [CONTRIBUTING.md](https://github.com/RonMcKay/bnn/blob/main/CONTRIBUTING.md) for how to set up a development environment and run the checks.
