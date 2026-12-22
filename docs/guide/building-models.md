# Building a Bayesian model

## Converting a model

`bnn.convert` makes the parameters of any PyTorch model Bayesian. Each parameter gets a variational posterior and a prior, and every forward pass samples new values from the posterior. The modules keep their types, so this works for every PyTorch layer, also for layers such as `nn.MultiheadAttention` that read the weights of their submodules directly.

```python
import torch
from torch import nn

import bnn

model = bnn.convert(nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 3)))
```

`convert` returns a converted copy, or changes the model itself with `inplace=True`. By default, it converts all parameters except those of normalization layers. Besides PyTorch's own, these are the modules with "norm" in their class name whose parameters are all vectors or scalars, such as the `LlamaRMSNorm` of Hugging Face. `include` chooses the modules instead, for example `include=lambda name, module: name == "fc"` for a Bayesian last layer.

The rule for the normalization layers of other libraries depends on their class names. If the choice must not change when such a library does, for example because you load saved state dicts, name the layers to skip yourself:

```python
model = bnn.convert(
    model,
    include=lambda name, module: not isinstance(module, (nn.LayerNorm, MyRMSNorm)),
)
```

The padding row of an embedding with a `padding_idx` is not sampled: it stays as it is, usually zero, and does not count towards the KL-Divergence.

## Bayesian layers

`bnn.BLinear`, `bnn.BConv1d` to `bnn.BConv3d` and `bnn.BConvTranspose1d` to `bnn.BConvTranspose3d` are the PyTorch layers, converted when they are created. They take the arguments of their PyTorch layers, and `prior` and `posterior` as in `convert`.

## The posterior means

The parameter itself is the location of its posterior, for example the mean of a `DiagonalNormal`. So the posterior means start where the weights of the model are: from PyTorch's initialization for a new model, or from the trained weights for a pretrained one. To start from other means, initialize the model before converting it:

```python
model = nn.Linear(4, 3)
nn.init.normal_(model.weight, std=0.1)
model = bnn.convert(model)
```

After converting, reading `layer.weight` returns a sample, not the mean. Assigning to it sets the mean:

```python
layer = bnn.BLinear(4, 3)
layer.weight = torch.zeros(3, 4)
```

An in-place function such as `nn.init.normal_(layer.weight)` writes into the sample and leaves the mean as it is. With mean sampling, `layer.weight` is the mean itself for the posteriors of `bnn`, so in-place functions change the mean:

```python
nn.init.normal_(bnn.mean_sampling(layer).weight, std=0.1)
bnn.mean_sampling(layer, enable=False)
```

## Priors and posteriors

`prior` and `posterior` are functions that `convert` calls with the qualified name and the value of each parameter, such as `"fc.weight"`, and that return its prior or posterior. The priors in `bnn.distributions.priors` take all of their parameters explicitly. For example, a prior centered on the pretrained weights keeps a model close to them:

```python
from bnn.distributions.priors import DiagonalNormal

model = bnn.convert(model, prior=lambda name, value: DiagonalNormal(value, 0.01))
```

Without `prior`, the parameters get a mixture of two normal distributions around zero, `GaussianMixture(sigma1=1.0, sigma2=0.0025, pi=0.75)`. A narrower prior regularizes more. With little data, it can outweigh the data so much that the model does not learn.

The posteriors in `bnn.distributions.posteriors` hold all of their parameters except the location. The default posterior is a `DiagonalNormal` with standard deviations of about 0.007:

```python
from bnn.distributions.posteriors import DiagonalNormal

model = bnn.convert(
    model,
    posterior=lambda name, value: DiagonalNormal(torch.full_like(value, -4.0)),
)
```

## Sampling once per forward pass

A converted model samples each parameter once per forward pass, however often the pass reads it, and tied parameters share their sample. This also holds for a layer that the model calls several times, such as the cell of a recurrent network.

A model built from Bayesian layers without converting it samples each layer once per call of the layer. If the model calls a layer several times per forward pass, convert the model, which makes it sample the layer once per forward pass:

```python
model = bnn.convert(MyRecurrentModel())
```

## Other parametrizations

`bnn` builds on `torch.nn.utils.parametrize`, so the parameters of a converted model live in `layer.parametrizations`, for example `layer.parametrizations.weight.original` for the mean of the weight. A parameter that already has parametrizations, such as `weight_norm`, gets its posterior around their output. Parametrizations registered after converting work on the sample.
