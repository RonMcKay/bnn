# Performance

## Overhead

Every read of a Bayesian parameter goes through `torch.nn.utils.parametrize` and draws a sample. This adds a fixed cost of a few microseconds per parameter and forward pass, also with mean sampling, which matters for models with many small layers, for example on a GPU with small batches. A model deployed with `bnn.to_deterministic` has no overhead.

## torch.compile

Converted models work with `torch.compile` from torch 2.5. Older versions can not compile a tensor that the model reads several times in one forward pass from PyTorch's parametrization cache. torch 2.10 to 2.12 can only compile a model whose sampling cache is switched off with `bnn.cache_samples(model, enable=False)`, see below.

## The sampling cache

Within a forward pass, `bnn` keeps the sample of each Bayesian parameter, so that every read of the parameter and every tied parameter gets the same sample. PyTorch's parametrization cache keeps the values of further parametrizations of the parameter, such as `spectral_norm`, too.

The cache keeps every sample until the end of the forward pass. In training, autograd keeps them anyway. Without gradients, for example when predicting, a sample could be freed as soon as its layer is done with it, so the cache can need memory of up to the size of the sampled parameters. `bnn.cache_samples(model, enable=False)` switches it off. Do this only if:

- the model predicts without gradients and memory is short,
- no layer reads a Bayesian parameter twice in one forward pass, which is rare but happens for example in layers that read the weights of their submodules,
- no Bayesian parameters are tied, and the model calls no layer twice in one forward pass,
- no further parametrization of a Bayesian parameter keeps a state, as `spectral_norm` does in training.

Otherwise, the reads would get different samples.
