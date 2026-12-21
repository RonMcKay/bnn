# bnn

The functions and layers that make a model Bayesian, train it and deploy it. See the [user guide](../guide/building-models.md) for how they fit together.

## Converting a model

::: bnn.convert.convert

::: bnn.convert.default_prior

::: bnn.convert.default_posterior

## Layers

::: bnn.BLinear

::: bnn.BConv1d

::: bnn.BConv2d

::: bnn.BConv3d

::: bnn.BConvTranspose1d

::: bnn.BConvTranspose2d

::: bnn.BConvTranspose3d

## KL-Divergence

::: bnn.kl_divergence

::: bnn.reset_kl_divergence

## Sampling

::: bnn.mean_sampling

::: bnn.cache_samples

## Deployment

::: bnn.drop_priors

::: bnn.to_deterministic

## Bayesian tensors

::: bnn.Bayesian
    options:
      members:
        - kl_divergence
        - reset_kl_divergence
