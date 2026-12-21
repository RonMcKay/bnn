# bnn.distributions

## Priors

`bnn.distributions.priors`: the priors take all of their parameters explicitly, for example `DiagonalNormal(weight, 0.01)` for a prior centered on pretrained weights.

::: bnn.distributions.priors.DiagonalNormal
    options:
      members: false

::: bnn.distributions.priors.Laplace
    options:
      members: false

::: bnn.distributions.priors.GaussianMixture
    options:
      members: false

::: bnn.distributions.priors.PriorDistribution

## Posteriors

`bnn.distributions.posteriors`: the posteriors hold all of their parameters except the location, which is the Bayesian tensor itself.

::: bnn.distributions.posteriors.DiagonalNormal
    options:
      members: false

::: bnn.distributions.posteriors.Uniform
    options:
      members: false

::: bnn.distributions.posteriors.VariationalDistribution
