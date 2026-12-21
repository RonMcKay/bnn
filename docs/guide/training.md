# Training

The loss of a Bayesian neural network is the likelihood cost plus the KL-Divergence of the posteriors from the priors. `BayesNetTrainer` minimizes it and weights the KL-Divergence per batch.

## The KL-Divergence

`bnn.kl_divergence(model)` returns the KL-Divergence of all Bayesian parameters of a model. Where `torch.distributions` has a closed form, it is computed from the parameters, without a forward pass.

Otherwise, for example with the default mixture prior, it is a Monte Carlo estimate from the samples of the forward passes in training mode, averaged over these passes. Several forward passes before computing the KL-Divergence, for example for gradient accumulation, all count. The estimate can be computed as often as needed and stays the same until the next forward pass in training mode starts a new one. Forward passes in eval mode do not count.

A forward pass in training mode that should not count, for example of a batch that is skipped, can be discarded with `bnn.reset_kl_divergence(model)`.
