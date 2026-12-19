import logging
from typing import Optional

import torch

from bnn.distributions.posteriors import DiagonalNormal, VariationalDistribution
from bnn.distributions.priors import GaussianMixture, PriorDistribution
from bnn.utils import kldivergence

from .core import BModule


def _default_prior() -> PriorDistribution:
    """The scale mixture prior from 'Weight Uncertainty in Neural Networks'."""
    return GaussianMixture(sigma1=0.1, sigma2=0.0005, pi=0.75)


def _default_posterior(shape: tuple[int, ...]) -> VariationalDistribution:
    return DiagonalNormal(
        mean=torch.empty(shape).normal_(0, 0.1),
        rho=torch.empty(shape).normal_(-5, 0.1),
    )


class _BLayer(BModule):
    """Base class for Bayesian layers with a weight and an optional bias.

    It holds the priors and variational posteriors of the weight and the bias,
    fills in the defaults for the ones that are not given, and implements
    `forward`: sample the weight and the bias, apply the layer with them, and add
    their KL-Divergence while training.

    A subclass only implements `_apply_layer`, the deterministic operation for a
    given weight and bias, such as `F.linear`.

    Args:
        weight_shape: Shape of the weight, as in the matching torch layer.
        bias_shape: Shape of the bias, or ``None`` for a layer without bias.
        weight_prior, weight_posterior, bias_prior, bias_posterior: The
            distributions to use. Each one that is ``None`` gets the default: the
            scale mixture prior from 'Weight Uncertainty in Neural Networks', and a
            diagonal normal posterior.
    """

    def __init__(
        self,
        weight_shape: tuple[int, ...],
        bias_shape: Optional[tuple[int, ...]],
        weight_prior: Optional[PriorDistribution] = None,
        weight_posterior: Optional[VariationalDistribution] = None,
        bias_prior: Optional[PriorDistribution] = None,
        bias_posterior: Optional[VariationalDistribution] = None,
    ):
        super().__init__()
        self.log = logging.getLogger(
            __name__[: __name__.rfind(".")] + "." + type(self).__name__
        )
        self.bias = bias_shape is not None

        # Defaults are only created for what is not given, so a given
        # distribution does not draw random numbers for a default it replaces.
        if weight_prior is None:
            weight_prior = _default_prior()
        if weight_posterior is None:
            weight_posterior = _default_posterior(weight_shape)
        if self.bias and bias_prior is None:
            bias_prior = _default_prior()
        if self.bias and bias_posterior is None:
            bias_posterior = _default_posterior(bias_shape)

        self.weight_prior = weight_prior
        self.weight_posterior = weight_posterior
        self.bias_prior = bias_prior
        self.bias_posterior = bias_posterior

    def _apply_layer(
        self, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        raise NotImplementedError

    def compute_kl_divergence(
        self, weights: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> None:
        self.kl_div = self.kl_div + kldivergence(
            self.weight_prior, self.weight_posterior, weights
        )
        if bias is not None:
            self.kl_div = self.kl_div + kldivergence(
                self.bias_prior, self.bias_posterior, bias
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.weight_posterior.sample()
        bias = self.bias_posterior.sample() if self.bias else None

        out = self._apply_layer(x, weights, bias)

        # `drop_priors` sets `compute_kl_divergence` to None.
        if self.training and self.compute_kl_divergence is not None:
            self.compute_kl_divergence(weights=weights, bias=bias)

        return out
