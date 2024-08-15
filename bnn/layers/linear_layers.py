import logging
from typing import Optional

import torch
import torch.nn.functional as F

from bnn.distributions.posteriors import DiagonalNormal, VariationalDistribution
from bnn.distributions.priors import GaussianMixture, PriorDistribution
from bnn.utils import kldivergence

from .core import BModule


class BLinear(BModule):
    """Applies a bayesian linear transformation to the incoming data."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_prior: Optional[PriorDistribution] = None,
        weight_posterior: Optional[VariationalDistribution] = None,
        bias: bool = True,
        bias_prior: Optional[PriorDistribution] = None,
        bias_posterior: Optional[VariationalDistribution] = None,
    ):
        super().__init__()
        self.log = logging.getLogger(
            __name__[: __name__.rfind(".")] + "." + type(self).__name__
        )
        self.in_features = in_features
        self.out_features = out_features
        self.bias = bias
        self.weight_prior = weight_prior
        self.weight_posterior = weight_posterior
        self.bias_prior = bias_prior
        self.bias_posterior = bias_posterior
        self._init_default_distributions()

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

    def forward(self, x):
        weights = self.weight_posterior.sample()

        if self.bias:
            bias = self.bias_posterior.sample()
        else:
            bias = None

        output = F.linear(x, weights, bias)

        if self.training and self.compute_kl_divergence is not None:
            self.compute_kl_divergence(weights=weights, bias=bias)

        return output

    def _init_default_distributions(self):
        # specify default priors and variational posteriors
        dists = {
            "weight_prior": GaussianMixture(sigma1=0.1, sigma2=0.0005, pi=0.75),
            "weight_posterior": DiagonalNormal(
                mean=torch.Tensor(self.out_features, self.in_features).normal_(0, 0.1),
                rho=torch.Tensor(self.out_features, self.in_features).normal_(-5, 0.1),
            ),
        }
        if self.bias:
            dists["bias_prior"] = GaussianMixture(sigma1=0.1, sigma2=0.0005, pi=0.75)
            dists["bias_posterior"] = DiagonalNormal(
                mean=torch.Tensor(self.out_features).normal_(0, 0.1),
                rho=torch.Tensor(self.out_features).normal_(-5, 0.1),
            )

        # specify all distributions that are not given by the user
        # as the default distribution
        for d in dists:
            if getattr(self, d) is None:
                setattr(self, d, dists[d])

    def extra_repr(self):
        return "in_features={}, out_features={}, bias={}".format(
            self.in_features, self.out_features, self.bias is not None
        )
