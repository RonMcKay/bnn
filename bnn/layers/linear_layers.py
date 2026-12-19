from typing import Optional

import torch
import torch.nn.functional as F

from bnn.distributions.posteriors import VariationalDistribution
from bnn.distributions.priors import PriorDistribution

from .base import _BLayer


class BLinear(_BLayer):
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
        super().__init__(
            weight_shape=(out_features, in_features),
            bias_shape=(out_features,) if bias else None,
            weight_prior=weight_prior,
            weight_posterior=weight_posterior,
            bias_prior=bias_prior,
            bias_posterior=bias_posterior,
        )
        self.in_features = in_features
        self.out_features = out_features

    def _apply_layer(
        self, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        return F.linear(x, weight, bias)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias}"
        )
