try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

import torch
from torch import nn

from bnn.distributions.posteriors import DiagonalNormal, VariationalDistribution
from bnn.distributions.priors import DiagonalNormal as PriorNormal
from bnn.distributions.priors import PriorDistribution
from bnn.layers.core import BModule

BATCH_WEIGHT_TYPE = Literal["uniform", "blundell"]


def batch_weight(
    batch_idx: int,
    total_batches: int,
    method: BATCH_WEIGHT_TYPE = "uniform",
) -> torch.Tensor:
    # for ways of setting batch_weight see e.g. 'get_beta' in
    # https://github.com/kumar-shridhar/PyTorch-BayesianCNN/blob/master/metrics.py
    if method == "uniform":
        return 1.0 / total_batches
    elif method == "blundell":
        return 2 ** (total_batches - (batch_idx + 1)) / (2**total_batches - 1)
    raise ValueError(f"Unknown batch weighting method: {method}")


class Sequential(nn.Sequential, BModule):
    def __init__(self, *args):
        super().__init__(*args)


class KLLoss(nn.Module):
    def __init__(
        self,
        likelihood_cost=nn.CrossEntropyLoss(
            ignore_index=-100, weight=None, reduction="sum"
        ),
        batch_weight_method: BATCH_WEIGHT_TYPE = "uniform",
    ):
        super().__init__()
        self.likelihood_cost = likelihood_cost
        self.batch_weight_method = batch_weight_method

    def forward(self, outputs, target, kld, batch_idx, total_batches):
        loss = []
        # first dimension is number of samples drawn
        # this is why we have to iterate over it to apply the
        # likelihood cost to each sample
        for i in range(outputs.shape[0]):
            loss.append(self.likelihood_cost(outputs[i], target))
        loss = torch.stack(loss).mean()
        kl_loss = (
            batch_weight(
                batch_idx=batch_idx,
                total_batches=total_batches,
                method=self.batch_weight_method,
            )
            * kld
        )

        return kl_loss + loss


def kldivergence(
    prior: PriorDistribution, posterior: VariationalDistribution, sample: torch.Tensor
):
    if isinstance(prior, PriorNormal) and isinstance(posterior, DiagonalNormal):
        # calculate Kullback-Leibler Divergence in closed form
        sigma_prior = prior.get_std()
        sigma_posterior = posterior.get_std()
        mean_prior = prior.get_mean()
        mean_posterior = posterior.get_mean()
        return (
            torch.log(sigma_prior / sigma_posterior)
            + (sigma_posterior**2 + (mean_posterior - mean_prior) ** 2)
            / (2 * sigma_prior**2)
            - 0.5
        ).sum()
    else:
        return posterior.log_prob(sample).sum() - prior.log_prob(sample).sum()
