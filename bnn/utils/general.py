from typing import Literal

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
) -> float:
    """Weight of the KL-Divergence for one batch. The weights of all batches of
    an epoch sum to 1.

    Args:
        batch_idx (int): Index of the batch in the epoch, starting at 0.
        total_batches (int): Number of batches per epoch.
        method (str): "uniform" weights all batches equally, "blundell" halves
            the weight from one batch to the next as in 'Weight Uncertainty in
            Neural Networks'.
    """
    # for ways of setting batch_weight see e.g. 'get_beta' in
    # https://github.com/kumar-shridhar/PyTorch-BayesianCNN/blob/master/metrics.py
    if method == "uniform":
        return 1.0 / total_batches
    elif method == "blundell":
        if not 0 <= batch_idx < total_batches:
            raise ValueError(
                f"batch_idx must be in [0, {total_batches}) for the 'blundell' "
                f"method, but got {batch_idx}. Note that batch_idx starts at 0."
            )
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
        """
        Args:
            outputs (torch.Tensor): Network outputs with the Monte Carlo samples
                in the first dimension, i.e. of shape (samples, batch, ...). Use
                `outputs.unsqueeze(0)` for a single forward pass.
            target (torch.Tensor): Targets of shape (batch, ...).
            kld (torch.Tensor): KL-Divergence of the network.
            batch_idx (int): Index of the current batch, starting at 0.
            total_batches (int): Number of batches per epoch.
        """
        batch_mismatch = target.dim() > 0 and (
            outputs.dim() < 2 or outputs.shape[1] != target.shape[0]
        )
        if outputs.dim() <= target.dim() or batch_mismatch:
            raise ValueError(
                "Expected `outputs` of shape (samples, batch, ...) and `target` of "
                f"shape (batch, ...), but got outputs of shape {tuple(outputs.shape)} "
                f"and target of shape {tuple(target.shape)}. Stack the outputs of "
                "the forward passes, or use `outputs.unsqueeze(0)` for one pass."
            )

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
