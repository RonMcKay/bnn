import warnings
from functools import partial
from typing import Self

import torch
from torch import nn

from bnn.distributions.posteriors import (
    _DROP_KEYWORD_DEPRECATION,
    VariationalDistribution,
    _check_drop_keyword,
)
from bnn.distributions.priors import PriorDistribution


def _set_mean_sampling(module: nn.Module, enable: bool):
    if isinstance(module, VariationalDistribution):
        module.mean_sampling(enable=enable)


def _drop_unused_parameters(module: nn.Module):
    if isinstance(module, VariationalDistribution):
        module.drop_unused_parameters()


class BModule(nn.Module):
    def __init__(self):
        super().__init__()

        self.register_buffer("kl_div", torch.tensor(0.0), persistent=False)

    def reset_kl_div(self) -> None:
        self.kl_div = torch.tensor(
            0.0, device=self.kl_div.device, dtype=self.kl_div.dtype
        )

    def get_kl_div(self) -> torch.Tensor:
        """
        Returns the aggregated KL-Divergence from this module and all it's submodules.

        Every forward pass in training mode adds to it until `zero_kl_div` is
        called, so after several forward passes divide by their number to get
        the average.
        """
        module_klds = []
        # Note that `self.modules()` already includes the self module
        for module in self.modules():
            if isinstance(module, BModule):
                module_klds.append(module.kl_div)

        return sum(module_klds)

    def zero_kl_div(self) -> None:
        """
        Resets the KL-Divergence of this module and all it's submodules to zero.
        """
        self.reset_kl_div()
        for module in self.modules():
            if isinstance(module, BModule):
                module.reset_kl_div()

    def mean_sampling(
        self, enable: bool = True, drop_unused_parameters: bool = False
    ) -> Self:
        """Set mean sampling behavior of all posteriors contained in this module
        or submodules.

        Args:
            enable (bool): Whether to enable mean sampling for posteriors.
                Defaults to True.
            drop_unused_parameters (bool): Deprecated, use
                `drop_unused_parameters()` instead.

        Returns:
            Self: This module, so that calls can be chained.
        """
        if drop_unused_parameters:
            warnings.warn(_DROP_KEYWORD_DEPRECATION, DeprecationWarning, stacklevel=2)
            _check_drop_keyword(enable)
            return self.drop_unused_parameters()
        return self.apply(partial(_set_mean_sampling, enable=enable))

    def drop_unused_parameters(self) -> Self:
        """Enables mean sampling for good in all posteriors contained in this module
        or submodules, and sets their parameters that are only needed for random
        sampling to None.

        Together with `drop_priors` this reduces the memory needed for deployment.
        This can not be undone: mean sampling can not be disabled afterwards.

        Returns:
            Self: This module, so that calls can be chained.
        """
        return self.apply(_drop_unused_parameters)

    def drop_priors(self) -> Self:
        """Sets priors from all BModules to None.

        This can be helpful, when preparing a model for deployment, as this reduces the
        memory consumption.
        Note: Without priors no KL-Divergence is computed, so after calling this
        `get_kl_div` stays zero, also in training mode.

        Returns:
            Self: This module, so that calls can be chained.
        """
        return self.apply(_delete_prior_distribution)


def _delete_prior_distribution(module: nn.Module):
    if isinstance(module, BModule):
        kl_compute_fn = getattr(module, "compute_kl_divergence", None)
        if kl_compute_fn is not None:
            module.compute_kl_divergence = None

        for attr in dir(module):
            if attr.startswith("__"):
                continue
            attr_obj = getattr(module, attr)
            if isinstance(attr_obj, PriorDistribution):
                setattr(module, attr, None)
