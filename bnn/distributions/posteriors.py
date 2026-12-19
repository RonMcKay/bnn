import logging
import warnings
from typing import Self

import torch
import torch.nn.functional as F
from torch import distributions, nn

from ._utils import _as_tensor

_DROP_KEYWORD_DEPRECATION = (
    "`mean_sampling(drop_unused_parameters=True)` is deprecated and will be "
    "removed in 2.0. Use `drop_unused_parameters()` instead."
)


def _check_drop_keyword(enable: bool) -> None:
    if not enable:
        raise ValueError(
            "`drop_unused_parameters=True` also enables mean sampling and can not "
            "be combined with `enable=False`."
        )


class VariationalDistribution(nn.Module):
    """Base class of the variational posteriors: learnable distributions that can
    be sampled, with mean sampling.

    A subclass implements `_distribution`, the matching `torch.distributions`
    distribution built from its parameters. Sampling (reparameterized, so that
    gradients reach the parameters), `log_prob`, `pdf` and the mean used by mean
    sampling all come from it, and `kldivergence` uses the closed-form
    KL-Divergence where torch has one.

    Not every torch distribution has a mean: some raise `NotImplementedError`
    (such as a `TransformedDistribution`), and some return NaN (such as
    `Cauchy`). A subclass built on one of those overrides `_mean` with the value
    that mean sampling should return.
    """

    def __init__(self):
        super().__init__()
        self.log = logging.getLogger(
            __name__[: __name__.rfind(".")] + "." + type(self).__name__
        )

        self._mean_sampling = False

    def _distribution(self) -> distributions.Distribution:
        raise NotImplementedError(
            f"{self.__class__.__name__} has no torch.distributions counterpart."
        )

    def _mean(self) -> torch.Tensor:
        """The value returned by mean sampling."""
        try:
            return self._distribution().mean
        except NotImplementedError:
            raise NotImplementedError(
                f"The torch distribution of {self.__class__.__name__} has no mean, "
                "so it needs to override `_mean` for mean sampling."
            ) from None

    @staticmethod
    def _check_sample_shape(
        sample: torch.Tensor, distribution: distributions.Distribution
    ) -> None:
        # From the shapes, not the mean, which not every distribution has.
        if sample.size() != distribution.batch_shape + distribution.event_shape:
            raise ValueError("sample does not match with the distribution shape")

    def sample(self):
        if self._mean_sampling:
            return self._mean()
        try:
            distribution = self._distribution()
        except NotImplementedError:
            raise NotImplementedError(
                "Sampling method has to be implemented!"
            ) from None
        return distribution.rsample()

    def pdf(self, sample):
        return self.log_prob(sample).exp()

    def log_prob(self, sample):
        try:
            distribution = self._distribution()
        except NotImplementedError:
            raise NotImplementedError(
                "Logarithmic probability density function has to be implemented!"
            ) from None
        self._check_sample_shape(sample, distribution)
        return distribution.log_prob(sample)

    def mean_sampling(
        self, enable: bool = True, drop_unused_parameters: bool = False
    ) -> Self:
        """Enables or disables mean sampling: `sample` then returns the mean of the
        distribution instead of a random sample.

        Args:
            enable (bool): Whether to enable mean sampling. Defaults to True.
            drop_unused_parameters (bool): Deprecated, use
                `drop_unused_parameters()` instead.

        Returns:
            Self: This distribution, so that calls can be chained.
        """
        if drop_unused_parameters:
            warnings.warn(_DROP_KEYWORD_DEPRECATION, DeprecationWarning, stacklevel=2)
            _check_drop_keyword(enable)
            return self.drop_unused_parameters()
        if not enable and self._has_dropped_parameters():
            raise RuntimeError(
                f"Can not disable mean sampling of {self.__class__.__name__}: the "
                "parameters it needs for random sampling were dropped."
            )
        self._mean_sampling = enable
        return self

    def drop_unused_parameters(self) -> Self:
        """Enables mean sampling for good and sets the parameters that are only
        needed for random sampling to None, which reduces the memory needed for
        deployment.

        This can not be undone: mean sampling can not be disabled afterwards.

        Returns:
            Self: This distribution, so that calls can be chained.
        """
        self._drop_unused_parameters()
        self._mean_sampling = True
        return self

    def _drop_unused_parameters(self) -> None:
        raise NotImplementedError(
            "Dropping not used parameters is not implemented for "
            f"{self.__class__.__name__}"
        )

    def _has_dropped_parameters(self) -> bool:
        return False


class DiagonalNormal(VariationalDistribution):
    # `rho` sets the standard deviation: weight decay would increase it.
    _no_weight_decay = ("rho",)

    def __init__(self, mean=0.0, rho=0.0):
        super().__init__()
        self.mean = nn.Parameter(_as_tensor(mean))
        self.rho = nn.Parameter(_as_tensor(rho))

    def _distribution(self) -> distributions.Normal:
        return distributions.Normal(
            self.get_mean(), self.get_std(), validate_args=False
        )

    def _mean(self) -> torch.Tensor:
        # Works without `rho`, so also after `drop_unused_parameters()`.
        return self.get_mean()

    def get_std(self) -> torch.Tensor:
        if self.rho is None:
            raise RuntimeError(
                "The standard deviation is undefined: `rho` was dropped by "
                "`drop_unused_parameters()`."
            )
        return F.softplus(self.rho) + 1e-6

    def get_mean(self) -> torch.Tensor:
        return self.mean

    def _drop_unused_parameters(self) -> None:
        self.rho = None

    def _has_dropped_parameters(self) -> bool:
        return self.rho is None


class Uniform(VariationalDistribution):
    def __init__(self, lower_bound=0.0, upper_bound=1.0):
        super().__init__()
        self.lower_bound = nn.Parameter(_as_tensor(lower_bound))
        self.upper_bound = nn.Parameter(_as_tensor(upper_bound))

    def _distribution(self) -> distributions.Uniform:
        lower_bound, upper_bound = self.get_params()
        return distributions.Uniform(lower_bound, upper_bound, validate_args=False)

    # The density is defined here, not by `torch.distributions.Uniform`: it
    # includes the upper bound, and `log_prob` raises for values outside of the
    # bounds instead of returning -inf.

    def pdf(self, sample):
        self._check_sample_shape(sample, self._distribution())
        lower_bound, upper_bound = self.get_params()
        inside = sample.ge(lower_bound) & sample.le(upper_bound)
        density = upper_bound.sub(lower_bound).reciprocal()
        # No in-place masking: `reciprocal` needs its output for the backward pass.
        return torch.where(inside, density, torch.zeros_like(density))

    def log_prob(self, sample):
        self._check_sample_shape(sample, self._distribution())
        lower_bound, upper_bound = self.get_params()
        inside = sample.ge(lower_bound) & sample.le(upper_bound)
        if not inside.all():
            raise ValueError(
                "Encountered values outside of distribution. "
                + "Can not compute log_prob."
            )
        return upper_bound.sub(lower_bound).log().neg()

    def get_params(self):
        return self.lower_bound, self.upper_bound

    def _drop_unused_parameters(self):
        pass


class Bernoulli(VariationalDistribution):
    # Not finished yet
    def __init__(self, probs=0.5):
        super().__init__()
        self.probs = nn.Parameter(_as_tensor(probs))


class Beta(VariationalDistribution):
    # Not finished yet
    def __init__(self, concentration1=0.5, concentration2=0.5):
        super().__init__()
        self.concentration1 = nn.Parameter(_as_tensor(concentration1))
        self.concentration2 = nn.Parameter(_as_tensor(concentration2))
