import logging
import math
import warnings
from typing import Self

import torch
import torch.nn.functional as F
from torch import nn


def _as_tensor(value) -> torch.Tensor:
    # Tensors are used as given, like `nn.Parameter` does. Numbers become a new
    # tensor for every call, so distributions never share their parameters.
    if isinstance(value, torch.Tensor):
        return value
    return torch.tensor(value, dtype=torch.get_default_dtype())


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
    def __init__(self):
        super().__init__()

        self._mean_sampling = False

    def sample(self):
        raise NotImplementedError("Sampling method has to be implemented!")

    def pdf(self, sample):
        raise NotImplementedError("Probability density function has to be implemented!")

    def log_prob(self, sample):
        raise NotImplementedError(
            "Logarithmic probability density function has to be implemented!"
        )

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
        self.log = logging.getLogger(
            __name__[: __name__.rfind(".")] + "." + type(self).__name__
        )
        self.mean = nn.Parameter(_as_tensor(mean))
        self.rho = nn.Parameter(_as_tensor(rho))

    def sample(self):
        if self._mean_sampling:
            return self.get_mean()
        else:
            mean = self.get_mean()
            std_dev = self.get_std()
            return mean + std_dev * torch.randn_like(std_dev)

    def pdf(self, sample):
        mean = self.get_mean()
        if sample.size() != mean.size():
            raise ValueError("sample does not match with the distribution shape")
        std_dev = self.get_std()
        return (
            sample.sub(mean)
            .div(std_dev)
            .pow(2)
            .div(-2.0)
            .exp()
            .div(math.sqrt(2 * math.pi) * std_dev)
        )

    def log_prob(self, sample):
        mean = self.get_mean()
        if sample.size() != mean.size():
            raise ValueError("sample does not match with the distribution shape")
        std_dev = self.get_std()
        return (
            torch.log(torch.tensor(2.0 * math.pi)).div(-2.0)
            - std_dev.log()
            - sample.sub(mean).div(std_dev).pow(2).div(2.0)
        )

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
        self.log = logging.getLogger(
            __name__[: __name__.rfind(".")] + "." + type(self).__name__
        )
        self.log = logging.getLogger(__name__)
        self.lower_bound = nn.Parameter(_as_tensor(lower_bound))
        self.upper_bound = nn.Parameter(_as_tensor(upper_bound))

    def sample(self):
        if self._mean_sampling:
            lower_bound, upper_bound = self.get_params()
            return (lower_bound + upper_bound) * 0.5
        else:
            lower_bound, upper_bound = self.get_params()
            return (
                torch.rand_like(lower_bound)
                .mul(upper_bound - lower_bound)
                .add(lower_bound)
            )

    def pdf(self, sample):
        lower_bound, upper_bound = self.get_params()
        if sample.size() != lower_bound.size():
            raise ValueError("sample does not match with the distribution shape")

        inside = sample.ge(lower_bound) & sample.le(upper_bound)
        density = upper_bound.sub(lower_bound).reciprocal()
        # No in-place masking: `reciprocal` needs its output for the backward pass.
        return torch.where(inside, density, torch.zeros_like(density))

    def log_prob(self, sample):
        lower_bound, upper_bound = self.get_params()
        if sample.size() != lower_bound.size():
            raise ValueError("sample does not match with the distribution shape")

        inside = sample.ge(lower_bound) & sample.le(upper_bound)
        if not inside.all():
            self.log.error(
                "Encountered values outside of distribution. "
                + "Can not compute log_prob."
            )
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
        self.log = logging.getLogger(
            __name__[: __name__.rfind(".")] + "." + type(self).__name__
        )
        self.probs = nn.Parameter(_as_tensor(probs))


class Beta(VariationalDistribution):
    # Not finished yet
    def __init__(self, concentration1=0.5, concentration2=0.5):
        super().__init__()
        self.log = logging.getLogger(
            __name__[: __name__.rfind(".")] + "." + type(self).__name__
        )
        self.concentration1 = nn.Parameter(_as_tensor(concentration1))
        self.concentration2 = nn.Parameter(_as_tensor(concentration2))
