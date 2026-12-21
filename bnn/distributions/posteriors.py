import torch
import torch.nn.functional as F
from torch import distributions, nn

from ._utils import _as_tensor, _format_tensor


class VariationalDistribution(nn.Module):
    """Base class of the variational posteriors.

    The Bayesian tensor itself, for example a layer's weight, is the location of
    the posterior, such as the mean of `DiagonalNormal`. A posterior holds its
    other parameters and implements `distribution`, which returns the matching
    `torch.distributions` distribution for a location.
    """

    def distribution(self, location: torch.Tensor) -> distributions.Distribution:
        """The posterior around `location` as a `torch.distributions`
        distribution."""
        raise NotImplementedError

    def mean(self, location: torch.Tensor) -> torch.Tensor:
        """Mean of the posterior around `location`."""
        return self.distribution(location).mean

    def rsample(self, location: torch.Tensor) -> torch.Tensor:
        """Sample of the posterior around `location`, differentiable with respect
        to the location and the parameters of the posterior."""
        return self.distribution(location).rsample()

    def log_prob(self, location: torch.Tensor, sample: torch.Tensor) -> torch.Tensor:
        """Logarithm of the density at `sample` of the posterior around
        `location`, per element."""
        return self.distribution(location).log_prob(sample)


class DiagonalNormal(VariationalDistribution):
    """Normal distribution around the tensor, with the standard deviation
    `softplus(rho)` per element.

    Args:
        rho (float | torch.Tensor): Sets the standard deviation. A scalar shares
            one standard deviation between all elements, a tensor of the shape of
            the location gives each element its own.
    """

    # `rho` sets the standard deviation: weight decay would increase it.
    _no_weight_decay = ("rho",)

    def __init__(self, rho):
        super().__init__()
        self.rho = nn.Parameter(_as_tensor(rho))

    def std(self) -> torch.Tensor:
        return F.softplus(self.rho) + 1e-6

    def distribution(self, location: torch.Tensor) -> distributions.Normal:
        return distributions.Normal(location, self.std(), validate_args=False)

    def mean(self, location: torch.Tensor) -> torch.Tensor:
        return location

    def extra_repr(self) -> str:
        return f"rho={_format_tensor(self.rho.detach())}"


class Uniform(VariationalDistribution):
    """Uniform distribution around the tensor, from `location - softplus(rho)`
    to `location + softplus(rho)`.

    Args:
        rho (float | torch.Tensor): Sets the half width, like the `rho` of
            `DiagonalNormal`.
    """

    _no_weight_decay = ("rho",)

    def __init__(self, rho):
        super().__init__()
        self.rho = nn.Parameter(_as_tensor(rho))

    def half_width(self) -> torch.Tensor:
        return F.softplus(self.rho) + 1e-6

    def distribution(self, location: torch.Tensor) -> distributions.Uniform:
        half_width = self.half_width()
        return distributions.Uniform(
            location - half_width, location + half_width, validate_args=False
        )

    def mean(self, location: torch.Tensor) -> torch.Tensor:
        return location

    def extra_repr(self) -> str:
        return f"rho={_format_tensor(self.rho.detach())}"
