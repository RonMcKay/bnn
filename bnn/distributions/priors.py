import warnings

import torch
from torch import distributions, nn

from ._utils import _as_tensor, _format_tensor


def _as_buffer(value) -> torch.Tensor:
    return _as_tensor(value).detach().clone()


class PriorDistribution(nn.Module):
    """Base class of the priors.

    A subclass implements `_distribution`, returning the matching
    `torch.distributions` distribution, or overrides `log_prob`.
    """

    def __init__(self):
        super().__init__()

    def _distribution(self) -> distributions.Distribution:
        raise NotImplementedError(
            f"{self.__class__.__name__} has no torch.distributions counterpart."
        )

    def log_prob(self, sample):
        try:
            distribution = self._distribution()
        except NotImplementedError:
            raise NotImplementedError(
                "Logarithmic probability density function has to be implemented!"
            ) from None
        return distribution.log_prob(sample)


class DiagonalNormal(PriorDistribution):
    def __init__(self, mean=0, std=1):
        super().__init__()
        self.register_buffer("mean", _as_buffer(mean))
        self.register_buffer("std", _as_buffer(std))

    def _distribution(self) -> distributions.Normal:
        return distributions.Normal(self.mean, self.std, validate_args=False)

    def get_std(self):
        return self.std

    def get_mean(self):
        return self.mean

    def extra_repr(self):
        return f"mean={_format_tensor(self.mean)}, std={_format_tensor(self.std)}"


_LAPLACE_STD_DEPRECATION = (
    "`Laplace(std=...)` is deprecated and will be removed in 2.0. The value is the "
    "scale of the Laplace distribution, not its standard deviation. Use `scale` "
    "instead."
)


class Laplace(PriorDistribution):
    def __init__(self, mean, scale=None, *, std=None):
        super().__init__()
        if std is not None:
            if scale is not None:
                raise ValueError("Pass only `scale`, `std` is its deprecated name.")
            warnings.warn(_LAPLACE_STD_DEPRECATION, DeprecationWarning, stacklevel=2)
            scale = std
        if scale is None:
            raise TypeError("Laplace() missing required argument: 'scale'")
        self.register_buffer("mean", _as_buffer(mean))
        self.register_buffer("scale", _as_buffer(scale))

    @property
    def std(self) -> torch.Tensor:
        warnings.warn(_LAPLACE_STD_DEPRECATION, DeprecationWarning, stacklevel=2)
        return self.scale

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "std" in state_dict and prefix + "scale" not in state_dict:
            state_dict[prefix + "scale"] = state_dict.pop(prefix + "std")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _distribution(self) -> distributions.Laplace:
        return distributions.Laplace(self.mean, self.scale, validate_args=False)

    def extra_repr(self):
        return f"mean={_format_tensor(self.mean)}, scale={_format_tensor(self.scale)}"


class GaussianMixture(PriorDistribution):
    """Scale mixture of two Gaussian densities
    from 'Weight Uncertainty in Neural Networks'
    """

    def __init__(self, sigma1, sigma2, pi, mu1=0, mu2=0):
        super().__init__()
        self.register_buffer("pi", _as_buffer(pi))

        self.normal1 = DiagonalNormal(mean=mu1, std=sigma1)
        self.normal2 = DiagonalNormal(mean=mu2, std=sigma2)

    def log_prob(self, value):
        logprob1 = self.normal1.log_prob(value)
        logprob2 = self.normal2.log_prob(value)

        # Shifted by the larger log-density, so that the narrow component does
        # not underflow.
        max_logprob = torch.max(logprob1, logprob2)
        return (
            torch.log(
                self.pi * torch.exp(logprob1 - max_logprob)
                + (1 - self.pi) * torch.exp(logprob2 - max_logprob)
            )
            + max_logprob
        )
