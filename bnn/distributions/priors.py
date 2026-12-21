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
        """Logarithm of the prior density at `sample`, per element."""
        try:
            distribution = self._distribution()
        except NotImplementedError:
            raise NotImplementedError(
                "Logarithmic probability density function has to be implemented!"
            ) from None
        return distribution.log_prob(sample)


class DiagonalNormal(PriorDistribution):
    """Normal distribution with independent elements.

    Args:
        mean (float | torch.Tensor): The mean, for example the pretrained weights.
            Defaults to 0.
        std (float | torch.Tensor): The standard deviation. Defaults to 1.
    """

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


class Laplace(PriorDistribution):
    """Laplace distribution with independent elements.

    Args:
        mean (float | torch.Tensor): The mean.
        scale (float | torch.Tensor): The scale, `std / sqrt(2)`.
    """

    def __init__(self, mean, scale):
        super().__init__()
        self.register_buffer("mean", _as_buffer(mean))
        self.register_buffer("scale", _as_buffer(scale))

    def _distribution(self) -> distributions.Laplace:
        return distributions.Laplace(self.mean, self.scale, validate_args=False)

    def extra_repr(self):
        return f"mean={_format_tensor(self.mean)}, scale={_format_tensor(self.scale)}"


class GaussianMixture(PriorDistribution):
    """Scale mixture of two normal distributions with independent elements, from
    'Weight Uncertainty in Neural Networks': `pi * N(mu1, sigma1) + (1 - pi) *
    N(mu2, sigma2)`.

    Args:
        sigma1 (float | torch.Tensor): Standard deviation of the first component.
        sigma2 (float | torch.Tensor): Standard deviation of the second component.
        pi (float | torch.Tensor): Weight of the first component.
        mu1 (float | torch.Tensor): Mean of the first component. Defaults to 0.
        mu2 (float | torch.Tensor): Mean of the second component. Defaults to 0.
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
