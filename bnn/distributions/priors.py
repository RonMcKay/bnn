import torch
from torch import distributions, nn

from ._utils import _as_tensor, _format_tensor


def _as_buffer(value) -> torch.Tensor:
    # A prior is fixed: its buffers never share storage or autograd history with
    # the tensors they were built from.
    return _as_tensor(value).detach().clone()


class PriorDistribution(nn.Module):
    """Base class of the priors: fixed distributions that only need `log_prob`.

    A subclass either implements `_distribution`, the matching
    `torch.distributions` distribution, or overrides `log_prob`. With
    `_distribution`, `kldivergence` also uses the closed-form KL-Divergence
    where torch has one.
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


class Laplace(PriorDistribution):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", _as_buffer(mean))
        self.register_buffer("std", _as_buffer(std))

    def _distribution(self) -> distributions.Laplace:
        # `std` is the scale of the Laplace distribution.
        return distributions.Laplace(self.mean, self.std, validate_args=False)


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

        # log(pi * p1 + (1 - pi) * p2), shifted by the larger log-density so that
        # the small densities of the narrow component do not underflow. From
        # https://github.com/JavierAntoran/Bayesian-Neural-Networks. This is
        # faster with gradients than `torch.logaddexp`, which matters for the
        # default prior.
        max_logprob = torch.max(logprob1, logprob2)
        return (
            torch.log(
                self.pi * torch.exp(logprob1 - max_logprob)
                + (1 - self.pi) * torch.exp(logprob2 - max_logprob)
            )
            + max_logprob
        )
