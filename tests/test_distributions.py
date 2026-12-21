import math
import warnings

import pytest
import torch
from torch import distributions

from bnn.distributions.posteriors import (
    DiagonalNormal,
    Uniform,
    VariationalDistribution,
)
from bnn.distributions.priors import (
    DiagonalNormal as PriorNormal,
)
from bnn.distributions.priors import (
    GaussianMixture,
    Laplace,
    PriorDistribution,
)


def test_variational_distribution_base_contract():
    with pytest.raises(NotImplementedError):
        VariationalDistribution().distribution(torch.zeros(2))


def test_diagonal_normal_is_a_normal_around_the_location():
    location = torch.tensor([-0.5, 0.5])
    posterior = DiagonalNormal(rho=torch.zeros(2))
    std = posterior.std()
    reference = distributions.Normal(location, std)
    sample = torch.tensor([0.3, -0.4])

    assert torch.allclose(std, torch.full((2,), math.log(2) + 1e-6))
    assert torch.equal(posterior.mean(location), location)
    assert posterior.rsample(location).shape == location.shape
    torch.testing.assert_close(
        posterior.log_prob(location, sample), reference.log_prob(sample)
    )
    assert posterior.extra_repr() == "rho=tensor(shape=(2,))"


def test_diagonal_normal_with_a_scalar_rho_shares_the_standard_deviation():
    posterior = DiagonalNormal(rho=0.0)
    location = torch.zeros(3, 2, requires_grad=True)

    posterior.rsample(location).sum().backward()

    assert posterior.distribution(location).stddev.shape == location.shape
    assert posterior.rho.grad is not None
    assert location.grad is not None
    assert posterior.extra_repr() == "rho=0.0"


def test_uniform_is_centered_on_the_location():
    location = torch.tensor([0.0, 1.0])
    posterior = Uniform(rho=torch.zeros(2))
    half_width = posterior.half_width()
    sample = posterior.rsample(location)

    assert torch.equal(posterior.mean(location), location)
    assert torch.all((sample - location).abs() <= half_width)
    torch.testing.assert_close(
        posterior.log_prob(location, location),
        -(2 * half_width).log(),
    )


class _LogNormal(VariationalDistribution):
    def distribution(self, location):
        return distributions.LogNormal(location, 1.0)


def test_custom_posterior_from_a_torch_distribution():
    posterior = _LogNormal()
    location = torch.zeros(3)
    sample = posterior.rsample(location)

    torch.testing.assert_close(
        posterior.log_prob(location, sample),
        distributions.LogNormal(location, 1.0).log_prob(sample),
    )
    torch.testing.assert_close(posterior.mean(location), torch.full((3,), math.e**0.5))


def test_prior_distribution_base_contract():
    with pytest.raises(NotImplementedError):
        PriorDistribution().log_prob(torch.tensor(0.0))


def test_prior_distributions_and_mixture():
    prior = PriorNormal(mean=0.0, std=2.0)
    tensor_prior = PriorNormal(
        mean=torch.tensor([0.0, 1.0]),
        std=torch.tensor([1.0, 2.0]),
    )
    sample = torch.tensor([0.0, 1.0])

    assert prior.get_mean().dtype == torch.float32
    assert prior.get_std().dtype == torch.float32
    assert "mean=0.0" in prior.extra_repr()
    assert prior.log_prob(torch.tensor(0.0)).shape == torch.Size([])
    assert tensor_prior.log_prob(sample).shape == sample.shape

    laplace = Laplace(mean=0.0, scale=2.0)
    tensor_laplace = Laplace(
        mean=torch.tensor([0.0]),
        scale=torch.tensor([2.0]),
    )
    assert torch.isfinite(laplace.log_prob(torch.tensor([0.0]))).all()
    assert tensor_laplace.log_prob(torch.tensor([0.0])).shape == torch.Size([1])

    mixture = GaussianMixture(
        sigma1=0.1,
        sigma2=0.5,
        pi=torch.tensor(0.75),
        mu1=0.0,
        mu2=1.0,
    )
    log_prob = mixture.log_prob(torch.tensor([0.0, 1.0]))
    assert log_prob.shape == torch.Size([2])
    assert torch.isfinite(log_prob).all()


def test_prior_repr_with_tensor_parameters():
    prior = PriorNormal(mean=torch.zeros(2, 3), std=torch.ones(2, 3))

    assert prior.extra_repr() == "mean=tensor(shape=(2, 3)), std=tensor(shape=(2, 3))"
    assert PriorNormal(mean=0.5, std=2.0).extra_repr() == "mean=0.5, std=2.0"


def test_priors_match_torch_distributions():
    sample = torch.linspace(-2.0, 2.0, 7)

    torch.testing.assert_close(
        PriorNormal(mean=0.5, std=2.0).log_prob(sample),
        torch.distributions.Normal(0.5, 2.0).log_prob(sample),
    )
    torch.testing.assert_close(
        Laplace(mean=0.5, scale=2.0).log_prob(sample),
        torch.distributions.Laplace(0.5, 2.0).log_prob(sample),
    )

    mixture = GaussianMixture(sigma1=0.5, sigma2=0.01, pi=0.3, mu1=0.2, mu2=-0.1)
    expected = (
        0.3 * torch.distributions.Normal(0.2, 0.5).log_prob(sample).exp()
        + 0.7 * torch.distributions.Normal(-0.1, 0.01).log_prob(sample).exp()
    ).log()
    torch.testing.assert_close(mixture.log_prob(sample), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_priors_keep_the_dtype_and_copy_given_tensors(dtype):
    mean = torch.zeros(2, dtype=dtype, requires_grad=True)
    std = torch.ones(2, dtype=dtype)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prior = PriorNormal(mean=mean, std=std)

    assert prior.mean.dtype == dtype
    assert prior.std.dtype == dtype
    assert not prior.mean.requires_grad
    with torch.no_grad():
        mean.add_(1.0)
    assert torch.equal(prior.mean, torch.zeros(2, dtype=dtype))


def test_priors_from_numbers_follow_the_default_dtype():
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        prior = PriorNormal(mean=0.0, std=1.0)
        mixture = GaussianMixture(sigma1=0.1, sigma2=0.0005, pi=0.75)
        posterior = DiagonalNormal(rho=-5.0)
    finally:
        torch.set_default_dtype(default_dtype)

    assert prior.mean.dtype == torch.float64
    assert mixture.pi.dtype == torch.float64
    assert posterior.rho.dtype == torch.float64


def test_laplace_std_is_a_deprecated_name_of_scale():
    with pytest.warns(DeprecationWarning, match="Use `scale`"):
        laplace = Laplace(mean=0.0, std=2.0)
    assert laplace.scale == 2.0
    with pytest.warns(DeprecationWarning):
        assert laplace.std == 2.0
    assert Laplace(0.0, 2.0).scale == 2.0

    with pytest.raises(ValueError, match="only `scale`"):
        Laplace(mean=0.0, scale=1.0, std=2.0)
    with pytest.raises(TypeError, match="scale"):
        Laplace(mean=0.0)


def test_laplace_loads_state_dicts_with_std():
    laplace = Laplace(mean=0.0, scale=1.0)
    laplace.load_state_dict({"mean": torch.tensor(0.5), "std": torch.tensor(2.0)})

    assert laplace.mean == 0.5
    assert laplace.scale == 2.0
    assert "scale=2.0" in laplace.extra_repr()
