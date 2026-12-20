import math
import warnings

import pytest
import torch
from torch import nn

from bnn.distributions.posteriors import (
    Bernoulli,
    Beta,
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
    distribution = VariationalDistribution()

    with pytest.raises(NotImplementedError):
        distribution.sample()
    with pytest.raises(NotImplementedError):
        distribution.pdf(torch.tensor(0.0))
    with pytest.raises(NotImplementedError):
        distribution.log_prob(torch.tensor(0.0))
    with pytest.raises(NotImplementedError):
        distribution.drop_unused_parameters()
    assert distribution._mean_sampling is False

    distribution.mean_sampling(enable=False)
    assert distribution._mean_sampling is False


def test_diagonal_normal_sampling_and_density():
    mean = torch.tensor([-0.5, 0.5])
    posterior = DiagonalNormal(mean=mean, rho=torch.zeros(2))
    std = posterior.get_std()

    assert torch.equal(posterior.get_mean(), mean)
    assert torch.all(std > 0)

    sample = posterior.sample()
    assert sample.shape == mean.shape
    posterior.mean_sampling()
    assert torch.equal(posterior.sample(), mean)

    density = posterior.pdf(mean)
    expected_density = 1 / (math.sqrt(2 * math.pi) * std)
    assert torch.allclose(density, expected_density)
    assert torch.allclose(posterior.log_prob(mean).exp(), density)

    with pytest.raises(ValueError):
        posterior.pdf(torch.zeros(3))
    with pytest.raises(ValueError):
        posterior.log_prob(torch.zeros(3))

    posterior.mean_sampling(enable=False)
    posterior.drop_unused_parameters()
    assert posterior._mean_sampling is True
    assert posterior.rho is None
    assert torch.equal(posterior.sample(), mean)
    with pytest.raises(RuntimeError, match="rho"):
        posterior.get_std()
    with pytest.raises(RuntimeError, match="were dropped"):
        posterior.mean_sampling(enable=False)
    assert torch.equal(posterior.sample(), mean)


def test_uniform_sampling_and_density_contract():
    posterior = Uniform(
        lower_bound=torch.tensor([0.0, -1.0]),
        upper_bound=torch.tensor([1.0, 1.0]),
    )

    posterior.mean_sampling()
    assert torch.equal(posterior.sample(), torch.tensor([0.5, 0.0]))

    posterior.mean_sampling(enable=False)
    sample = posterior.sample()
    assert torch.all(sample >= posterior.lower_bound)
    assert torch.all(sample <= posterior.upper_bound)

    density = posterior.pdf(torch.tensor([0.5, 0.0]))
    assert torch.allclose(density, torch.tensor([1.0, 0.5]))
    assert torch.equal(posterior.pdf(torch.tensor([-2.0, 2.0])), torch.zeros(2))
    assert torch.allclose(
        posterior.log_prob(torch.tensor([0.5, 0.0])),
        torch.tensor([0.0, math.log(0.5)]),
    )

    with pytest.raises(ValueError):
        posterior.pdf(torch.zeros(3))
    with pytest.raises(ValueError):
        posterior.log_prob(torch.tensor([-2.0, 0.0]))

    posterior._drop_unused_parameters()
    assert posterior.get_params()[0] is posterior.lower_bound


def test_unfinished_posterior_types_are_deprecated():
    with pytest.warns(DeprecationWarning, match="`Bernoulli` is deprecated"):
        bernoulli = Bernoulli(probs=torch.tensor(0.25))
    with pytest.warns(DeprecationWarning, match="`Beta` is deprecated"):
        beta = Beta(
            concentration1=torch.tensor(1.0),
            concentration2=torch.tensor(2.0),
        )

    assert torch.equal(bernoulli.probs.detach(), torch.tensor(0.25))
    assert torch.equal(beta.concentration1.detach(), torch.tensor(1.0))
    assert torch.equal(beta.concentration2.detach(), torch.tensor(2.0))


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


@pytest.mark.filterwarnings("ignore:`(Bernoulli|Beta)` is deprecated")
@pytest.mark.parametrize(
    ("distribution_type", "expected"),
    [
        (DiagonalNormal, {"mean": 0.0, "rho": 0.0}),
        (Uniform, {"lower_bound": 0.0, "upper_bound": 1.0}),
        (Bernoulli, {"probs": 0.5}),
        (Beta, {"concentration1": 0.5, "concentration2": 0.5}),
    ],
)
def test_posteriors_with_default_arguments_do_not_share_parameters(
    distribution_type, expected
):
    first = distribution_type()
    second = distribution_type()

    for name, value in expected.items():
        first_parameter = getattr(first, name)
        second_parameter = getattr(second, name)
        assert first_parameter.dtype == torch.get_default_dtype()
        assert first_parameter.item() == value

        with torch.no_grad():
            first_parameter.add_(1.0)
        assert second_parameter.item() == value
        assert getattr(distribution_type(), name).item() == value


def test_uniform_posterior_is_trainable_in_a_layer():
    from bnn.layers.linear_layers import BLinear

    lower_bound = torch.full((1, 2), -0.1)
    upper_bound = torch.full((1, 2), 0.1)
    posterior = Uniform(lower_bound=lower_bound, upper_bound=upper_bound)
    layer = BLinear(
        2, 1, weight_prior=PriorNormal(0.0, 1.0), weight_posterior=posterior, bias=False
    )

    loss = layer(torch.randn(3, 2)).sum() + layer.get_kl_div()
    loss.backward()

    assert torch.isfinite(posterior.lower_bound.grad).all()
    assert torch.isfinite(posterior.upper_bound.grad).all()

    bounded = Uniform(lower_bound=torch.zeros(1), upper_bound=torch.tensor([0.2]))
    bounded.pdf(torch.tensor([0.1])).sum().backward()
    assert bounded.upper_bound.grad.item() == pytest.approx(-1 / 0.2**2)


def test_prior_repr_with_tensor_parameters():
    from bnn.layers.linear_layers import BLinear

    prior = PriorNormal(mean=torch.zeros(2, 3), std=torch.ones(2, 3))
    layer = BLinear(3, 2, weight_prior=prior)

    assert prior.extra_repr() == "mean=tensor(shape=(2, 3)), std=tensor(shape=(2, 3))"
    assert "DiagonalNormal(mean=tensor(shape=(2, 3))" in repr(layer)
    assert PriorNormal(mean=0.5, std=2.0).extra_repr() == "mean=0.5, std=2.0"


def test_layer_mean_sampling_can_not_be_disabled_after_dropping_parameters():
    from bnn.layers.linear_layers import BLinear

    layer = BLinear(2, 1)
    layer.drop_unused_parameters()
    layer.eval()
    output = layer(torch.ones(1, 2))

    with pytest.raises(RuntimeError, match="were dropped"):
        layer.mean_sampling(enable=False)
    assert torch.equal(layer(torch.ones(1, 2)), output)


def test_deprecated_drop_keyword_of_posterior_mean_sampling():
    posterior = DiagonalNormal(mean=torch.zeros(2), rho=torch.zeros(2))

    with pytest.warns(DeprecationWarning, match="drop_unused_parameters\\(\\)"):
        with pytest.raises(ValueError, match="enable=False"):
            posterior.mean_sampling(enable=False, drop_unused_parameters=True)
    assert posterior.rho is not None
    assert posterior._mean_sampling is False

    with pytest.warns(DeprecationWarning) as record:
        posterior.mean_sampling(drop_unused_parameters=True)
    assert record[0].filename == __file__
    assert posterior.rho is None
    assert posterior._mean_sampling is True


def test_posterior_configuration_methods_return_self_for_chaining():
    posterior = DiagonalNormal(mean=torch.zeros(2), rho=torch.zeros(2))

    assert posterior.mean_sampling() is posterior
    assert posterior.mean_sampling(enable=False) is posterior
    assert posterior.drop_unused_parameters() is posterior
    assert posterior.rho is None

    other = DiagonalNormal(mean=torch.zeros(2), rho=torch.zeros(2))
    with pytest.warns(DeprecationWarning):
        assert other.mean_sampling(drop_unused_parameters=True) is other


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


def test_posteriors_match_torch_distributions():
    posterior = DiagonalNormal(mean=torch.tensor([0.0, 1.0]), rho=torch.zeros(2))
    reference = torch.distributions.Normal(posterior.mean, posterior.get_std())
    sample = torch.tensor([0.3, -0.4])

    torch.testing.assert_close(posterior.log_prob(sample), reference.log_prob(sample))
    torch.testing.assert_close(posterior.pdf(sample), reference.log_prob(sample).exp())

    posterior.sample().sum().backward()
    assert posterior.mean.grad is not None
    assert posterior.rho.grad is not None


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
        posterior = DiagonalNormal()
    finally:
        torch.set_default_dtype(default_dtype)

    assert prior.mean.dtype == torch.float64
    assert mixture.pi.dtype == torch.float64
    assert posterior.mean.dtype == torch.float64


class _LogNormalPosterior(VariationalDistribution):
    def __init__(self):
        super().__init__()
        self.loc = nn.Parameter(torch.zeros(3))

    def _distribution(self):
        return torch.distributions.TransformedDistribution(
            torch.distributions.Normal(self.loc, torch.ones(3)),
            [torch.distributions.transforms.ExpTransform()],
        )


def test_posterior_on_a_torch_distribution_without_mean():
    posterior = _LogNormalPosterior()
    sample = posterior.sample()

    torch.testing.assert_close(
        posterior.log_prob(sample),
        torch.distributions.LogNormal(torch.zeros(3), 1.0).log_prob(sample),
    )
    with pytest.raises(ValueError, match="shape"):
        posterior.log_prob(torch.ones(2))

    posterior.mean_sampling()
    with pytest.raises(NotImplementedError, match="override `_mean`"):
        posterior.sample()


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
