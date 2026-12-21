import copy

import pytest
import torch
from torch import distributions, nn
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import spectral_norm, weight_norm

import bnn
from bnn.bayesian import _SamplingPass, _state
from bnn.distributions.posteriors import DiagonalNormal, VariationalDistribution
from bnn.distributions.priors import DiagonalNormal as PriorNormal

TORCH_VERSION = tuple(int(part) for part in torch.__version__.split(".")[:2])
# Older versions can not compile a tensor that parametrize.cached() reuses.
COMPILE_MIN_TORCH = (2, 5)
# These fail on guards for the sample caches that change within the compiled frame.
CACHE_COMPILE_BROKEN = (2, 10) <= TORCH_VERSION < (2, 13)


def _bayesian(model):
    return [module for module in model.modules() if isinstance(module, bnn.Bayesian)]


class _ReadsTwice(nn.Module):
    def __init__(self, linear=None):
        super().__init__()
        self.linear = linear if linear is not None else nn.Linear(3, 3)

    def forward(self, x):
        return self.linear.weight - self.linear.weight


class _CallsTwice(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear

    def forward(self, x):
        return self.linear(x) - self.linear(x)


class _Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(3, 3, bias=False)
        self.second = nn.Linear(3, 3, bias=False)
        self.second.weight = self.first.weight

    def forward(self, x):
        return self.first.weight - self.second.weight


class _Double(nn.Module):
    def forward(self, x):
        return 2 * x


class _Shifted(VariationalDistribution):
    """A posterior whose mean is not its location."""

    def distribution(self, location):
        return distributions.Normal(location + 1, torch.ones_like(location))


def test_each_forward_pass_samples_a_tensor_once():
    model = bnn.convert(_ReadsTwice()).eval()

    assert torch.equal(model(None), torch.zeros(3, 3))
    assert not torch.equal(model.linear.weight, model.linear.weight)


def test_tied_parameters_share_one_posterior_and_sample():
    model = bnn.convert(_Tied())

    assert len(_bayesian(model)) == 1
    assert torch.equal(model(None), torch.zeros(3, 3))


def test_a_layer_called_twice_samples_once_per_pass_of_the_converted_model():
    x = torch.randn(2, 3)
    unconverted = _CallsTwice(bnn.BLinear(3, 3))

    assert not torch.equal(unconverted(x), torch.zeros(2, 3))
    assert torch.equal(bnn.convert(unconverted)(x), torch.zeros(2, 3))
    assert torch.equal(bnn.convert(_CallsTwice(nn.Linear(3, 3)))(x), torch.zeros(2, 3))


def test_converting_again_attaches_no_second_pass():
    converted = bnn.convert(nn.Linear(3, 3))
    bnn.convert(converted, inplace=True)
    layer = bnn.convert(bnn.BLinear(3, 3), inplace=True)

    assert len(list(_SamplingPass.of(converted))) == 1
    assert len(list(_SamplingPass.of(layer))) == 1


def test_further_parametrizations_see_one_sample_per_pass():
    model = bnn.convert(_ReadsTwice())
    spectral_norm(model.linear)

    assert torch.equal(model(None), torch.zeros(3, 3))


def test_a_failing_forward_pass_ends_the_pass():
    class _Fails(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 3)

        def forward(self, x):
            self.linear(x)
            raise ValueError

    model = bnn.convert(_Fails())

    with pytest.raises(ValueError):
        model(torch.randn(1, 3))
    assert parametrize._cache_enabled == 0
    assert _state.depth == 0 and not _state.samples


def test_cache_samples_can_be_switched_off():
    model = bnn.convert(_ReadsTwice())

    assert bnn.cache_samples(model, enable=False) is model
    assert not torch.equal(model(None), torch.zeros(3, 3))
    bnn.cache_samples(model)
    assert torch.equal(model(None), torch.zeros(3, 3))


def test_mean_sampling_returns_the_location():
    model = bnn.convert(nn.Linear(3, 2))
    location = model.parametrizations.weight.original

    assert bnn.mean_sampling(model) is model
    assert torch.equal(model.weight, location)
    bnn.mean_sampling(model, enable=False)
    assert not torch.equal(model.weight, location)


def test_assigning_to_the_tensor_sets_the_location():
    model = bnn.convert(nn.Linear(3, 2))
    mean = torch.ones(2, 3)

    model.weight = mean
    mean.zero_()

    assert torch.equal(model.parametrizations.weight.original, torch.ones(2, 3))


def test_initializing_in_place_sets_the_location_with_mean_sampling():
    model = bnn.convert(nn.Linear(3, 2))

    nn.init.zeros_(model.weight)
    assert not torch.equal(model.parametrizations.weight.original, torch.zeros(2, 3))
    nn.init.zeros_(bnn.mean_sampling(model).weight)
    assert torch.equal(model.parametrizations.weight.original, torch.zeros(2, 3))


def test_kl_divergence_in_closed_form_needs_no_forward_pass():
    model = bnn.convert(nn.Linear(3, 2), prior=lambda name, value: PriorNormal(0, 1))
    expected = sum(
        distributions.kl_divergence(
            bayesian.posterior.distribution(bayesian._parametrization_list.original),
            distributions.Normal(0.0, 1.0),
        ).sum()
        for bayesian in _bayesian(model)
    )

    torch.testing.assert_close(bnn.kl_divergence(model), expected)
    torch.testing.assert_close(bnn.kl_divergence(model), expected)


def _monte_carlo_model():
    model = bnn.convert(nn.Linear(3, 2, bias=False))
    bayesian = _bayesian(model)[0]
    samples = []
    bayesian.register_forward_hook(lambda module, args, sample: samples.append(sample))
    return model, bayesian, samples


def _estimate(bayesian, samples):
    location = bayesian._parametrization_list.original
    return sum(
        bayesian.posterior.log_prob(location, sample).sum()
        - bayesian.prior.log_prob(sample).sum()
        for sample in samples
    ) / len(samples)


def test_monte_carlo_kl_divergence_averages_the_training_passes():
    model, bayesian, samples = _monte_carlo_model()
    for _ in range(3):
        model(torch.randn(1, 3))

    kl = bnn.kl_divergence(model)

    torch.testing.assert_close(kl, _estimate(bayesian, samples))
    kl.backward()
    assert bayesian.posterior.rho.grad is not None
    assert model.parametrizations.weight.original.grad is not None


def test_monte_carlo_kl_divergence_stays_until_the_next_training_pass():
    model, bayesian, samples = _monte_carlo_model()
    model(torch.randn(1, 3))
    model(torch.randn(1, 3))

    first = bnn.kl_divergence(model)
    assert torch.equal(bnn.kl_divergence(model), first)
    model.eval()(torch.randn(1, 3))
    assert torch.equal(bnn.kl_divergence(model), first)

    model.train()(torch.randn(1, 3))
    torch.testing.assert_close(
        bnn.kl_divergence(model), _estimate(bayesian, samples[-1:])
    )


def test_reset_kl_divergence_discards_the_estimate():
    model, _, _ = _monte_carlo_model()
    model(torch.randn(1, 3))

    assert bnn.reset_kl_divergence(model) is model
    with pytest.raises(RuntimeError, match="none since the estimate was reset"):
        bnn.kl_divergence(model)


def test_monte_carlo_kl_divergence_ignores_passes_in_eval_mode():
    model = bnn.convert(nn.Linear(3, 2)).eval()
    model(torch.randn(1, 3))

    with pytest.raises(RuntimeError, match="training mode"):
        bnn.kl_divergence(model)


def test_kl_divergence_of_a_model_without_bayesian_tensors():
    with pytest.raises(ValueError, match="no Bayesian tensors"):
        bnn.kl_divergence(nn.Linear(3, 2))


def test_drop_priors_keeps_sampling():
    model = bnn.drop_priors(bnn.convert(nn.Linear(3, 2)))
    x = torch.randn(1, 3)

    assert all(bayesian.prior is None for bayesian in _bayesian(model))
    assert not torch.equal(model(x), model(x))
    with pytest.raises(RuntimeError, match="drop_priors"):
        bnn.kl_divergence(model)


def test_to_deterministic_gives_the_plain_model_with_the_means():
    original = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    model = bnn.convert(original)
    x = torch.randn(5, 3)

    deterministic = bnn.to_deterministic(model)

    assert deterministic is model
    assert type(model[0]) is nn.Linear
    assert not _bayesian(model)
    assert not model._forward_pre_hooks and not model._forward_hooks
    assert model.state_dict().keys() == original.state_dict().keys()
    torch.testing.assert_close(model(x), original(x))


def test_to_deterministic_keeps_tied_parameters_tied():
    model = bnn.to_deterministic(bnn.convert(_Tied()))

    assert model.first.weight is model.second.weight


def test_parametrizations_registered_after_converting_stay():
    model = bnn.convert(nn.Linear(3, 2))
    parametrize.register_parametrization(model, "weight", _Double())
    mean = model.parametrizations.weight.original.detach().clone()

    bnn.to_deterministic(model)

    assert [type(p) for p in model.parametrizations.weight] == [_Double]
    torch.testing.assert_close(model.weight, 2 * mean)


@pytest.mark.parametrize("parametrization", ["double", "weight_norm"])
def test_parametrized_tensors_get_their_posterior_around_the_parametrization(
    parametrization,
):
    original = nn.Linear(3, 2)
    if parametrization == "double":
        parametrize.register_parametrization(original, "weight", _Double())
    else:
        weight_norm(original)
    x = torch.randn(4, 3)

    model = bnn.convert(original, prior=lambda name, value: PriorNormal(0, 1))

    assert [type(p).__name__ for p in model.parametrizations.weight][-1] == "Bayesian"
    weight = _bayesian(model)[0]
    expected = distributions.kl_divergence(
        weight.posterior.distribution(original.weight),
        distributions.Normal(0.0, 1.0),
    ).sum()
    torch.testing.assert_close(weight.kl_divergence(), expected)
    torch.testing.assert_close(bnn.mean_sampling(model)(x), original(x))
    bnn.to_deterministic(model)
    assert len(model.parametrizations.weight) == 1
    torch.testing.assert_close(model(x), original(x))


def test_to_deterministic_writes_the_mean_before_further_parametrizations():
    model = bnn.convert(nn.Linear(3, 2), posterior=lambda name, value: _Shifted())
    parametrize.register_parametrization(model, "weight", _Double())
    location = model.parametrizations.weight.original.detach().clone()

    bnn.to_deterministic(model)

    torch.testing.assert_close(model.weight, 2 * (location + 1))


def test_to_deterministic_refuses_a_mean_it_can_not_express():
    model = nn.Linear(3, 2)
    parametrize.register_parametrization(model, "weight", _Double())
    model = bnn.convert(model, posterior=lambda name, value: _Shifted())

    with pytest.raises(ValueError, match="differs from its location"):
        bnn.to_deterministic(model)


def test_copies_are_independent():
    model = bnn.convert(_ReadsTwice())
    model(None)
    model.linear.weight.sum().backward()

    copied = copy.deepcopy(model)
    bnn.to_deterministic(copied)

    assert type(copied.linear) is nn.Linear
    assert torch.equal(model(None), torch.zeros(3, 3))
    assert _bayesian(model)[0].posterior.rho is not None


def test_state_dict_round_trip():
    model = bnn.convert(nn.Linear(3, 2))
    other = bnn.convert(nn.Linear(3, 2))

    other.load_state_dict(model.state_dict())

    torch.testing.assert_close(
        bnn.mean_sampling(other).weight, bnn.mean_sampling(model).weight
    )
    torch.testing.assert_close(
        _bayesian(other)[0].posterior.rho, _bayesian(model)[0].posterior.rho
    )


@pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason="removed in torch 2.16")
def test_tracing_a_converted_model():
    model = bnn.mean_sampling(bnn.convert(_CallsTwice(nn.Linear(3, 3))))
    x = torch.randn(2, 3)

    traced = torch.jit.trace(model, x)

    torch.testing.assert_close(traced(x), model(x))


def test_posterior_parameters_do_not_decay():
    model = bnn.convert(nn.Linear(3, 2), posterior=lambda n, v: DiagonalNormal(-5.0))

    assert all(
        bayesian.posterior._no_weight_decay == ("rho",) for bayesian in _bayesian(model)
    )


@pytest.mark.skipif(
    TORCH_VERSION < COMPILE_MIN_TORCH or CACHE_COMPILE_BROKEN,
    reason="needs torch 2.5, and fails on torch 2.10 to 2.12",
)
def test_compiled_model_samples_once_per_pass():
    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(3, 3)

        def forward(self, x):
            return self.linear(x) - x @ self.linear.weight.T - self.linear.bias

    model = bnn.convert(_Model())
    compiled = torch.compile(model, backend="aot_eager")
    x = torch.randn(2, 3)

    torch.testing.assert_close(compiled(x), torch.zeros(2, 3))
    assert parametrize._cache_enabled == 0 and _state.depth == 0
    (compiled(x).sum() + bnn.kl_divergence(model)).backward()
    assert _bayesian(model)[0].posterior.rho.grad is not None
    sequential = bnn.convert(nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)))
    compiled = torch.compile(sequential, backend="aot_eager")
    assert not torch.equal(compiled(x), compiled(x))
    bnn.mean_sampling(sequential)
    torch.testing.assert_close(compiled(x), sequential(x))


@pytest.mark.skipif(TORCH_VERSION < COMPILE_MIN_TORCH, reason="needs torch 2.5")
def test_compiled_model_without_sample_cache():
    model = bnn.cache_samples(
        bnn.convert(nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))),
        enable=False,
    )
    compiled = torch.compile(model, backend="aot_eager")
    x = torch.randn(2, 3)

    assert not torch.equal(compiled(x), compiled(x))
    (compiled(x).sum() + bnn.kl_divergence(model)).backward()
    assert _bayesian(model)[0].posterior.rho.grad is not None
