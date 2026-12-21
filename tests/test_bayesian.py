import copy

import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize

import bnn
from bnn.distributions.posteriors import DiagonalNormal
from bnn.distributions.priors import DiagonalNormal as PriorNormal


def _bayesian(model):
    return [module for module in model.modules() if isinstance(module, bnn.Bayesian)]


class _ReadsTwice(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3)

    def forward(self, x):
        return self.linear.weight - self.linear.weight


class _Tied(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(3, 3, bias=False)
        self.second = nn.Linear(3, 3, bias=False)
        self.second.weight = self.first.weight

    def forward(self, x):
        return self.first.weight - self.second.weight


def test_each_forward_pass_samples_a_tensor_once():
    model = bnn.convert(_ReadsTwice()).eval()

    assert torch.equal(model(None), torch.zeros(3, 3))
    assert not torch.equal(model.linear.weight, model.linear.weight)


def test_tied_parameters_share_one_posterior_and_sample():
    model = bnn.convert(_Tied())

    assert len(_bayesian(model)) == 1
    assert torch.equal(model(None), torch.zeros(3, 3))


def test_mean_sampling_returns_the_location():
    model = bnn.convert(nn.Linear(3, 2))
    location = model.parametrizations.weight.original

    assert bnn.mean_sampling(model) is model
    assert torch.equal(model.weight, location)
    bnn.mean_sampling(model, enable=False)
    assert not torch.equal(model.weight, location)


def test_kl_divergence_in_closed_form_needs_no_forward_pass():
    model = bnn.convert(nn.Linear(3, 2), prior=lambda name, value: PriorNormal(0, 1))
    expected = sum(
        torch.distributions.kl_divergence(
            bayesian.posterior.distribution(bayesian._parametrization_list.original),
            torch.distributions.Normal(0.0, 1.0),
        ).sum()
        for bayesian in _bayesian(model)
    )

    torch.testing.assert_close(bnn.kl_divergence(model), expected)
    torch.testing.assert_close(bnn.kl_divergence(model), expected)


def test_monte_carlo_kl_divergence_averages_the_training_passes():
    model = bnn.convert(nn.Linear(3, 2, bias=False))
    bayesian = _bayesian(model)[0]
    location = model.parametrizations.weight.original
    samples = []
    bayesian.register_forward_hook(lambda module, args, sample: samples.append(sample))
    for _ in range(3):
        model(torch.randn(1, 3))
    expected = sum(
        bayesian.posterior.log_prob(location, sample).sum()
        - bayesian.prior.log_prob(sample).sum()
        for sample in samples
    ) / len(samples)

    kl = bnn.kl_divergence(model)

    torch.testing.assert_close(kl, expected)
    kl.backward()
    assert bayesian.posterior.rho.grad is not None
    assert location.grad is not None
    with pytest.raises(RuntimeError, match="none since it was last computed"):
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


def test_to_deterministic_refuses_further_parametrizations():
    class _Double(nn.Module):
        def forward(self, x):
            return 2 * x

    model = bnn.convert(nn.Linear(3, 2))
    parametrize.register_parametrization(model, "weight", _Double())

    with pytest.raises(ValueError, match="further parametrizations"):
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


def test_posterior_parameters_do_not_decay():
    model = bnn.convert(nn.Linear(3, 2), posterior=lambda n, v: DiagonalNormal(-5.0))

    assert all(
        bayesian.posterior._no_weight_decay == ("rho",) for bayesian in _bayesian(model)
    )
