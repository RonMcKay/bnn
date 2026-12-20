import pytest
import torch

from bnn.distributions.posteriors import DiagonalNormal
from bnn.distributions.priors import DiagonalNormal as PriorNormal
from bnn.layers.base import _BLayer
from bnn.layers.conv_layers import (
    BConv1d,
    BConv2d,
    BConvTranspose1d,
    BConvTranspose2d,
)
from bnn.layers.core import BModule, _delete_prior_distribution, _set_mean_sampling
from bnn.layers.linear_layers import BLinear
from bnn.utils import Sequential


def test_bmodule_kl_lifecycle_and_controls():
    module = BModule()
    child = BModule()
    module.add_module("child", child)
    module.kl_div = torch.tensor(2.0)
    child.kl_div = torch.tensor(3.0)

    assert module.get_kl_div().item() == 5.0
    module.reset_kl_div()
    assert module.kl_div.item() == 0.0
    module.zero_kl_div()
    assert module.get_kl_div().item() == 0.0

    posterior = DiagonalNormal()
    _set_mean_sampling(posterior, enable=True)
    assert posterior._mean_sampling is True

    layer = BLinear(1, 1)
    _delete_prior_distribution(layer)
    assert layer.weight_prior is None
    assert layer.bias_prior is None
    assert layer.compute_kl_divergence is None


def test_blinear_forward_kl_and_mean_sampling():
    torch.manual_seed(1)
    layer = BLinear(3, 2)
    output = layer(torch.ones(4, 3))

    assert output.shape == torch.Size([4, 2])
    assert torch.isfinite(layer.get_kl_div())
    assert "bias=True" in layer.extra_repr()

    layer.mean_sampling()
    mean_output = layer(torch.ones(4, 3))
    assert torch.equal(mean_output, layer(torch.ones(4, 3)))

    layer.eval()
    previous_kl = layer.get_kl_div().clone()
    layer(torch.ones(4, 3))
    assert torch.equal(layer.get_kl_div(), previous_kl)


def test_blinear_without_bias_and_custom_distributions():
    layer = BLinear(
        2,
        1,
        weight_prior=PriorNormal(0.0, 1.0),
        weight_posterior=DiagonalNormal(
            mean=torch.zeros(1, 2),
            rho=torch.zeros(1, 2),
        ),
        bias=False,
    )
    output = layer(torch.ones(3, 2))

    assert output.shape == torch.Size([3, 1])
    assert layer.bias_prior is None
    assert layer.bias_posterior is None
    assert "bias=False" in layer.extra_repr()


@pytest.mark.parametrize(
    ("layer_type", "input_shape", "expected_spatial"),
    [
        (BConv1d, (2, 1, 5), (3,)),
        (BConv2d, (2, 1, 5, 5), (3, 3)),
        (BConvTranspose1d, (2, 1, 3), (5,)),
        (BConvTranspose2d, (2, 1, 3, 3), (5, 5)),
    ],
)
def test_convolution_layers_forward_and_kl(layer_type, input_shape, expected_spatial):
    layer = layer_type(1, 2, kernel_size=3)
    output = layer(torch.randn(input_shape))

    assert output.shape[0] == input_shape[0]
    assert output.shape[1] == 2
    assert tuple(output.shape[2:]) == expected_spatial
    assert torch.isfinite(layer.get_kl_div())

    layer.eval()
    previous_kl = layer.get_kl_div().clone()
    layer(torch.randn(input_shape))
    assert torch.equal(layer.get_kl_div(), previous_kl)
    assert "bias=False" not in layer.extra_repr()


@pytest.mark.parametrize(
    ("layer_type", "reference_type", "input_shape"),
    [
        (BConv1d, torch.nn.Conv1d, (2, 4, 5)),
        (BConv2d, torch.nn.Conv2d, (2, 4, 5, 5)),
        (BConvTranspose1d, torch.nn.ConvTranspose1d, (2, 4, 3)),
        (BConvTranspose2d, torch.nn.ConvTranspose2d, (2, 4, 3, 3)),
    ],
)
def test_grouped_convolutions_match_torch(layer_type, reference_type, input_shape):
    layer = layer_type(4, 6, kernel_size=3, groups=2)
    reference = reference_type(4, 6, kernel_size=3, groups=2)

    assert layer.weight_posterior.mean.shape == reference.weight.shape
    assert layer.bias_posterior.mean.shape == reference.bias.shape
    assert (
        layer(torch.randn(input_shape)).shape
        == reference(torch.randn(input_shape)).shape
    )


def test_convolution_layers_without_bias_and_group_validation():
    layer = BConv2d(1, 2, kernel_size=3, bias=False)
    output = layer(torch.randn(2, 1, 5, 5))

    assert output.shape == torch.Size([2, 2, 3, 3])
    assert "bias=False" in layer.extra_repr()

    with pytest.raises(ValueError, match="in_channels"):
        BConv1d(3, 2, kernel_size=3, groups=2)
    with pytest.raises(ValueError, match="out_channels"):
        BConv1d(2, 3, kernel_size=3, groups=2)


@pytest.mark.parametrize("padding_mode", ["reflect", "replicate", "circular"])
def test_bconv1d_rejects_unsupported_padding_modes(padding_mode):
    with pytest.raises(ValueError, match=f"got '{padding_mode}'"):
        BConv1d(1, 1, kernel_size=3, padding=1, padding_mode=padding_mode)


def test_bmodule_mean_sampling_and_drop_priors():
    layer = BLinear(2, 1)
    layer.mean_sampling()
    assert layer.weight_posterior._mean_sampling is True
    assert layer.bias_posterior._mean_sampling is True

    layer.drop_priors()
    assert layer.weight_prior is None
    assert layer.bias_prior is None
    assert layer.compute_kl_divergence is None


@pytest.mark.parametrize(
    ("layer", "input_shape"),
    [
        (BLinear(2, 1), (3, 2)),
        (BConv1d(1, 2, kernel_size=3), (2, 1, 5)),
        (BConv2d(1, 2, kernel_size=3), (2, 1, 5, 5)),
        (BConvTranspose1d(1, 2, kernel_size=3), (2, 1, 3)),
        (BConvTranspose2d(1, 2, kernel_size=3), (2, 1, 3, 3)),
    ],
)
def test_layers_run_in_training_mode_after_drop_priors(layer, input_shape):
    layer.drop_priors()
    layer.train()
    layer.zero_kl_div()

    layer(torch.randn(input_shape))

    assert layer.get_kl_div().item() == 0.0


def test_bmodule_drop_unused_parameters():
    model = Sequential(BLinear(2, 3), BConv1d(3, 1, kernel_size=1))
    model.drop_unused_parameters()

    posteriors = [
        module for module in model.modules() if isinstance(module, DiagonalNormal)
    ]
    assert len(posteriors) == 4
    assert all(posterior.rho is None for posterior in posteriors)
    assert all(posterior._mean_sampling for posterior in posteriors)
    assert all(name.endswith("mean") for name, _ in model.named_parameters())


def test_bmodule_deprecated_drop_keyword_warns_once():
    layer = BLinear(2, 1)

    with pytest.warns(DeprecationWarning):
        with pytest.raises(ValueError, match="enable=False"):
            layer.mean_sampling(enable=False, drop_unused_parameters=True)
    assert layer.weight_posterior.rho is not None

    with pytest.warns(DeprecationWarning) as record:
        layer.mean_sampling(drop_unused_parameters=True)
    assert len(record) == 1
    assert record[0].filename == __file__
    assert layer.weight_posterior.rho is None
    assert layer.bias_posterior.rho is None
    assert layer.weight_posterior._mean_sampling is True


def test_bmodule_configuration_methods_return_self_for_chaining():
    model = Sequential(BLinear(2, 3), BConv1d(3, 1, kernel_size=1))

    assert model.mean_sampling() is model
    assert model.mean_sampling(enable=False) is model
    assert model.drop_unused_parameters().drop_priors().eval() is model
    assert all(name.endswith("mean") for name, _ in model.named_parameters())
    assert model[0].weight_prior is None
    assert model[0].weight_posterior._mean_sampling is True

    layer = BLinear(2, 1)
    with pytest.warns(DeprecationWarning):
        assert layer.mean_sampling(drop_unused_parameters=True) is layer


@pytest.mark.parametrize(
    ("layer", "reference", "input_shape"),
    [
        (BLinear(4, 3), torch.nn.Linear(4, 3), (2, 4)),
        (BLinear(4, 3, bias=False), torch.nn.Linear(4, 3, bias=False), (2, 4)),
        (
            BConv1d(4, 6, 3, stride=2, padding=1, dilation=2, groups=2),
            torch.nn.Conv1d(4, 6, 3, stride=2, padding=1, dilation=2, groups=2),
            (2, 4, 9),
        ),
        (
            BConv2d(4, 6, (3, 2), stride=(2, 1), padding=1, groups=2, bias=False),
            torch.nn.Conv2d(
                4, 6, (3, 2), stride=(2, 1), padding=1, groups=2, bias=False
            ),
            (2, 4, 7, 6),
        ),
        (
            BConvTranspose1d(4, 6, 3, stride=2, padding=1, dilation=2, groups=2),
            torch.nn.ConvTranspose1d(
                4, 6, 3, stride=2, padding=1, dilation=2, groups=2
            ),
            (2, 4, 5),
        ),
        (
            BConvTranspose2d(4, 6, 3, stride=2, padding=1, groups=2),
            torch.nn.ConvTranspose2d(4, 6, 3, stride=2, padding=1, groups=2),
            (2, 4, 5, 5),
        ),
    ],
)
def test_layers_with_mean_sampling_match_torch(layer, reference, input_shape):
    layer.mean_sampling()
    with torch.no_grad():
        reference.weight.copy_(layer.weight_posterior.mean)
        if layer.bias:
            reference.bias.copy_(layer.bias_posterior.mean)
    x = torch.randn(input_shape)

    torch.testing.assert_close(layer(x), reference(x))


def test_given_distributions_replace_the_defaults_without_drawing_them():
    distributions = dict(
        weight_prior=PriorNormal(0.0, 1.0),
        weight_posterior=DiagonalNormal(mean=torch.zeros(3, 4), rho=torch.zeros(3, 4)),
        bias_prior=PriorNormal(0.0, 1.0),
        bias_posterior=DiagonalNormal(mean=torch.zeros(3), rho=torch.zeros(3)),
    )
    rng_state = torch.get_rng_state()

    layer = BLinear(4, 3, **distributions)

    assert torch.equal(torch.get_rng_state(), rng_state)
    for name, distribution in distributions.items():
        assert getattr(layer, name) is distribution


class _BScale(_BLayer):
    def __init__(self, features: int):
        super().__init__(weight_shape=(features,), bias_shape=(features,))

    def _apply_layer(self, x, weight, bias):
        return x * weight + bias


def test_custom_layer_gets_sampling_kl_and_configuration_from_the_base_class():
    layer = _BScale(3)
    x = torch.ones(2, 3)

    layer(x)
    kl = layer.get_kl_div()
    assert kl.item() != 0.0
    layer.eval()(x)
    assert torch.equal(layer.get_kl_div(), kl)

    layer.drop_unused_parameters()
    expected = layer.weight_posterior.mean + layer.bias_posterior.mean
    torch.testing.assert_close(layer(x), expected.expand(2, 3))

    with pytest.raises(NotImplementedError):
        _BLayer(weight_shape=(1,), bias_shape=None)(x)
