import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize

import bnn
from bnn.distributions.posteriors import DiagonalNormal
from bnn.distributions.priors import DiagonalNormal as PriorNormal


@pytest.mark.parametrize(
    ("layer_type", "torch_type", "args", "input_shape"),
    [
        (bnn.BLinear, nn.Linear, (4, 3), (2, 4)),
        (bnn.BConv1d, nn.Conv1d, (4, 6, 3), (2, 4, 9)),
        (bnn.BConv2d, nn.Conv2d, (4, 6, 3), (2, 4, 7, 6)),
        (bnn.BConv3d, nn.Conv3d, (4, 6, 3), (2, 4, 5, 5, 5)),
        (bnn.BConvTranspose1d, nn.ConvTranspose1d, (4, 6, 3), (2, 4, 5)),
        (bnn.BConvTranspose2d, nn.ConvTranspose2d, (4, 6, 3), (2, 4, 5, 5)),
        (bnn.BConvTranspose3d, nn.ConvTranspose3d, (4, 6, 3), (2, 4, 3, 3, 3)),
    ],
)
def test_layers_are_their_torch_layer_with_bayesian_parameters(
    layer_type, torch_type, args, input_shape
):
    layer = layer_type(*args)
    reference = torch_type(*args)
    with torch.no_grad():
        reference.weight.copy_(layer.parametrizations.weight.original)
        reference.bias.copy_(layer.parametrizations.bias.original)
    x = torch.randn(input_shape)

    assert isinstance(layer, torch_type)
    assert parametrize.is_parametrized(layer, "weight")
    assert parametrize.is_parametrized(layer, "bias")
    assert not torch.equal(layer(x), layer(x))
    torch.testing.assert_close(bnn.mean_sampling(layer)(x), reference(x))


def test_layers_take_the_arguments_of_torch():
    layer = bnn.BConv2d(
        4, 6, 3, padding="same", padding_mode="reflect", groups=2, bias=False
    )

    assert layer.padding_mode == "reflect"
    assert layer.bias is None
    assert layer(torch.randn(1, 4, 5, 5)).shape == (1, 6, 5, 5)


def test_layers_take_a_prior_and_a_posterior():
    layer = bnn.BLinear(
        3,
        2,
        prior=lambda name, value: PriorNormal(0.0, 1.0),
        posterior=lambda name, value: DiagonalNormal(
            -3.0 if name == "weight" else -6.0
        ),
    )
    weight = layer.parametrizations.weight[0]

    assert isinstance(weight.prior, PriorNormal)
    assert weight.posterior.rho == -3.0
    assert layer.parametrizations.bias[0].posterior.rho == -6.0


def test_layers_train_inside_a_model():
    model = nn.Sequential(bnn.BLinear(3, 4), nn.ReLU(), bnn.BLinear(4, 1))

    loss = model(torch.randn(5, 3)).sum() + bnn.kl_divergence(model)
    loss.backward()

    assert all(parameter.grad is not None for parameter in model.parameters())
