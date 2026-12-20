import pytest
import torch
from torch import nn

import bnn
from bnn.distributions.priors import DiagonalNormal as PriorNormal
from bnn.distributions.priors import GaussianMixture


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d = nn.Conv1d(2, 4, 3, padding=1)
        self.up1d = nn.ConvTranspose1d(4, 2, 3, stride=2, groups=2)
        self.conv2d = nn.Conv2d(2, 4, 3, stride=2, padding=1, groups=2, bias=False)
        self.up2d = nn.ConvTranspose2d(4, 2, 2, stride=2)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(2 * 6 * 6 + 2 * 15, 3))

    def forward(self, x):
        signal = self.up1d(self.conv1d(x.flatten(2)[..., :7]))
        image = self.up2d(self.conv2d(x))
        return self.head(torch.cat([image.flatten(1), signal.flatten(1)], dim=1))


def _input():
    return torch.randn(2, 2, 6, 6)


def test_converted_model_with_mean_sampling_matches_the_original():
    model = _Model().eval()
    converted = bnn.convert(model).eval()

    assert isinstance(converted, bnn.BayesNetWrapper)
    assert isinstance(converted.net.conv1d, bnn.BConv1d)
    assert isinstance(converted.net.up1d, bnn.BConvTranspose1d)
    assert isinstance(converted.net.conv2d, bnn.BConv2d)
    assert isinstance(converted.net.up2d, bnn.BConvTranspose2d)
    assert isinstance(converted.net.head[1], bnn.BLinear)

    x = _input()
    converted.mean_sampling()
    torch.testing.assert_close(converted(x), model(x))


def test_converted_model_samples_and_trains():
    converted = bnn.convert(_Model())

    first, second = converted(_input()), converted(_input())
    assert not torch.equal(first, second)
    assert converted.get_kl_div() > 0

    (first.sum() + converted.get_kl_div()).backward()
    assert converted.net.head[1].weight_posterior.rho.grad is not None


def test_convert_copies_unless_inplace():
    model = _Model()

    bnn.convert(model)
    assert type(model.head[1]) is nn.Linear

    converted = bnn.convert(model, inplace=True)
    assert converted.net is model
    assert isinstance(model.head[1], bnn.BLinear)


def test_convert_keeps_a_bmodule_and_converts_a_single_layer():
    model = bnn.Sequential(nn.Linear(2, 3), nn.ReLU())
    converted = bnn.convert(model)

    assert type(converted) is bnn.Sequential
    assert isinstance(converted[0], bnn.BLinear)
    assert isinstance(bnn.convert(nn.Linear(2, 3)), bnn.BLinear)


def test_convert_only_included_layers():
    converted = bnn.convert(_Model(), include=lambda name, module: name == "head.1")

    assert isinstance(converted.net.head[1], bnn.BLinear)
    assert type(converted.net.conv2d) is nn.Conv2d


def test_convert_with_a_prior_around_the_weights():
    model = nn.Linear(2, 3)
    converted = bnn.convert(model, prior=lambda value: PriorNormal(value, 0.01))

    assert isinstance(converted.weight_prior, PriorNormal)
    assert torch.equal(converted.weight_prior.mean, model.weight.detach())
    assert torch.equal(converted.bias_prior.mean, model.bias.detach())
    assert isinstance(bnn.convert(model).weight_prior, GaussianMixture)


def test_convert_keeps_dtype_mode_and_frozen_parameters():
    model = nn.Linear(2, 3).double().eval().requires_grad_(False)
    converted = bnn.convert(model)

    assert not converted.training
    for tensor in [*converted.parameters(), *converted.buffers()]:
        assert tensor.dtype == torch.float64
    assert not any(parameter.requires_grad for parameter in converted.parameters())


def test_shared_layers_stay_shared():
    shared = nn.Linear(2, 2)
    model = nn.Sequential(shared, shared)
    model.register_module("unset", None)
    converted = bnn.convert(model)

    assert converted.net[0] is converted.net[1]


def test_attention_is_left_as_it_is():
    layer = nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16)
    converted = bnn.convert(layer)

    assert isinstance(converted.net.linear1, bnn.BLinear)
    assert type(converted.net.self_attn.out_proj) is type(layer.self_attn.out_proj)
    converted(torch.randn(5, 3, 8))
    assert converted.get_kl_div() > 0


@pytest.mark.parametrize(
    ("module", "message"),
    [
        (nn.Conv1d(1, 1, 3, padding="same"), "padding='same'"),
        (nn.Conv2d(1, 1, 3, padding=1, padding_mode="reflect"), "padding_mode"),
        (nn.ConvTranspose2d(1, 1, 3, stride=2, output_padding=1), "output_padding"),
    ],
)
def test_unsupported_convolutions_are_named(module, message):
    model = nn.Sequential(nn.Identity(), module)

    with pytest.raises(ValueError, match=f"Can not convert 1: .*{message}"):
        bnn.convert(model)
    assert type(bnn.convert(model, include=lambda name, _: name != "1").net[1]) is (
        type(module)
    )


def test_subclasses_with_their_own_forward_are_left_as_they_are():
    class Scaled(nn.Linear):
        def forward(self, x):
            return super().forward(x) * 2

    class Renamed(nn.Linear):
        pass

    converted = bnn.convert(nn.Sequential(Scaled(2, 2), Renamed(2, 2)))

    assert type(converted.net[0]) is Scaled
    assert isinstance(converted.net[1], bnn.BLinear)
