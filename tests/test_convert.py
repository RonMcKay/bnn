import copy

import pytest
import torch
from torch import nn
from torch.nn.utils import parametrize

import bnn
from bnn.convert import default_prior
from bnn.distributions.posteriors import DiagonalNormal
from bnn.distributions.priors import DiagonalNormal as PriorNormal
from bnn.distributions.priors import GaussianMixture


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 4, 3, padding="same", padding_mode="reflect")
        self.norm = nn.BatchNorm2d(4)
        self.up = nn.ConvTranspose2d(4, 2, 3, stride=2, output_padding=1, bias=False)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(2 * 14 * 14, 3))

    def forward(self, x):
        return self.head(self.up(self.norm(self.conv(x))))


def _input():
    return torch.randn(2, 2, 6, 6)


def _bayesian(model):
    return [module for module in model.modules() if isinstance(module, bnn.Bayesian)]


def _assert_mean_sampling_matches(model, *inputs):
    model.eval()
    converted = bnn.mean_sampling(bnn.convert(model).eval())
    with torch.no_grad():
        torch.testing.assert_close(converted(*inputs), model(*inputs))
    return converted


def test_converted_model_keeps_its_modules_and_with_mean_sampling_its_outputs():
    model = _Model()
    converted = _assert_mean_sampling_matches(model, _input())

    assert isinstance(converted, _Model)
    assert isinstance(converted.conv, nn.Conv2d)
    assert parametrize.is_parametrized(converted.conv, "weight")
    assert parametrize.is_parametrized(converted.head[1], "bias")


def test_normalization_layers_stay_deterministic_by_default():
    converted = bnn.convert(_Model())

    assert not parametrize.is_parametrized(converted.norm)
    assert len(_bayesian(converted)) == 5


def test_converted_model_samples_and_trains():
    converted = bnn.convert(_Model())

    first, second = converted(_input()), converted(_input())
    assert not torch.equal(first, second)

    (first.sum() + bnn.kl_divergence(converted)).backward()
    assert all(
        bayesian.posterior.rho.grad is not None for bayesian in _bayesian(converted)
    )


def test_convert_copies_unless_inplace():
    model = _Model()

    bnn.convert(model)
    assert not parametrize.is_parametrized(model.conv)

    assert bnn.convert(model, inplace=True) is model
    assert parametrize.is_parametrized(model.conv)


def test_convert_only_included_modules():
    converted = bnn.convert(_Model(), include=lambda name, module: name == "head.1")

    assert parametrize.is_parametrized(converted.head[1])
    assert not parametrize.is_parametrized(converted.conv)


def test_convert_with_a_prior_around_the_weights():
    model = nn.Linear(2, 3)
    converted = bnn.convert(model, prior=lambda _, value: PriorNormal(value, 0.01))
    weight, bias = _bayesian(converted)

    assert torch.equal(weight.prior.mean, model.weight.detach())
    assert torch.equal(bias.prior.mean, model.bias.detach())
    assert isinstance(_bayesian(bnn.convert(model))[0].prior, GaussianMixture)


def test_convert_with_distributions_per_parameter_name():
    names = []

    def posterior(name, value):
        names.append(name)
        return DiagonalNormal(rho=-3.0 if name.startswith("head") else -6.0)

    converted = bnn.convert(_Model(), posterior=posterior)

    assert names == [
        "conv.weight",
        "conv.bias",
        "up.weight",
        "head.1.weight",
        "head.1.bias",
    ]
    assert converted.head[1].parametrizations.weight[0].posterior.rho == -3.0
    assert converted.conv.parametrizations.weight[0].posterior.rho == -6.0

    names.clear()
    bnn.convert(nn.Linear(1, 1), posterior=posterior)
    assert names == ["weight", "bias"]


def test_convert_checks_the_shape_of_the_samples():
    with pytest.raises(ValueError, match=r"samples of shape \(2, 2\), but weight"):
        bnn.convert(
            nn.Linear(2, 1, bias=False),
            posterior=lambda name, value: DiagonalNormal(rho=torch.zeros(2, 2)),
        )


def test_convert_keeps_dtype_mode_and_frozen_parameters():
    model = nn.Linear(2, 3).double().eval().requires_grad_(False)
    converted = bnn.convert(model)

    assert not converted.training
    for tensor in [*converted.parameters(), *converted.buffers()]:
        assert tensor.dtype == torch.float64
    assert not any(parameter.requires_grad for parameter in converted.parameters())


def test_shared_modules_are_converted_once():
    shared = nn.Linear(2, 2)
    model = nn.Sequential(shared, shared)
    model.register_module("unset", None)
    converted = bnn.convert(model)

    assert converted[0] is converted[1]
    assert len(_bayesian(converted)) == 2


def test_converting_again_converts_only_the_remaining_parameters():
    once = bnn.convert(_Model(), include=lambda name, module: name == "conv")
    twice = bnn.convert(once, prior=lambda name, value: PriorNormal(0, 1))

    assert isinstance(_bayesian(twice.conv)[0].prior, GaussianMixture)
    assert isinstance(_bayesian(twice.head)[0].prior, PriorNormal)
    assert parametrize.is_parametrized(once.conv)
    assert not parametrize.is_parametrized(once.head[1])


def test_default_prior_is_the_scale_mixture():
    prior = default_prior("weight", torch.zeros(1))

    assert isinstance(prior, GaussianMixture)
    assert prior.pi == 0.75
    assert prior.normal1.std == 1.0
    assert prior.normal2.std == 0.0025


def test_the_default_prior_lets_a_model_learn_from_little_data():
    torch.manual_seed(0)
    x = torch.randn(200, 4)
    y = (x[:, 0] > 0).long()
    model = bnn.convert(nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 2)))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    for _ in range(300):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        (loss + bnn.kl_divergence(model) / len(x)).backward()
        optimizer.step()

    bnn.mean_sampling(model)
    assert (model(x).argmax(1) == y).float().mean() > 0.9


def test_loading_a_state_dict_restores_the_prior_it_was_trained_with():
    saved = bnn.convert(
        nn.Linear(2, 2), prior=lambda *_: GaussianMixture(0.1, 0.0005, 0.5)
    )
    loaded = bnn.convert(nn.Linear(2, 2))
    loaded.load_state_dict(saved.state_dict())

    for tensor in _bayesian(loaded):
        assert tensor.prior.normal1.std == pytest.approx(0.1)
        assert tensor.prior.normal2.std == pytest.approx(0.0005)
        assert tensor.prior.pi == 0.5


def test_torch_transformer():
    model = nn.Transformer(
        d_model=16,
        nhead=2,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=32,
        dropout=0.0,
        batch_first=True,
    )
    source, target = torch.randn(2, 5, 16), torch.randn(2, 3, 16)

    converted = _assert_mean_sampling_matches(model, source, target)
    bnn.mean_sampling(converted, enable=False).train()
    converted(source, target)
    assert bnn.kl_divergence(converted) > 0
    assert parametrize.is_parametrized(converted.encoder.layers[0].linear1)
    assert parametrize.is_parametrized(converted.encoder.layers[0].self_attn)


@pytest.mark.parametrize("name", ["RNN", "LSTM", "GRU"])
def test_recurrent_layers(name):
    model = getattr(nn, name)(3, 4, num_layers=2, bidirectional=True)
    x = torch.randn(5, 2, 3)

    model.eval()
    converted = bnn.mean_sampling(bnn.convert(model).eval())
    with torch.no_grad():
        torch.testing.assert_close(converted(x)[0], model(x)[0])

    bnn.mean_sampling(converted, enable=False).train()
    output = converted(x)[0]
    assert not torch.equal(output, converted(x)[0])
    (output.sum() + bnn.kl_divergence(converted)).backward()
    assert all(b.posterior.rho.grad is not None for b in _bayesian(converted))


@pytest.mark.parametrize("name", ["RNN", "LSTM", "GRU"])
@pytest.mark.parametrize("use", ["forward", "to"])
def test_recurrent_layers_can_be_copied_after_use(name, use):
    model = bnn.convert(nn.Sequential(getattr(nn, name)(3, 4)))
    x = torch.randn(5, 2, 3)
    if use == "forward":
        model(x)[0].sum().backward()
    else:
        model.double().float()

    copied = copy.deepcopy(model)
    bnn.mean_sampling(model)
    bnn.mean_sampling(copied)
    torch.testing.assert_close(copied(x)[0], model(x)[0])

    # The copy uses its own weights, not those of the original.
    with torch.no_grad():
        for parameter in copied.parameters():
            parameter.zero_()
    assert torch.count_nonzero(copied(x)[0]) == 0
    assert torch.count_nonzero(model(x)[0]) > 0

    deterministic = bnn.to_deterministic(copy.deepcopy(model))
    torch.testing.assert_close(deterministic[0](x)[0], model(x)[0])


@pytest.mark.parametrize("layer", [nn.Embedding, nn.EmbeddingBag])
def test_embeddings(layer):
    model = layer(6, 4)

    converted = _assert_mean_sampling_matches(model, torch.tensor([[0, 5], [2, 1]]))
    assert len(_bayesian(converted)) == 1


@pytest.mark.parametrize("padding_idx", [0, 2, -1])
@pytest.mark.parametrize("prior", [default_prior, lambda *_: PriorNormal(0, 1)])
def test_the_padding_row_of_an_embedding_stays_as_it_is(padding_idx, prior):
    model = bnn.convert(nn.Embedding(5, 4, padding_idx=padding_idx), prior=prior)
    row = model.padding_idx
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)

    for _ in range(3):
        optimizer.zero_grad()
        output = model(torch.arange(5))
        assert torch.count_nonzero(output[row]) == 0
        assert torch.count_nonzero(output) == 4 * 4
        (output.sum() + bnn.kl_divergence(model)).backward()
        optimizer.step()

    rho_grad = _bayesian(model)[0].posterior.rho.grad
    assert torch.count_nonzero(rho_grad[row]) == 0
    assert torch.count_nonzero(rho_grad) == 4 * 4


def test_the_padding_row_keeps_a_value_other_than_zero():
    model = nn.Embedding(5, 4, padding_idx=1)
    nn.init.ones_(model.weight)

    assert torch.equal(bnn.convert(model)(torch.tensor(1)), torch.ones(4))


def test_the_padding_row_with_a_posterior_whose_mean_is_not_its_location():
    class _Shifted(DiagonalNormal):
        def mean(self, location):
            return location + 1

    model = bnn.convert(
        nn.Embedding(3, 2, padding_idx=0), posterior=lambda *_: _Shifted(rho=-3.0)
    )
    mean = bnn.mean_sampling(model).weight.detach().clone()

    assert torch.count_nonzero(mean[0]) == 0
    assert torch.equal(mean[1:], model.parametrizations.weight.original[1:] + 1)
    assert torch.equal(bnn.to_deterministic(model).weight, mean)


@pytest.mark.parametrize("embedding_first", [True, False])
def test_the_padding_row_of_a_tied_embedding(embedding_first):
    embedding, linear = nn.Embedding(5, 4, padding_idx=0), nn.Linear(4, 5, bias=False)
    linear.weight = embedding.weight
    layers = [embedding, linear] if embedding_first else [linear, embedding]
    model = bnn.convert(nn.ModuleList(layers))

    assert len(_bayesian(model)) == 1
    for layer in model:
        assert torch.count_nonzero(layer.weight[0]) == 0
        assert torch.count_nonzero(layer.weight) == 4 * 4


class _CustomRMSNorm(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(shape))


class _NormalizedLinear(nn.Linear):
    pass


def test_custom_normalization_layers_stay_deterministic_by_default():
    model = nn.ModuleList(
        [_CustomRMSNorm(4), _CustomRMSNorm((1, 4, 1, 1)), _NormalizedLinear(4, 3)]
    )
    converted = bnn.convert(model)

    assert not parametrize.is_parametrized(converted[0])
    assert not parametrize.is_parametrized(converted[1])
    assert parametrize.is_parametrized(converted[2], "weight")
    assert parametrize.is_parametrized(converted[2], "bias")

    everything = bnn.convert(model, include=lambda name, module: True)
    assert parametrize.is_parametrized(everything[0], "weight")


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("mobilenet_v3_small", {}),
        (
            "VisionTransformer",
            dict(
                image_size=32,
                patch_size=16,
                num_layers=1,
                num_heads=2,
                hidden_dim=16,
                mlp_dim=32,
            ),
        ),
        ("swin_t", {}),
    ],
)
def test_torchvision_models(name, kwargs):
    models = pytest.importorskip("torchvision.models")
    model = getattr(models, name)(**kwargs)

    _assert_mean_sampling_matches(model, torch.randn(1, 3, 32, 32))
