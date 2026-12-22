import copy
from typing import Callable, TypeVar

import torch
from torch import nn
from torch.nn.utils import parametrize

from bnn.bayesian import (
    Bayesian,
    _attach_sampling_pass,
    _bayesian_tensors,
    _register,
)
from bnn.distributions.posteriors import DiagonalNormal, VariationalDistribution
from bnn.distributions.priors import GaussianMixture, PriorDistribution

ModuleType = TypeVar("ModuleType", bound=nn.Module)
PriorFactory = Callable[[str, torch.Tensor], PriorDistribution]
PosteriorFactory = Callable[[str, torch.Tensor], VariationalDistribution]

_NORMALIZATION = tuple(
    getattr(nn, name)
    for name in ("LayerNorm", "GroupNorm", "RMSNorm")
    if hasattr(nn, name)
) + (nn.modules.batchnorm._NormBase,)


def default_prior(name: str, value: torch.Tensor) -> PriorDistribution:
    """The scale mixture prior from 'Weight Uncertainty in Neural Networks'.

    Most of its mass is in a component with standard deviation 1, which leaves the
    weights free to fit small datasets, and the rest in a narrow one with 0.0025,
    which pulls weights that are not needed to zero. The paper considers both
    values.
    """
    return GaussianMixture(sigma1=1.0, sigma2=0.0025, pi=0.75)


def default_posterior(name: str, value: torch.Tensor) -> VariationalDistribution:
    """A `DiagonalNormal` around the value, with standard deviations of about
    0.007."""
    return DiagonalNormal(rho=torch.empty_like(value).normal_(-5, 0.1))


def _not_normalization(name: str, module: nn.Module) -> bool:
    if isinstance(module, _NORMALIZATION):
        return False
    # Custom classes such as `LlamaRMSNorm` scale and shift the features, unlike,
    # for example, a `NormalizedLinear` with its weight matrix.
    return "norm" not in type(module).__name__.lower() or any(
        sum(size > 1 for size in value.shape) > 1
        for _, value, _ in _convertible(module)
    )


def convert(
    model: ModuleType,
    include: Callable[[str, nn.Module], bool] = _not_normalization,
    prior: PriorFactory = default_prior,
    posterior: PosteriorFactory = default_posterior,
    inplace: bool = False,
) -> ModuleType:
    """Makes the parameters of a model Bayesian.

    Each parameter becomes the location of a posterior, for example the mean of
    a `DiagonalNormal`. Every forward pass samples each parameter once, and with
    `bnn.mean_sampling` the converted model gives the outputs of the original.
    The modules keep their types, so this works for every torch layer, also for
    modules that read the weights of their submodules directly. A parameter that
    already has parametrizations, such as `weight_norm`, gets its posterior
    around their output. The padding row of an embedding stays as it is, and has no
    KL-Divergence.

    A model built from Bayesian layers such as `BLinear` samples each layer once
    per call of the layer. Converting the model makes it sample them once per
    forward pass of the model, also when it calls a layer several times.

    Args:
        model (nn.Module): The model to convert.
        include (callable): Called with the qualified name and each module of the
            model; only the parameters of modules for which it returns True are
            converted. By default, those of all modules except normalization
            layers: those of torch, and modules with "norm" in their class name
            whose parameters are all vectors or scalars.
        prior (callable): Called with the qualified name and the value of each
            parameter, such as "fc.weight", returns its prior. For example,
            `lambda name, value: DiagonalNormal(value, 0.01)` from
            `bnn.distributions.priors` keeps a pretrained model close to its
            weights. Defaults to `default_prior`.
        posterior (callable): Like `prior`, returns the posterior. Defaults to
            `default_posterior`.
        inplace (bool): Whether to change `model` itself instead of a copy.
            Defaults to False.

    Returns:
        The converted model.
    """
    if not inplace:
        model = copy.deepcopy(model)

    inside_parametrizations = {
        id(submodule)
        for module in model.modules()
        if isinstance(module, parametrize.ParametrizationList)
        for submodule in module.modules()
    }
    converted: dict[int, Bayesian] = {}
    for module_name, module in list(model.named_modules()):
        if id(module) in inside_parametrizations or not include(module_name, module):
            continue
        for name, value, key in list(_convertible(module)):
            if key not in converted:
                qualified_name = f"{module_name}.{name}" if module_name else name
                converted[key] = _bayesian(qualified_name, value, prior, posterior)
            _register(module, name, converted[key])

    if any(_bayesian_tensors(model)):
        _attach_sampling_pass(model)
    return model


def _convertible(module: nn.Module):
    """The tensors of a module that are not yet Bayesian, with a key that is the
    same for tied tensors."""
    for name, parameter in module._parameters.items():
        if parameter is not None:
            yield name, parameter, id(parameter)
    if parametrize.is_parametrized(module):
        for name, parametrizations in module.parametrizations.items():
            if not any(isinstance(p, Bayesian) for p in parametrizations):
                yield name, getattr(module, name), id(parametrizations)


def _bayesian(
    name: str,
    parameter: torch.Tensor,
    prior: PriorFactory,
    posterior: PosteriorFactory,
) -> Bayesian:
    value = parameter.detach()
    bayesian = Bayesian(posterior(name, value), prior(name, value))
    bayesian.to(device=value.device, dtype=value.dtype)
    bayesian.requires_grad_(parameter.requires_grad)
    with torch.no_grad():
        sample = bayesian.posterior.rsample(value)
    if sample.shape != value.shape:
        raise ValueError(
            f"The posterior of {name} gives samples of shape {tuple(sample.shape)}, "
            f"but {name} has shape {tuple(value.shape)}."
        )
    return bayesian
