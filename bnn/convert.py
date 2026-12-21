import copy
from typing import Callable, TypeVar

import torch
from torch import nn
from torch.nn.utils import parametrize

from bnn.bayesian import Bayesian, _register, _SamplingPass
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
    """The scale mixture prior from 'Weight Uncertainty in Neural Networks'."""
    return GaussianMixture(sigma1=0.1, sigma2=0.0005, pi=0.75)


def default_posterior(name: str, value: torch.Tensor) -> VariationalDistribution:
    """A `DiagonalNormal` around the value, with standard deviations of about
    0.007."""
    return DiagonalNormal(rho=torch.empty_like(value).normal_(-5, 0.1))


def _not_normalization(name: str, module: nn.Module) -> bool:
    return not isinstance(module, _NORMALIZATION)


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
    modules that read the weights of their submodules directly.

    Args:
        model (nn.Module): The model to convert.
        include (callable): Called with the qualified name and each module of the
            model; only the parameters of modules for which it returns True are
            converted. By default, those of all modules except normalization
            layers.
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
    sampling_pass = _SamplingPass()
    converted: dict[int, Bayesian] = {}
    for module_name, module in list(model.named_modules()):
        if id(module) in inside_parametrizations or not include(module_name, module):
            continue
        for name, parameter in list(module._parameters.items()):
            if parameter is None:
                continue
            if id(parameter) not in converted:
                qualified_name = f"{module_name}.{name}" if module_name else name
                converted[id(parameter)] = _bayesian(
                    qualified_name, parameter, prior, posterior
                )
            _register(module, name, converted[id(parameter)], sampling_pass)

    if converted:
        sampling_pass.attach(model)
    return model


def _bayesian(
    name: str,
    parameter: nn.Parameter,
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
