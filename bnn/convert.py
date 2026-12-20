import copy
from typing import Callable, Optional

import torch
from torch import nn

from bnn.distributions.posteriors import VariationalDistribution
from bnn.distributions.priors import PriorDistribution
from bnn.layers import (
    BConv1d,
    BConv2d,
    BConvTranspose1d,
    BConvTranspose2d,
    BLinear,
    BModule,
)
from bnn.layers.base import _BLayer, _default_posterior
from bnn.utils import BayesNetWrapper

PriorFactory = Callable[[str, torch.Tensor], PriorDistribution]
PosteriorFactory = Callable[[str, torch.Tensor], VariationalDistribution]


def _distributions(
    module: nn.Module,
    name: str,
    prior: Optional[PriorFactory],
    posterior: Optional[PosteriorFactory],
) -> dict:
    distributions = {}
    for parameter_name in ("weight", "bias"):
        value = getattr(module, parameter_name)
        if value is None:
            continue
        value = value.detach().clone()
        qualified_name = f"{name}.{parameter_name}" if name else parameter_name
        distributions[f"{parameter_name}_posterior"] = (
            _default_posterior(value)
            if posterior is None
            else posterior(qualified_name, value)
        )
        if prior is not None:
            distributions[f"{parameter_name}_prior"] = prior(qualified_name, value)
    return distributions


def _linear(module: nn.Linear, **factories) -> BLinear:
    return BLinear(
        module.in_features,
        module.out_features,
        bias=module.bias is not None,
        **_distributions(module, **factories),
    )


def _conv(bayesian_type: type[_BLayer]) -> Callable[..., _BLayer]:
    def convert_conv(module: nn.Module, **factories) -> _BLayer:
        unsupported = []
        if isinstance(module.padding, str):
            unsupported.append(f"padding={module.padding!r}")
        if module.padding_mode != "zeros":
            unsupported.append(f"padding_mode={module.padding_mode!r}")
        if any(module.output_padding):
            unsupported.append(f"output_padding={module.output_padding}")
        if unsupported:
            raise ValueError(
                f"{bayesian_type.__name__} does not support {', '.join(unsupported)}."
            )
        return bayesian_type(
            module.in_channels,
            module.out_channels,
            module.kernel_size,
            stride=module.stride,
            padding=module.padding,
            dilation=module.dilation,
            groups=module.groups,
            bias=module.bias is not None,
            **_distributions(module, **factories),
        )

    return convert_conv


_CONVERSIONS: dict[type[nn.Module], Callable[..., _BLayer]] = {
    nn.Linear: _linear,
    nn.Conv1d: _conv(BConv1d),
    nn.Conv2d: _conv(BConv2d),
    nn.ConvTranspose1d: _conv(BConvTranspose1d),
    nn.ConvTranspose2d: _conv(BConvTranspose2d),
}

# These read the weights of their submodules directly instead of calling them.
_OPAQUE: tuple[type[nn.Module], ...] = (
    nn.MultiheadAttention,
    nn.TransformerEncoderLayer,
)


def _conversion(module: nn.Module) -> Optional[Callable[..., _BLayer]]:
    for torch_type, conversion in _CONVERSIONS.items():
        if (
            isinstance(module, torch_type)
            and type(module).forward is torch_type.forward
        ):
            return conversion
    return None


def convert(
    model: nn.Module,
    include: Optional[Callable[[str, nn.Module], bool]] = None,
    prior: Optional[PriorFactory] = None,
    posterior: Optional[PosteriorFactory] = None,
    inplace: bool = False,
) -> BModule:
    """Replaces the layers of a model by their Bayesian versions.

    Every layer type that has a Bayesian version in `bnn` is converted, also
    subclasses that keep the forward of their base class. Every other module
    stays as it is, and so do the layers inside modules that read their weights
    directly, such as `nn.MultiheadAttention`.

    Args:
        model (nn.Module): The model to convert.
        include (callable, optional): Called with the qualified name and the module
            of every convertible layer; only layers for which it returns True are
            converted. By default, all of them are.
        prior (callable, optional): Called with the qualified name and the value of
            each weight and bias, such as "fc.weight", returns its prior. For
            example, `lambda name, value: DiagonalNormal(value, 0.01)` from
            `bnn.distributions.priors` keeps the model close to the converted
            weights. By default, the layers get their default prior.
        posterior (callable, optional): Like `prior`, returns the posterior. By
            default, a `DiagonalNormal` with the value as mean.
        inplace (bool): Whether to change `model` itself instead of a copy.
            Defaults to False.

    Returns:
        BModule: The converted model, wrapped in a `BayesNetWrapper` if it is no
        `BModule` itself.
    """
    if not inplace:
        model = copy.deepcopy(model)

    converted: dict[int, nn.Module] = {}

    def convert_module(name: str, module: nn.Module) -> nn.Module:
        if id(module) in converted:
            return converted[id(module)]
        conversion = _conversion(module)
        if conversion is not None and (include is None or include(name, module)):
            try:
                bayesian = conversion(
                    module, name=name, prior=prior, posterior=posterior
                )
            except ValueError as error:
                location = name or "the model"
                raise ValueError(f"Can not convert {location}: {error}") from error
            bayesian.to(device=module.weight.device, dtype=module.weight.dtype)
            bayesian.train(module.training)
            for parameter in bayesian.parameters():
                parameter.requires_grad_(module.weight.requires_grad)
            converted[id(module)] = bayesian
            return bayesian

        converted[id(module)] = module
        if not isinstance(module, _OPAQUE):
            # Not `named_children()`, which skips repeated children.
            for child_name, child in list(module._modules.items()):
                if child is None:
                    continue
                qualified_name = f"{name}.{child_name}" if name else child_name
                new_child = convert_module(qualified_name, child)
                if new_child is not child:
                    setattr(module, child_name, new_child)
        return module

    model = convert_module("", model)
    return model if isinstance(model, BModule) else BayesNetWrapper(model)
