from collections.abc import Iterator
from typing import Optional, TypeVar

import torch
from torch import distributions, nn
from torch.nn.utils import parametrize

from bnn.distributions.posteriors import VariationalDistribution
from bnn.distributions.priors import PriorDistribution

ModuleType = TypeVar("ModuleType", bound=nn.Module)


class _SamplingPass:
    """Counts the forward passes of a model, so that each of its Bayesian
    parameters is sampled once per pass, however often the pass reads it."""

    def __init__(self):
        self.count = 0
        self.active = False
        self.parameters: list["Bayesian"] = []

    def start(self, module, args):
        self.count += 1
        self.active = True

    def end(self, module, args, output):
        self.active = False
        for parameter in self.parameters:
            parameter._sample = None

    def attach(self, module: nn.Module) -> None:
        module.register_forward_pre_hook(self.start)
        module.register_forward_hook(self.end)

    def detach(self, module: nn.Module) -> None:
        for hooks in (module._forward_pre_hooks, module._forward_hooks):
            for key, hook in list(hooks.items()):
                if getattr(hook, "__self__", None) is self:
                    del hooks[key]


class Bayesian(nn.Module):
    """Parametrization that makes a tensor of a module Bayesian.

    The tensor itself stays in the module and is the location of the posterior,
    for example the mean of a `DiagonalNormal`. Reading the tensor returns a
    sample from the posterior, or the location with mean sampling.

    Register it with `bnn.convert`, which also makes sure that every forward pass
    samples each tensor once.
    """

    def __init__(
        self,
        posterior: VariationalDistribution,
        prior: Optional[PriorDistribution] = None,
    ):
        super().__init__()
        self.posterior = posterior
        self.prior = prior
        self.mean_sampling = False
        self._pass: Optional[_SamplingPass] = None
        self._sample: Optional[torch.Tensor] = None
        self._sample_pass = -1
        self._has_closed_form: Optional[bool] = None
        self._kl_sum: Optional[torch.Tensor] = None
        self._kl_count = 0

    def __getstate__(self) -> dict:
        # Samples and KL estimates belong to the computation graph of a forward
        # pass, which a copy does not share.
        return {
            **super().__getstate__(),
            "_sample": None,
            "_kl_sum": None,
            "_kl_count": 0,
        }

    def forward(self, location: torch.Tensor) -> torch.Tensor:
        if self.mean_sampling:
            return self.posterior.mean(location)
        if self._sample is not None and self._sample_pass == self._pass.count:
            return self._sample

        sample = self.posterior.rsample(location)
        if self.training and self.prior is not None and not self._closed_form(location):
            estimate = (
                self.posterior.log_prob(location, sample).sum()
                - self.prior.log_prob(sample).sum()
            )
            self._kl_sum = estimate if self._kl_sum is None else self._kl_sum + estimate
            self._kl_count += 1
        if self._pass is not None and self._pass.active:
            self._sample, self._sample_pass = sample, self._pass.count
        return sample

    def _closed_form(self, location: torch.Tensor) -> bool:
        if self._has_closed_form is None:
            with torch.no_grad():
                try:
                    distributions.kl_divergence(
                        self.posterior.distribution(location),
                        self.prior._distribution(),
                    )
                    self._has_closed_form = True
                except NotImplementedError:
                    self._has_closed_form = False
        return self._has_closed_form

    def kl_divergence(self) -> torch.Tensor:
        if self.prior is None:
            raise RuntimeError(
                "The KL-Divergence needs a prior, but it was dropped by "
                "`bnn.drop_priors`."
            )
        location = self._parametrization_list.original
        if self._closed_form(location):
            return distributions.kl_divergence(
                self.posterior.distribution(location),
                self.prior._distribution(),
            ).sum()
        if self._kl_count == 0:
            raise RuntimeError(
                "Without a closed form, the KL-Divergence is estimated from the "
                "samples of the forward passes in training mode, but there was "
                "none since it was last computed."
            )
        kl = self._kl_sum / self._kl_count
        self._kl_sum, self._kl_count = None, 0
        return kl


def _own_class(module: nn.Module) -> None:
    # A deepcopy shares the parametrized class with the original, and adding or
    # removing a parametrization changes the properties of that class.
    if parametrize.is_parametrized(module):
        cls = type(module)
        module.__class__ = type(cls.__name__, cls.__bases__, dict(cls.__dict__))


def _register(
    module: nn.Module, name: str, bayesian: Bayesian, sampling_pass: _SamplingPass
) -> None:
    _own_class(module)
    parametrize.register_parametrization(module, name, bayesian, unsafe=True)
    parametrization_list = module.parametrizations[name]
    if not hasattr(bayesian, "_parametrization_list"):
        # Not a submodule: the parametrization list already holds this module.
        object.__setattr__(bayesian, "_parametrization_list", parametrization_list)
        bayesian._pass = sampling_pass
        sampling_pass.parameters.append(bayesian)


def _bayesian_parameters(model: nn.Module) -> Iterator[Bayesian]:
    for module in model.modules():
        if isinstance(module, Bayesian):
            yield module


def kl_divergence(model: nn.Module) -> torch.Tensor:
    """KL-Divergence of the posteriors of all Bayesian tensors of a model from
    their priors.

    It is computed in closed form where `torch.distributions` has one. Otherwise
    it is the Monte Carlo estimate from the samples of the forward passes in
    training mode since the last call, averaged over these passes.
    """
    kl = [parameter.kl_divergence() for parameter in _bayesian_parameters(model)]
    if not kl:
        raise ValueError("The model has no Bayesian tensors.")
    return sum(kl)


def mean_sampling(model: ModuleType, enable: bool = True) -> ModuleType:
    """Makes all Bayesian tensors of a model return the mean of their posterior
    instead of a sample, or random samples again with `enable=False`.

    Returns:
        The model, so that calls can be chained.
    """
    for parameter in _bayesian_parameters(model):
        parameter.mean_sampling = enable
    return model


def drop_priors(model: ModuleType) -> ModuleType:
    """Removes the priors from all Bayesian tensors of a model.

    The priors are only needed for the KL-Divergence in training. Use this to
    deploy a model that keeps sampling, for example to estimate uncertainties.

    Returns:
        The model, so that calls can be chained.
    """
    for parameter in _bayesian_parameters(model):
        parameter.prior = None
    return model


def to_deterministic(model: ModuleType) -> ModuleType:
    """Replaces every Bayesian tensor of a model by the mean of its posterior.

    The result is the plain torch model, with a state dict that fits the
    original architecture. Use this to deploy a model that was Bayesian only
    for the regularization in training.

    Returns:
        The model, so that calls can be chained.
    """
    emptied: set[_SamplingPass] = set()
    for module in list(model.modules()):
        if not parametrize.is_parametrized(module):
            continue
        _own_class(module)
        for name, parametrization_list in list(module.parametrizations.items()):
            bayesian = parametrization_list[0]
            if not isinstance(bayesian, Bayesian):
                continue
            if len(parametrization_list) > 1:
                raise ValueError(
                    f"Can not make {name} deterministic: it has further "
                    "parametrizations besides `Bayesian`."
                )
            bayesian.mean_sampling = True
            parametrize.remove_parametrizations(module, name, leave_parametrized=True)
            if bayesian._pass is not None and bayesian in bayesian._pass.parameters:
                bayesian._pass.parameters.remove(bayesian)
                emptied.add(bayesian._pass)

    for sampling_pass in emptied:
        if not sampling_pass.parameters:
            for module in model.modules():
                sampling_pass.detach(module)
    return model
