from collections.abc import Iterator
from typing import Optional, TypeVar

import torch
from torch import distributions, nn
from torch.nn.utils import parametrize

from bnn.distributions.posteriors import VariationalDistribution
from bnn.distributions.priors import PriorDistribution

ModuleType = TypeVar("ModuleType", bound=nn.Module)


class _PassState:
    def __init__(self):
        self.depth = 0
        self.contexts: list = []
        self.samples: dict[int, torch.Tensor] = {}


_state = _PassState()


class _SamplingPass:
    """Forward hooks that make each Bayesian tensor of a model be sampled once per
    forward pass, however often the pass reads it.

    A pass of a model that runs inside the pass of another model joins the outer
    pass. During a pass, torch's parametrization cache keeps the value of every
    parametrized tensor, and `_state.samples` keeps the samples, which tied
    tensors share.
    """

    def __init__(self, cache: bool = True):
        self.cache = cache

    def start(self, module, args):
        context = None
        # torch raises when tracing a model with cached parametrizations.
        if self.cache and not torch.jit.is_tracing():
            context = parametrize.cached()
            context.__enter__()
        _state.contexts.append(context)
        _state.depth += 1

    def end(self, module, args, output):
        _state.depth -= 1
        context = _state.contexts.pop()
        if context is not None:
            context.__exit__(None, None, None)
        if _state.depth == 0:
            _state.samples.clear()

    def attach(self, module: nn.Module) -> None:
        module.register_forward_pre_hook(self.start)
        module.register_forward_hook(self.end, always_call=True)

    @staticmethod
    def of(module: nn.Module) -> Iterator["_SamplingPass"]:
        for hook in module._forward_pre_hooks.values():
            if isinstance(getattr(hook, "__self__", None), _SamplingPass):
                yield hook.__self__

    @staticmethod
    def detach(module: nn.Module) -> None:
        for hooks in (module._forward_pre_hooks, module._forward_hooks):
            for key, hook in list(hooks.items()):
                if isinstance(getattr(hook, "__self__", None), _SamplingPass):
                    del hooks[key]
                    module._forward_hooks_always_called.pop(key, None)


class Bayesian(nn.Module):
    """Parametrization that makes a tensor of a module Bayesian.

    The tensor itself stays in the module and is the location of the posterior,
    for example the mean of a `DiagonalNormal`. Reading the tensor returns a
    sample from the posterior, or its mean with mean sampling, and assigning to
    it, for example `layer.weight = mean`, sets the location.

    Register it with `bnn.convert`, which also makes sure that every forward pass
    samples each tensor once.

    Args:
        posterior (VariationalDistribution): The posterior around the tensor.
        prior (PriorDistribution | None): The prior. Without one, the tensor has
            no KL-Divergence.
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
        self.cache = True
        # Row of an embedding that is always its location, without a KL-Divergence.
        self._padding_idx: Optional[int] = None
        self._has_closed_form: Optional[bool] = None
        self.reset_kl_divergence()

    def __getstate__(self) -> dict:
        # KL estimates belong to the computation graph of forward passes, which a
        # copy does not share.
        return {
            **super().__getstate__(),
            "_kl_estimates": [],
            "_kl_used": False,
        }

    def forward(self, location: torch.Tensor) -> torch.Tensor:
        if self.mean_sampling:
            return self._mean(location)
        cached = self.cache and _state.depth > 0
        if cached and id(self) in _state.samples:
            return _state.samples[id(self)]

        sample = self._keep_padding(self.posterior.rsample(location), location)
        if self.training and self.prior is not None and not self._closed_form(location):
            self._add_kl_estimate(location, sample)
        if cached:
            _state.samples[id(self)] = sample
        return sample

    def right_inverse(self, value: torch.Tensor) -> torch.Tensor:
        return value.clone()

    def kl_divergence(self) -> torch.Tensor:
        """KL-Divergence of the posterior from the prior.

        It is computed in closed form where `torch.distributions` has one.
        Otherwise it is the Monte Carlo estimate from the samples of the forward
        passes in training mode, averaged over these passes. The estimate stays
        the same until the next forward pass in training mode starts a new one,
        or until `reset_kl_divergence`.

        Raises:
            RuntimeError: If the prior was dropped, or if there is no closed form
                and no forward pass in training mode since the last reset.
        """
        if self.prior is None:
            raise RuntimeError(
                "The KL-Divergence needs a prior, but it was dropped by "
                "`bnn.drop_priors`."
            )
        location = self._location()
        if self._closed_form(location):
            return self._sum(
                distributions.kl_divergence(
                    self.posterior.distribution(location),
                    self.prior._distribution(),
                )
            )
        if not self._kl_estimates:
            raise RuntimeError(
                "Without a closed form, the KL-Divergence is estimated from the "
                "forward passes in training mode, but there was none since the "
                "estimate was reset."
            )
        if not self._kl_used:
            self._kl_estimates = [torch.stack(self._kl_estimates).mean()]
            self._kl_used = True
        return self._kl_estimates[0]

    def reset_kl_divergence(self) -> None:
        """Discards the Monte Carlo estimate of the KL-Divergence."""
        self._kl_estimates: list[torch.Tensor] = []
        self._kl_used = False

    def _add_kl_estimate(self, location: torch.Tensor, sample: torch.Tensor) -> None:
        estimate = self._sum(self.posterior.log_prob(location, sample)) - self._sum(
            self.prior.log_prob(sample)
        )
        if self._kl_used:
            self._kl_estimates, self._kl_used = [], False
        self._kl_estimates.append(estimate)

    def _mean(self, location: torch.Tensor) -> torch.Tensor:
        return self._keep_padding(self.posterior.mean(location), location)

    def _keep_padding(
        self, value: torch.Tensor, location: torch.Tensor
    ) -> torch.Tensor:
        row = self._padding_idx
        if row is None or value is location:
            return value
        return torch.cat([value[:row], location[row : row + 1], value[row + 1 :]])

    def _sum(self, values: torch.Tensor) -> torch.Tensor:
        """Sum of values per element of the tensor, without its padding row."""
        row = self._padding_idx
        if row is None:
            return values.sum()
        return values[:row].sum() + values[row + 1 :].sum()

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

    def _location(self) -> torch.Tensor:
        """The input of this parametrization: the tensor itself, or the output of
        the parametrizations registered before this one."""
        parametrizations = self._parametrization_list
        index = next(i for i, p in enumerate(parametrizations) if p is self)
        if parametrizations.is_tensor:
            location, first = parametrizations.original, 0
        else:
            originals = (
                getattr(parametrizations, f"original{i}")
                for i in range(parametrizations.ntensors)
            )
            location, first = parametrizations[0](*originals), 1
        for i in range(first, index):
            location = parametrizations[i](location)
        return location


def _own_class(module: nn.Module) -> None:
    # A deepcopy shares the parametrized class with the original, and adding or
    # removing a parametrization changes the properties of that class:
    # https://github.com/pytorch/pytorch/issues/207963
    if parametrize.is_parametrized(module):
        cls = type(module)
        module.__class__ = type(cls.__name__, cls.__bases__, dict(cls.__dict__))


def _deepcopy_rnn(self: nn.RNNBase, memo: dict) -> nn.RNNBase:
    # Besides its parameters, a recurrent layer keeps a list of the weights that it
    # read last. These can be samples, which can not be copied because they belong
    # to a computation graph. The copy reads its own weights in its first pass.
    memo[id(self._flat_weights)] = [None] * len(self._flat_weights)
    return type(self)._deepcopy(self, memo)


def _register(module: nn.Module, name: str, bayesian: Bayesian) -> None:
    _own_class(module)
    parametrize.register_parametrization(module, name, bayesian, unsafe=True)
    if isinstance(module, (nn.Embedding, nn.EmbeddingBag)) and name == "weight":
        if module.padding_idx is not None:
            bayesian._padding_idx = module.padding_idx
    cls = type(module)
    if isinstance(module, nn.RNNBase) and cls.__deepcopy__ is not _deepcopy_rnn:
        cls._deepcopy, cls.__deepcopy__ = cls.__deepcopy__, _deepcopy_rnn
    if not hasattr(bayesian, "_parametrization_list"):
        # Not a submodule: the parametrization list already holds this module.
        object.__setattr__(
            bayesian, "_parametrization_list", module.parametrizations[name]
        )


def _attach_sampling_pass(model: nn.Module) -> None:
    if not any(_SamplingPass.of(model)):
        _SamplingPass().attach(model)


def _bayesian_tensors(model: nn.Module) -> Iterator[Bayesian]:
    for module in model.modules():
        if isinstance(module, Bayesian):
            yield module


def kl_divergence(model: nn.Module) -> torch.Tensor:
    """KL-Divergence of the posteriors of all Bayesian tensors of a model from
    their priors.

    It is computed in closed form where `torch.distributions` has one. Otherwise
    it is the Monte Carlo estimate from the samples of the forward passes in
    training mode, averaged over these passes. The estimate can be computed as
    often as needed and stays the same until the next forward pass in training
    mode starts a new one, or until `bnn.reset_kl_divergence`.

    Args:
        model (nn.Module): The model.

    Raises:
        ValueError: If the model has no Bayesian tensors.
        RuntimeError: As `Bayesian.kl_divergence`.
    """
    kl = [tensor.kl_divergence() for tensor in _bayesian_tensors(model)]
    if not kl:
        raise ValueError("The model has no Bayesian tensors.")
    return sum(kl)


def reset_kl_divergence(model: ModuleType) -> ModuleType:
    """Discards the Monte Carlo estimates of the KL-Divergence, for example after
    forward passes in training mode that should not count, such as of a skipped
    batch.

    Args:
        model (nn.Module): The model.

    Returns:
        The model, so that calls can be chained.
    """
    for tensor in _bayesian_tensors(model):
        tensor.reset_kl_divergence()
    return model


def mean_sampling(model: ModuleType, enable: bool = True) -> ModuleType:
    """Makes all Bayesian tensors of a model return the mean of their posterior
    instead of a sample, or random samples again with `enable=False`.

    Args:
        model (nn.Module): The model.
        enable (bool): Whether to return the means. Defaults to True.

    Returns:
        The model, so that calls can be chained.
    """
    for tensor in _bayesian_tensors(model):
        tensor.mean_sampling = enable
    return model


def cache_samples(model: ModuleType, enable: bool = True) -> ModuleType:
    """Switches on, or off with `enable=False`, that each forward pass samples
    each Bayesian tensor of a model once.

    The cache is on by default: a tensor that a pass reads several times, and
    tied tensors, get the same sample. Without it, each read draws a new sample,
    and each sample is freed as soon as its layer is done with it. This saves
    memory when predicting without gradients, if no layer reads a tensor twice
    and no tensors are tied.

    Args:
        model (nn.Module): The model.
        enable (bool): Whether to cache the samples. Defaults to True.

    Returns:
        The model, so that calls can be chained.
    """
    for tensor in _bayesian_tensors(model):
        tensor.cache = enable
    for module in model.modules():
        for sampling_pass in _SamplingPass.of(module):
            sampling_pass.cache = enable
    return model


def drop_priors(model: ModuleType) -> ModuleType:
    """Removes the priors from all Bayesian tensors of a model.

    The priors are only needed for the KL-Divergence in training. Use this to
    deploy a model that keeps sampling, for example to estimate uncertainties.

    Args:
        model (nn.Module): The model.

    Returns:
        The model, so that calls can be chained.
    """
    for tensor in _bayesian_tensors(model):
        tensor.prior = None
    return model


def to_deterministic(model: ModuleType) -> ModuleType:
    """Replaces every Bayesian tensor of a model by the mean of its posterior.

    The result is the plain torch model, with a state dict that fits the
    original architecture. Use this to deploy a model that was Bayesian only for
    the regularization in training. Only the Bayesian parametrizations are
    removed: other parametrizations of the tensors stay, also random ones.

    Args:
        model (nn.Module): The model.

    Returns:
        The model, so that calls can be chained.

    Raises:
        ValueError: If a tensor has parametrizations before its Bayesian one and
            the mean of its posterior differs from its location, so that they
            can not take the mean.
    """
    found = []
    for module in model.modules():
        if not parametrize.is_parametrized(module):
            continue
        for name, parametrizations in module.parametrizations.items():
            index = next(
                (i for i, p in enumerate(parametrizations) if isinstance(p, Bayesian)),
                None,
            )
            if index is None:
                continue
            bayesian = parametrizations[index]
            if index > 0:
                location = bayesian._location()
                if not torch.equal(bayesian._mean(location), location):
                    raise ValueError(
                        f"Can not make {name} deterministic: the mean of its "
                        "posterior differs from its location, and the "
                        "parametrizations before it can not take the mean."
                    )
            found.append((module, name, index))

    for module, name, index in found:
        _own_class(module)
        parametrizations = module.parametrizations[name]
        bayesian = parametrizations[index]
        bayesian.mean_sampling = True
        if len(parametrizations) == 1:
            parametrize.remove_parametrizations(module, name, leave_parametrized=True)
            continue
        if index == 0:
            with torch.no_grad():
                parametrizations.original.copy_(
                    bayesian._mean(parametrizations.original)
                )
        del parametrizations[index]

    if not any(_bayesian_tensors(model)):
        for module in model.modules():
            _SamplingPass.detach(module)
    return model
