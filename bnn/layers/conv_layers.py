from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch.nn.modules.utils import _pair, _single

from bnn.distributions.posteriors import VariationalDistribution
from bnn.distributions.priors import PriorDistribution

from .base import _BLayer


class _BConvNd(_BLayer):
    _conv: Callable[..., torch.Tensor]

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, ...],
        weight_prior: Optional[PriorDistribution],
        weight_posterior: Optional[VariationalDistribution],
        bias_prior: Optional[PriorDistribution],
        bias_posterior: Optional[VariationalDistribution],
        stride: tuple[int, ...],
        padding: tuple[int, ...],
        dilation: tuple[int, ...],
        transposed: bool,
        output_padding: tuple[int, ...],
        groups: int,
        bias: bool,
    ):
        if in_channels % groups != 0:
            raise ValueError("in_channels must be divisible by groups")
        if out_channels % groups != 0:
            raise ValueError("out_channels must be divisible by groups")

        if transposed:
            weight_shape = (in_channels, out_channels // groups, *kernel_size)
        else:
            weight_shape = (out_channels, in_channels // groups, *kernel_size)

        super().__init__(
            weight_shape=weight_shape,
            bias_shape=(out_channels,) if bias else None,
            weight_prior=weight_prior,
            weight_posterior=weight_posterior,
            bias_prior=bias_prior,
            bias_posterior=bias_posterior,
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.transposed = transposed
        self.output_padding = output_padding
        self.groups = groups

    def _apply_layer(
        self, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        return self._conv(
            x,
            weight=weight,
            bias=bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )

    def extra_repr(self):
        s = "{in_channels}, {out_channels}, kernel_size={kernel_size}, stride={stride}"
        if self.padding != (0,) * len(self.padding):
            s += ", padding={padding}"
        if self.dilation != (1,) * len(self.dilation):
            s += ", dilation={dilation}"
        if self.output_padding != (0,) * len(self.output_padding):
            s += ", output_padding={output_padding}"
        if self.groups != 1:
            s += ", groups={groups}"
        if not self.bias:
            s += ", bias=False"

        return s.format(**self.__dict__)


class BConv1d(_BConvNd):
    """Applies a 1d Bayesian convolution over an input signal
    composed of several input planes.
    All Parameters are the same as in the standard pytorch convolution operators,
    except:

    Args:
        weight_prior (nn.Module): Module that has a log_prob function to get
                                  logarithmic probabilities. Parameters should be
                                  registered as buffers in order to not optimize them.
                                  If ``None``, takes the gaussian mixture model from
                                  'Weight Uncertainty in Neural Networks' as prior.
                                  Default: ``None``
        weight_posterior (VariationalDistribution): Variational Distribution of the
                                                    weights to approximate the real
                                                    Posterior Distribution. If ``None``,
                                                    takes a diagonal gaussian
                                                    distribution as variational
                                                    distribution. Default: ``None``
        bias_prior (nn.Module): Module that has a log_prob function to get logarithmic
                                probabilities. Parameters should be registered as
                                buffers in order to not optimize them. If ``None``,
                                takes the gaussian mixture model from
                                'Weight Uncertainty in Neural Networks' as prior.
                                Default: ``None``
        bias_posterior (VariationalDistribution): Variational Distribution of the
                                                  weights to approximate the real
                                                  Posterior Distribution. If ``None``,
                                                  takes a diagonal gaussian
                                                  distribution as variational
                                                  distribution. Default: ``None``
        padding_mode (str): Only ``'zeros'`` is supported. Default: ``'zeros'``
    """

    _conv = staticmethod(F.conv1d)

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        weight_prior=None,
        weight_posterior=None,
        bias_prior=None,
        bias_posterior=None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
        padding_mode="zeros",
    ):
        if padding_mode != "zeros":
            raise ValueError(
                f"BConv1d only supports padding_mode='zeros', got {padding_mode!r}."
            )
        kernel_size = _single(kernel_size)
        stride = _single(stride)
        padding = _single(padding)
        dilation = _single(dilation)
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            weight_prior,
            weight_posterior,
            bias_prior,
            bias_posterior,
            stride,
            padding,
            dilation,
            False,
            _single(0),
            groups,
            bias,
        )


class BConv2d(_BConvNd):
    """Applies a 2d Bayesian convolution over an input signal composed of several input
    planes.
    All Parameters are the same as in the standard pytorch convolution operators,
    except:

    Args:
        weight_prior (nn.Module): Module that has a log_prob function to get
                                  logarithmic probabilities. Parameters should be
                                  registered as buffers in order to not optimize them.
                                  If ``None``, takes the gaussian mixture model from
                                  'Weight Uncertainty in Neural Networks' as prior.
                                  Default: ``None``
        weight_posterior (VariationalDistribution): Variational Distribution of the
                                                    weights to approximate the real
                                                    Posterior Distribution. If ``None``,
                                                    takes a diagonal gaussian
                                                    distribution as variational
                                                    distribution. Default: ``None``
        bias_prior (nn.Module): Module that has a log_prob function to get logarithmic
                                probabilities. Parameters should be registered as
                                buffers in order to not optimize them. If ``None``,
                                takes the gaussian mixture model from
                                'Weight Uncertainty in Neural Networks' as prior.
                                Default: ``None``
        bias_posterior (VariationalDistribution): Variational Distribution of the
                                                  weights to approximate the real
                                                  Posterior Distribution. If ``None``,
                                                  takes a diagonal gaussian
                                                  distribution as variational
                                                  distribution. Default: ``None``
    """

    _conv = staticmethod(F.conv2d)

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        weight_prior=None,
        weight_posterior=None,
        bias_prior=None,
        bias_posterior=None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        dilation = _pair(dilation)
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            weight_prior,
            weight_posterior,
            bias_prior,
            bias_posterior,
            stride,
            padding,
            dilation,
            False,
            _pair(0),
            groups,
            bias,
        )


class _BConvTransposeNd(_BConvNd):
    def _apply_layer(
        self, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        return self._conv(
            x,
            weight=weight,
            bias=bias,
            stride=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class BConvTranspose1d(_BConvTransposeNd):
    _conv = staticmethod(F.conv_transpose1d)

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        weight_prior=None,
        weight_posterior=None,
        bias_prior=None,
        bias_posterior=None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        kernel_size = _single(kernel_size)
        stride = _single(stride)
        padding = _single(padding)
        dilation = _single(dilation)
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            weight_prior,
            weight_posterior,
            bias_prior,
            bias_posterior,
            stride,
            padding,
            dilation,
            True,
            _single(0),
            groups,
            bias,
        )


class BConvTranspose2d(_BConvTransposeNd):
    _conv = staticmethod(F.conv_transpose2d)

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        weight_prior=None,
        weight_posterior=None,
        bias_prior=None,
        bias_posterior=None,
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=True,
    ):
        kernel_size = _pair(kernel_size)
        stride = _pair(stride)
        padding = _pair(padding)
        dilation = _pair(dilation)
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            weight_prior,
            weight_posterior,
            bias_prior,
            bias_posterior,
            stride,
            padding,
            dilation,
            True,
            _pair(0),
            groups,
            bias,
        )
