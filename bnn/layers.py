from torch import nn

from bnn.convert import convert, default_posterior, default_prior


class _Bayesian:
    def __init__(
        self, *args, prior=default_prior, posterior=default_posterior, **kwargs
    ):
        super().__init__(*args, **kwargs)
        convert(self, prior=prior, posterior=posterior, inplace=True)


class BLinear(_Bayesian, nn.Linear):
    """`nn.Linear` with a Bayesian weight and bias.

    Takes the arguments of `nn.Linear`, and `prior` and `posterior` as in
    `bnn.convert`. The weight and bias are the means of their posteriors and are
    initialized like those of `nn.Linear`.
    """


class BConv1d(_Bayesian, nn.Conv1d):
    """`nn.Conv1d` with a Bayesian weight and bias, see `BLinear`."""


class BConv2d(_Bayesian, nn.Conv2d):
    """`nn.Conv2d` with a Bayesian weight and bias, see `BLinear`."""


class BConv3d(_Bayesian, nn.Conv3d):
    """`nn.Conv3d` with a Bayesian weight and bias, see `BLinear`."""


class BConvTranspose1d(_Bayesian, nn.ConvTranspose1d):
    """`nn.ConvTranspose1d` with a Bayesian weight and bias, see `BLinear`."""


class BConvTranspose2d(_Bayesian, nn.ConvTranspose2d):
    """`nn.ConvTranspose2d` with a Bayesian weight and bias, see `BLinear`."""


class BConvTranspose3d(_Bayesian, nn.ConvTranspose3d):
    """`nn.ConvTranspose3d` with a Bayesian weight and bias, see `BLinear`."""
