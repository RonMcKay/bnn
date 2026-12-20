from importlib.metadata import PackageNotFoundError, version

try:
    # Written into the package metadata at build time from the git tag.
    __version__ = version("bnn-pytorch")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0+unknown"

from .convert import convert  # noqa: E402, F401
from .layers import (  # noqa: E402, F401
    BConv1d,
    BConv2d,
    BConvTranspose1d,
    BConvTranspose2d,
    BLinear,
    BModule,
)
from .utils import BayesNetWrapper, KLLoss, Sequential  # noqa: E402, F401
