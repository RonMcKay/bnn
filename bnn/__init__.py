from importlib.metadata import PackageNotFoundError, version

try:
    # Written into the package metadata at build time from the git tag.
    __version__ = version("bnn-pytorch")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0+unknown"

from .bayesian import (  # noqa: E402, F401
    Bayesian,
    cache_samples,
    drop_priors,
    kl_divergence,
    mean_sampling,
    reset_kl_divergence,
    to_deterministic,
)
from .convert import convert  # noqa: E402, F401
from .layers import (  # noqa: E402, F401
    BConv1d,
    BConv2d,
    BConv3d,
    BConvTranspose1d,
    BConvTranspose2d,
    BConvTranspose3d,
    BLinear,
)
from .utils import KLLoss  # noqa: E402, F401
