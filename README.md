<div align="center">

[![](https://img.shields.io/badge/code%20style-ruff-d7ff64)](https://docs.astral.sh/ruff/) ![](https://img.shields.io/github/license/RonMcKay/bnn?label=license)

</div>

An implementation of bayesian neural networks which I use for research purposes.

# Installation

```
pip install bnn
```

The following repositories were partly a basis for this package:

[Javier Antoran - Bayesian Neural Networks](https://github.com/JavierAntoran/Bayesian-Neural-Networks)  
[Kumar Shridhar - PyTorch Bayesian CNN](https://github.com/kumar-shridhar/PyTorch-BayesianCNN)

# Development

If you want to work on this repository, clone it (or your fork)

```
git clone https://github.com/RonMcKay/bnn.git
```

and install it using [uv](https://docs.astral.sh/uv/)

```
uv sync
```

Install the optional dependencies used by the example with:

```
uv sync --extra examples
```

Run the checks locally with:

```
make test
```

This runs Ruff formatting/linting and the unit tests with a minimum 95%
coverage requirement for the reusable `bnn` package. The `bnn/examples`
modules are reviewed and smoke-tested separately, but are excluded from that
coverage threshold.

Check the fully Bayesian example against the current public APIs without
running its full training loop with:

```
make example-smoke
```

Please make all your pull requests against `dev` unless the change is ready
for release. Pull requests targeting `main` are released after merging when
their Conventional Commit messages require a version bump. Use commit types
such as `fix:`, `feat:`, and `feat!:` (or a `BREAKING CHANGE:` footer) so
Semantic Release can determine the next SemVer version.

## Release setup

The first release establishes the `v1.0.0` baseline tag. Create and push that
annotated tag once before enabling automatic releases:

```
git tag -a v1.0.0 -m "Release v1.0.0"
git push origin v1.0.0
```

Configure `RonMcKay/bnn` as a PyPI trusted publisher for the `pypi`
environment and the `.github/workflows/release.yml` workflow. The release job
needs permission to write contents so Semantic Release can commit updated
version declarations, `uv.lock`, and `CHANGELOG.md`, then create the tag and
GitHub release.

Configure the `unit-tests` and `conventional-commits` checks from
`.github/workflows/ci.yml` as required status checks in branch protection for
both `main` and `dev`. A pull request cannot merge when its tests fail,
reusable-package coverage drops below 95%, or its commits do not follow the
Conventional Commits format.
