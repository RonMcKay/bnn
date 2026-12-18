<div align="center">

[![CI](https://github.com/RonMcKay/bnn/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RonMcKay/bnn/actions/workflows/ci.yml?query=branch%3Amain) [![Coverage](https://codecov.io/gh/RonMcKay/bnn/branch/main/graph/badge.svg)](https://codecov.io/gh/RonMcKay/bnn)

[![](https://img.shields.io/badge/code%20style-ruff-d7ff64)](https://docs.astral.sh/ruff/) ![](https://img.shields.io/github/license/RonMcKay/bnn?label=license)

</div>

An implementation of bayesian neural networks which I use for research purposes.

# Installation

```
pip install bnn-pytorch
```

`bnn-pytorch` requires Python 3.11 or newer and is imported as `bnn`.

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

Run the checks locally with:

```
make test
```

This runs Ruff formatting/linting and the unit tests with a minimum 95% coverage requirement for the reusable `bnn` package. The `bnn/examples` modules are reviewed and smoke-tested separately, but are excluded from that coverage threshold.

The coverage badge is provided by Codecov. Enable this repository in Codecov
once, create a repository upload token, and add it as the GitHub Actions secret
`CODECOV_TOKEN`. The CI workflow uses this secret to upload coverage reports.

Check the fully Bayesian example against the current public APIs without running its full training loop with:

```
make example-smoke
```

## Supported versions and CI

`bnn-pytorch` supports Python 3.11+ and torch 2.0+. Both lower bounds come from
`pyproject.toml`, and CI derives its test matrix from them and from the torch
releases on PyPI, so new torch and Python releases are picked up automatically.
All test jobs use CPU-only torch wheels.

| When | What runs |
| --- | --- |
| Every PR and push | Ruff, lockfile and commit-message checks; tests on the two edges of the support window (oldest Python + oldest torch, newest Python + newest torch); the built wheel is installed and tested |
| Weekly, and manually (Actions -> Compatibility -> Run workflow) | Full matrix: every torch minor, every released Python, and Windows; torch nightly, not-yet-released Pythons and macOS run too, as a separate job that is allowed to fail |
| Manual release (see below) | Lint, wheel test and the full matrix on the chosen commit, then tag, GitHub release and PyPI upload |

PRs that change `pyproject.toml`, `uv.lock` or CI files get a `full-matrix`
status that stays pending until a manual full run passes on the PR's latest
commit: run Actions -> Compatibility -> Run workflow on the PR's branch once
the PR is otherwise ready. All other PRs get `full-matrix` as "not needed".

To reproduce a single CI job locally, for example the oldest supported combination:

```
make test-compat PYTHON=3.11 TORCH=2.0
```

`make test-matrix` prints the jobs of the full matrix.

## Releasing

Releases are manual and only add a git tag; nothing is committed to `main`.
The package version is derived from the tag at build time (`v1.2.0` -> `1.2.0`),
so `pyproject.toml` has no static version.

1. Go to Actions -> Release -> Run workflow (on `main`).
2. Enter the commit to release (default: the current `main`). It can be older
   than `main`, as long as it is on `main` and newer than the last release.
3. Leave the increment on `auto` to derive it from the conventional commits
   since the last release (`feat` -> minor, `fix`/`perf` -> patch, breaking
   change -> major), or force `patch`, `minor` or `major`.
4. Optionally tick dry-run to run every check without tagging or publishing.

To preview the next version, start a dry run: about 30 seconds in, the version
appears as a notice on the run page and you can cancel the run (the release
notes are added to the run summary). Locally, `make next-version` shows the version the current commit would
get.

Release notes are published on the GitHub release. The workflow pushes the tag
with the `RELEASE_TOKEN` secret, so `v*` tags can be protected by a tag ruleset
that only repository admins may bypass.


Please make all your pull requests against `main`.
