# Contributing

## Setup

Clone the repository (or your fork) and install it with [uv](https://docs.astral.sh/uv/):

```
git clone https://github.com/RonMcKay/bnn.git
cd bnn
make setup
```

`make setup` runs `uv sync` and installs the pre-commit hooks.

## Checks

Run the same checks as CI with:

```
make test
```

This runs Ruff formatting and linting, checks that `uv.lock` is up to date, and runs the unit tests. Coverage of the `bnn` package must stay at 95% or higher; `bnn/examples` is excluded from coverage and smoke-tested separately with `make example-smoke`.

`bnn-pytorch` supports Python 3.11+ and torch 2.1+, and CI tests it against every torch minor release since then. To run the tests against one specific combination, for example the oldest supported one:

```
make test-compat PYTHON=3.11 TORCH=2.1
```

## Documentation

The documentation site is built with [Zensical](https://zensical.org/) from `docs/` and the docstrings, which follow the Google style. Preview it while you edit with:

```
make docs-serve
```

`make docs` builds it in strict mode, as CI does, so broken links fail the build. The site is published for each release, with one version per minor release.

The example notebooks in `docs/examples` are stored with their outputs, which the site shows. After changing a notebook, run it again from top to bottom and save it with the outputs. CI runs a short version of each notebook with `BNN_SMOKE_TEST=1`; `make test-notebooks` does the same locally, after `uv pip install torchvision`.

## Pull requests

- Open pull requests against `main`.
- Write commit messages as [Conventional Commits](https://www.conventionalcommits.org/) (`feat: ...`, `fix: ...`, `docs: ...`); CI checks them, and releases and release notes are generated from them.
- Every PR needs a successful run of the full compatibility matrix on its latest commit before it can be merged. A maintainer starts it once the PR is otherwise ready, so the `full-matrix` check stays open until then. A new push needs a new run.

### Running the full matrix (maintainers)

Open [Actions > Compatibility](https://github.com/RonMcKay/bnn/actions/workflows/compat.yml) and choose "Run workflow":

- For a PR from a branch of this repository, pick that branch.
- For a PR from a fork, keep `main` and enter the PR number. Review the changes first, because this runs the contributor's code. Don't push the fork's branch to this repository instead: its workflow files would then run with access to the repository secrets.
