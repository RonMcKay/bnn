.PHONY: all setup install pre-commit test test-unit lint format format-check \
	lock-check build docs docs-serve test-notebooks example-smoke test-compat test-matrix wheel-smoke \
	next-version clean

all: test

setup: install pre-commit

install:
	@echo "Installing dependencies..."
	uv sync

pre-commit: install
	@echo "Setting up pre-commit..."
	uv run pre-commit install -t commit-msg -t pre-commit

test: lock-check lint format-check test-unit

lint:
	@echo "Checking code with Ruff..."
	uv run ruff check .

format:
	@echo "Formatting code with Ruff..."
	uv run ruff format .
	uv run ruff check --fix .

format-check:
	@echo "Checking formatting with Ruff..."
	uv run ruff format --check .

test-unit:
	@echo "Running unit tests with coverage..."
	uv run pytest --cov=bnn --cov-report=term-missing

lock-check:
	uv lock --check

build:
	uv build

docs:
	uv run zensical build --clean

docs-serve:
	uv run zensical serve

test-notebooks:
	uv run pytest tests/test_notebooks.py

example-smoke:
	uv run pytest tests/test_examples.py

# Reproduce one CI matrix job in an isolated env, e.g.
#   make test-compat PYTHON=3.11 TORCH=2.1
#   make test-compat PYTHON=3.15 TORCH=nightly
PYTHON ?= 3.11
TORCH ?= latest
COMPAT_VENV ?= .venv-compat

test-compat:
	.github/scripts/setup_torch_env.sh $(COMPAT_VENV) $(PYTHON) $(TORCH)
	$(COMPAT_VENV)/bin/python -m pytest

# Show which jobs CI would run (SCOPE=corners or SCOPE=full).
SCOPE ?= full

test-matrix:
	python3 .github/scripts/test_matrix.py --scope $(SCOPE)

# Version the current commit would be released as (see .github/workflows/release.yml).
next-version:
	@uv run cz bump --get-next || true

wheel-smoke: build
	.github/scripts/smoke_test_wheel.sh dist/*.whl

clean:
	uv run python -c "import shutil; from pathlib import Path; [shutil.rmtree(path, ignore_errors=True) for path in (Path('build'), Path('dist'), Path('htmlcov'), Path('site'), Path('.venv-compat'))]"
