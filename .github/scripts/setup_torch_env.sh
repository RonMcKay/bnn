#!/usr/bin/env bash
# Create a virtualenv with one Python and one CPU-only torch build, plus bnn and
# the test tools pinned to the versions in uv.lock.
#
# Usage: setup_torch_env.sh VENV PYTHON TORCH [TARGET...]
#   VENV    directory to create the virtualenv in (replaced if it exists)
#   PYTHON  Python version, e.g. 3.11 (uv downloads it if it is missing)
#   TORCH   a torch minor (e.g. 2.4 = latest 2.4.x patch), "latest" or "nightly"
#   TARGET  how to install bnn: a wheel path; defaults to an editable checkout
#
# CPU wheels are ~200 MB, while the default Linux wheels from PyPI pull in
# ~4 GB of CUDA libraries that the tests never use.
set -euo pipefail

if [ "$#" -lt 3 ]; then
    sed -n '2,10p' "$0" >&2
    exit 2
fi

venv=$1
python=$2
torch=$3
shift 3

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
targets=("$@")
if [ "${#targets[@]}" -eq 0 ]; then
    targets=(--editable "$repo")
fi

case "$torch" in
    latest | nightly) torch_spec=torch ;;
    *) torch_spec="torch==$torch.*" ;;
esac

uv venv --quiet --clear --python "$python" "$venv"
venv=$(cd "$venv" && pwd)

constraints="$venv/test-constraints.txt"
uv export --project "$repo" --locked --only-group test \
    --no-hashes --no-emit-project --no-header --quiet --output-file "$constraints"

# Run from the repo so `--group test` reads its pyproject.toml. Passing the path
# as `--group <path>:test` breaks on Windows, where Git Bash only translates
# arguments that are plain paths.
uv --directory "$repo" pip install --python "$venv" \
    --constraint "$constraints" \
    --group test \
    --torch-backend cpu "$torch_spec" \
    "${targets[@]}"

if [ "$torch" = nightly ]; then
    # A separate step that only sees the nightly index, so it swaps torch (and
    # whatever torch itself needs) without pulling other packages from there.
    uv pip install --python "$venv" --prerelease allow --upgrade-package torch \
        --index-url https://download.pytorch.org/whl/nightly/cpu torch
fi

uv pip list --python "$venv" | grep -Ei '^(torch|pytest) '
