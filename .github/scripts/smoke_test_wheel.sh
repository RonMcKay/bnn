#!/usr/bin/env bash
# Install a built wheel into a fresh virtualenv (CPU torch) and run the test
# suite against the installed package instead of the source tree. This catches
# files missing from the wheel and version strings that disagree.
#
# Usage: smoke_test_wheel.sh WHEEL [PYTHON]
set -euo pipefail

wheel=$(cd "$(dirname "${1:?usage: smoke_test_wheel.sh WHEEL [PYTHON]}")" && pwd)/$(basename "$1")
python=${2:-3.13}
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

"$repo/.github/scripts/setup_torch_env.sh" "$work/venv" "$python" latest "$wheel"

# Run from a directory without the source tree so `import bnn` can only
# resolve to the installed wheel.
cp -R "$repo/tests" "$work/tests"
cd "$work"
"$work/venv/bin/python" - <<'PY'
from importlib.metadata import version
from pathlib import Path

import bnn

location = Path(bnn.__file__).resolve()
assert "site-packages" in location.parts, f"bnn imported from {location}"
assert bnn.__version__ == version("bnn-pytorch"), (bnn.__version__, version("bnn-pytorch"))
print(f"bnn {bnn.__version__} imported from {location.parent}")
PY
"$work/venv/bin/python" -m pytest -q -p no:cacheprovider tests
