#!/usr/bin/env bash
# Decide whether the documentation of the checked-out commit (HEAD) describes
# the latest release, so that it can be published without a new release. Run
# from the repository root with full history and tags.
#
# HEAD must contain the latest final release, which must be on PyPI, and must
# not have changed the package since then: neither the code in bnn/ nor the
# supported Python version and dependencies in pyproject.toml.
#
# Writes version and latest to $GITHUB_OUTPUT when set.
set -euo pipefail

fail() {
    echo "::error title=Documentation not published::$*"
    exit 1
}

requirements() {
    git show "$1:pyproject.toml" | python3 -c '
import sys, tomllib

project = tomllib.load(sys.stdin.buffer)["project"]
for key in ("requires-python", "dependencies", "optional-dependencies"):
    print(key, project.get(key))
'
}

tag=$(git tag --list 'v[0-9]*' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -n 1 || true)
[ -n "$tag" ] || fail "There is no release yet."
version=${tag#v}

git merge-base --is-ancestor "$tag" HEAD ||
    fail "The latest release $tag is not part of this branch."

if ! git diff --quiet "$tag" HEAD -- bnn; then
    git diff --stat "$tag" HEAD -- bnn
    fail "The code in bnn/ has changed since $tag, so the documentation may describe features that are not released yet. Publish a release instead."
fi

released=$(requirements "$tag")
current=$(requirements HEAD)
if [ "$released" != "$current" ]; then
    diff <(echo "$released") <(echo "$current") || true
    fail "The supported Python version or the dependencies have changed since $tag. Publish a release instead."
fi

# The tag is pushed before the upload to PyPI, which can fail or still be running.
curl --fail --silent --show-error --location --retry 3 --output /dev/null \
    "https://pypi.org/pypi/bnn-pytorch/$version/json" ||
    fail "Could not find version $version on PyPI. Finish that release first, or try again."

echo "::notice title=Documentation::Publishing $(git rev-parse --short HEAD) as the documentation of $tag"

if [ -n "${GITHUB_OUTPUT:-}" ]; then
    {
        echo "version=$version"
        echo "latest=true"
    } >>"$GITHUB_OUTPUT"
fi
