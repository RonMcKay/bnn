#!/usr/bin/env bash
# Decide whether the checked-out commit (HEAD) can be released, and as which
# version. Run from the repository root with full history and tags fetched.
#
# Usage: plan_release.sh [auto|patch|minor|major]
#   auto   derive the bump from conventional commits since the last release
#          (feat -> minor, fix/perf -> patch, breaking change -> major)
#   other  force that bump, e.g. to release docs-only changes or a 2.0.0
#
# Environment: MAIN_REF (default origin/main), the branch releases must be on.
# Writes sha, previous, version and tag to $GITHUB_OUTPUT when set.
set -euo pipefail

increment=${1:-auto}
main_ref=${MAIN_REF:-origin/main}

fail() {
    echo "::error title=Release refused::$*"
    exit 1
}

sha=$(git rev-parse HEAD)

git merge-base --is-ancestor "$sha" "$main_ref" ||
    fail "Commit $sha is not on $main_ref. Only commits on main can be released."

existing=$(git tag --points-at "$sha" --list 'v[0-9]*')
[ -z "$existing" ] || fail "Commit $sha is already released as $existing."

previous=$(git tag --list 'v[0-9]*' --sort=-v:refname | head -n 1)
if [ -n "$previous" ] && ! git merge-base --is-ancestor "$previous" "$sha"; then
    fail "Commit $sha is older than the latest release $previous (or not based on it)."
fi

args=()
case "$increment" in
    auto) ;;
    patch | minor | major) args=(--increment "${increment^^}") ;;
    *) fail "Unknown increment '$increment' (use auto, patch, minor or major)." ;;
esac

output=$(uv run --no-sync cz bump --get-next "${args[@]}" 2>&1) || true
version=$(tail -n 1 <<<"$output")
if ! [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "$output"
    fail "No releasable commits (feat, fix, perf or breaking change) since ${previous:-the start}. Choose patch, minor or major to release anyway."
fi

tag="v$version"
echo "Release $tag from $sha (previous release: ${previous:-none})"

if [ -n "${GITHUB_OUTPUT:-}" ]; then
    {
        echo "sha=$sha"
        echo "previous=$previous"
        echo "version=$version"
        echo "tag=$tag"
    } >>"$GITHUB_OUTPUT"
fi
