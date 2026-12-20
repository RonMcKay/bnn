#!/usr/bin/env bash
# Decide whether the checked-out commit (HEAD) can be released, and as which
# version. Run from the repository root with full history, branches and tags.
#
# Usage: plan_release.sh [auto|patch|minor|major] [none|alpha|beta|rc]
#   auto   derive the bump from conventional commits since the last release
#          (feat -> minor, fix/perf -> patch, breaking change -> major)
#   other  force that bump, e.g. to release docs-only changes or a 2.0.0
#   alpha|beta|rc  release a pre-release of that version, e.g. 2.0.0rc1
#
# The commit must be on main or on a maintenance branch N.x, and not be older
# than the latest release on that branch. A maintenance branch only releases
# N.* versions.
#
# Environment: REMOTE (default origin), the remote that holds the branches.
# Writes sha, previous, previous_final, version, tag, branch, prerelease and
# latest to $GITHUB_OUTPUT when set.
set -euo pipefail

increment=${1:-auto}
prerelease=${2:-none}
remote=${REMOTE:-origin}

fail() {
    echo "::error title=Release refused::$*"
    exit 1
}

# Newest first, with pre-releases before their final version (v2.0.0rc1 < v2.0.0).
version_tags() {
    git -c versionsort.suffix=a -c versionsort.suffix=b -c versionsort.suffix=rc \
        tag --list 'v[0-9]*' --sort=-v:refname "$@"
}

sha=$(git rev-parse HEAD)

branch=
for candidate in $(git for-each-ref --format='%(refname:strip=3)' "refs/remotes/$remote/"); do
    [[ $candidate =~ ^(main|[0-9]+\.x)$ ]] || continue
    git merge-base --is-ancestor "$sha" "$remote/$candidate" || continue
    newest=$(version_tags --merged "$remote/$candidate" | head -n 1)
    if [ -z "$newest" ] || git merge-base --is-ancestor "$newest" "$sha"; then
        branch=$candidate
        break
    fi
done
[ -n "$branch" ] ||
    fail "Commit $sha is not on main or a maintenance branch (N.x), or is older than the latest release on it."

previous=$(version_tags --merged "$sha" | head -n 1)
previous_final=$(version_tags --merged "$sha" | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | head -n 1 || true)

args=()
case "$increment" in
    auto) ;;
    patch | minor | major) args+=(--increment "${increment^^}") ;;
    *) fail "Unknown increment '$increment' (use auto, patch, minor or major)." ;;
esac
case "$prerelease" in
    none) ;;
    alpha | beta | rc) args+=(--prerelease "$prerelease") ;;
    *) fail "Unknown pre-release '$prerelease' (use none, alpha, beta or rc)." ;;
esac

output=$(uv run --no-sync cz bump --get-next "${args[@]}" 2>&1) || true
version=$(tail -n 1 <<<"$output")
if ! [[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+((a|b|rc)[0-9]+)?$ ]]; then
    echo "$output"
    fail "No releasable commits (feat, fix, perf or breaking change) since ${previous:-the start}. Choose patch, minor or major to release anyway."
fi
tag="v$version"

if [[ $branch == *.x ]] && [ "${version%%.*}" != "${branch%.x}" ]; then
    fail "Branch $branch only releases ${branch%.x}.* versions, not $version."
fi

[ -z "$(git tag --list "$tag")" ] || fail "Tag $tag already exists."
existing=$(git tag --points-at "$sha" --list 'v[0-9]*')
if [ -n "$existing" ]; then
    if [ "$prerelease" != none ] || grep -qvE '(a|b|rc)[0-9]+$' <<<"$existing"; then
        fail "Commit $sha is already released as $existing."
    fi
fi

latest=false
if [ "$prerelease" = none ]; then
    newest_final=$(git tag --list 'v[0-9]*' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sort -V | tail -n 1 || true)
    if [ "$(printf '%s\n' "$newest_final" "$tag" | sort -V | tail -n 1)" = "$tag" ]; then
        latest=true
    fi
fi

echo "Release $tag from $sha on $branch (previous release: ${previous:-none}, latest: $latest)"

if [ -n "${GITHUB_OUTPUT:-}" ]; then
    {
        echo "sha=$sha"
        echo "previous=$previous"
        echo "previous_final=$previous_final"
        echo "version=$version"
        echo "tag=$tag"
        echo "branch=$branch"
        echo "prerelease=$([ "$prerelease" = none ] && echo false || echo true)"
        echo "latest=$latest"
    } >>"$GITHUB_OUTPUT"
fi
