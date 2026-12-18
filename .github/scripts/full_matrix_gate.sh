#!/usr/bin/env bash
# Set the "full-matrix" commit status on a PR's head commit.
#
# The full compatibility matrix runs only on demand. A PR that changes
# dependencies or CI must have a successful manual run on its head commit; all
# other PRs do not need one. Making "full-matrix" a required status check
# therefore blocks exactly the PRs that still need a manual run.
#
#   no dependency/CI change              -> success ("not needed")
#   already marked by a Compatibility run -> left as is
#   otherwise                            -> pending, with a link to the workflow
#
# The Compatibility workflow sets the status to success or failure when a
# manual full run finishes.
#
# Environment: GH_TOKEN, REPO (owner/name), BASE_SHA, HEAD_SHA, BRANCH.
set -euo pipefail

context=full-matrix
paths=(pyproject.toml uv.lock .github/workflows .github/scripts)
workflow_url="https://github.com/$REPO/actions/workflows/compat.yml"

set_status() {
    if ! gh api --silent "repos/$REPO/statuses/$HEAD_SHA" \
        -f state="$1" -f context="$context" -f description="$2" \
        -f target_url="$workflow_url"; then
        echo "::error::Could not set the $context status (read-only token, e.g. a fork PR)."
        exit 1
    fi
    echo "$context: $1 - $2"
}

changed=$(git diff --name-only "$BASE_SHA...$HEAD_SHA" -- "${paths[@]}")
if [ -z "$changed" ]; then
    set_status success "Not needed: no dependency or CI changes"
    exit 0
fi

echo "Changed files that need the full matrix:"
echo "$changed"

current=$(gh api "repos/$REPO/commits/$HEAD_SHA/statuses" \
    --jq "[.[] | select(.context == \"$context\")][0].state // empty")
if [ -n "$current" ]; then
    echo "$context is already '$current' for $HEAD_SHA; leaving it."
    exit 0
fi

set_status pending "Needed: run Actions > Compatibility on branch $BRANCH"
echo "::notice title=Full matrix needed::This PR changes dependencies or CI. Run Actions > Compatibility > Run workflow on branch '$BRANCH' before merging."
