#!/usr/bin/env bash
# One entry point for CI and local runs. The repository has no code yet, so this
# checks the diff only. Add lint/typecheck/test/build here as the project grows.
# CI runs it with a 12 minute limit. Locally: ./scripts/ci.sh
set -euo pipefail

if [[ -n "${BASE_REF:-}" ]]; then
  # Pull request: everything the branch adds relative to its base.
  git diff --check "origin/$BASE_REF...HEAD"
elif git rev-parse -q --verify HEAD^ >/dev/null; then
  # Push: the last commit.
  git diff --check HEAD^ HEAD
else
  # A repository's first commit.
  git diff --check "$(git hash-object -t tree /dev/null)" HEAD
fi

echo "ci: diff check passed"
