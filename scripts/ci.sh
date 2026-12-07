#!/usr/bin/env bash
# One entry point for CI and local runs: the diff check, then the unit tests in Docker.
# Performance benchmarks (bench/run_matrix.sh) never run here: shared runners give no usable numbers.
# CI runs it with a 12 minute limit. Locally (needs Docker): ./scripts/ci.sh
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

cd "$(git rev-parse --show-toplevel)"
# Git Bash needs a Windows path for -v and no path conversion for docker run.
mount=$(pwd -W 2>/dev/null || pwd)
tests() { # tests IMAGE DIRECTORY
  echo "ci: $2 in $1"
  MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1     -v "$mount:/w:ro" -w /w "$1" python -m unittest discover -s "$2" -t .
}

tests python:3.13.18-slim lab/tests
docker build -q --target runtime -t ala-bench:runtime bench
docker build -q --target train -t ala-bench:train bench
tests ala-bench:runtime bench/tests # proves the runtime path works without PyTorch
tests ala-bench:train bench/tests   # includes the NumPy against PyTorch parity tests
for directory in runtime/tests training/tests; do
  tests ala-bench:runtime "$directory" # torch tests skip here
  tests ala-bench:train "$directory"
done

echo "ci: all checks passed"
