#!/usr/bin/env bash
# LAB-007: run every allowed E3a/E3b agent pair through the manifest CLI.
# Run from anywhere: bash lab/grid_matrix.sh
# Results land in lab/runs/NAME/ (default grid-<UTC timestamp>) as JSON manifests plus summary.md.
#
# Variables: SPLIT (val), START (0), EPISODES (1000), RANDOM_SEEDS ("0 1 ... 9", one random
# run per seed), EXPERIMENT (EXP-NNN, required for SPLIT=test) and NAME (output directory name).
# A test run is refused before anything is created when the experiment entry, a clean tree or
# a fresh results directory is missing.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

IMAGE=python:3.13.18-slim
SPLIT=${SPLIT:-val}
START=${START:-0}
EPISODES=${EPISODES:-1000}
RANDOM_SEEDS=${RANDOM_SEEDS:-0 1 2 3 4 5 6 7 8 9}
EXPERIMENT=${EXPERIMENT:-}
NAME=${NAME:-grid-$(date -u +%Y%m%dT%H%M%SZ)}
REL_OUT="lab/runs/$NAME"
OUT_DIR="$ROOT/$REL_OUT"

refuse() { echo "lab.grid_matrix: $*" >&2; exit 2; }

case "$SPLIT" in
  train|val|test) ;;
  *) refuse "SPLIT must be train, val or test" ;;
esac
[[ "$START" =~ ^[0-9]+$ ]] || refuse "START must be a non-negative integer"
[[ "$EPISODES" =~ ^[1-9][0-9]*$ ]] || refuse "EPISODES must be a positive integer"
[[ -n "$NAME" ]] || refuse "NAME must not be empty"

# All test refusals happen before the image pull, the results directory or any manifest.
if [ "$SPLIT" = test ]; then
  [ -n "$EXPERIMENT" ] || refuse "SPLIT=test requires EXPERIMENT=EXP-NNN"
  [[ "$EXPERIMENT" =~ ^EXP-[0-9]{3}$ ]] || refuse "EXPERIMENT must match EXP-NNN"
  compgen -G "docs/experiments/$EXPERIMENT-*.md" >/dev/null || \
    refuse "no entry file docs/experiments/$EXPERIMENT-*.md"
  git rev-parse --git-dir >/dev/null 2>&1 || refuse "SPLIT=test requires a git work tree"
  [ -z "$(git status --porcelain)" ] || refuse "SPLIT=test requires a clean work tree"
  [ ! -e "$OUT_DIR" ] || refuse "results directory $REL_OUT already exists"
fi

docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"
IMAGE_ID=$(docker image inspect --format '{{.Id}}' "$IMAGE")

if git rev-parse --git-dir >/dev/null 2>&1; then
  COMMIT=$(git rev-parse HEAD)
  if [ -n "$(git status --porcelain)" ]; then DIRTY=yes; else DIRTY=no; fi
else
  COMMIT=unknown
  DIRTY=unknown
fi

# Under Git Bash a Windows path is needed for -v; on Linux pwd -W does not exist.
MOUNT=$(cd "$ROOT" && pwd -W 2>/dev/null || printf '%s' "$ROOT")

mkdir -p "$OUT_DIR"

run_one() {  # env agent seed
  local env=$1 agent=$2 seed=$3
  local extra=()
  [ "$SPLIT" = test ] && extra=(--experiment "$EXPERIMENT")
  echo "== $env size $SIZE agent $agent seed $seed"
  MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$MOUNT:/w" -w /w "$IMAGE" \
    python -m lab.grid_run --env "$env" --agent "$agent" --size "$SIZE" \
      --split "$SPLIT" --start "$START" --episodes "$EPISODES" --agent-seed "$seed" \
      --commit "$COMMIT" --dirty "$DIRTY" --image "$IMAGE_ID" ${extra[@]+"${extra[@]}"} \
      --out "$REL_OUT/$env-$SIZE-$agent-$seed.json"
}

for SIZE in 5 9 15; do
  for seed in $RANDOM_SEEDS; do
    run_one e3a random "$seed"
    run_one e3b random "$seed"
  done
  for pair in "e3a memory" "e3a memoryless" "e3b planner" "e3b greedy"; do
    read -r env agent <<<"$pair"
    run_one "$env" "$agent" 0
  done
done

echo "== summarize into $REL_OUT/summary.md"
MSYS_NO_PATHCONV=1 docker run --rm --network none \
  -v "$MOUNT:/w" -w /w "$IMAGE" \
  python -m lab.grid_summary "$REL_OUT" > "$OUT_DIR/summary.md"

echo "== manifests in $REL_OUT"
