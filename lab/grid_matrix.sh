#!/usr/bin/env bash
# LAB-007: run every allowed E3a/E3b agent pair through the manifest CLI.
# Run from anywhere: bash lab/grid_matrix.sh
# Results land in lab/runs/grid-<UTC timestamp>/ as JSON manifests plus summary.md.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

IMAGE=python:3.13.18-slim
EPISODES=${EPISODES:-1000}

docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR="$ROOT/lab/runs/grid-$STAMP"; REL_OUT="lab/runs/grid-$STAMP"; mkdir -p "$OUT_DIR"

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

PAIRS=("e3a random" "e3a memory" "e3a memoryless" "e3b random" "e3b planner" "e3b greedy")
for size in 5 9 15; do
  for pair in "${PAIRS[@]}"; do
    read -r env agent <<<"$pair"
    echo "== $env size $size agent $agent"
    MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
      -v "$MOUNT:/w" -w /w "$IMAGE" \
      python -m lab.grid_run --env "$env" --agent "$agent" --size "$size" \
        --split val --episodes "$EPISODES" \
        --commit "$COMMIT" --dirty "$DIRTY" --image "$IMAGE_ID" \
        --out "$REL_OUT/$env-$size-$agent.json"
  done
done

echo "== summarize into $OUT_DIR/summary.md"
MSYS_NO_PATHCONV=1 docker run --rm --network none \
  -v "$MOUNT:/w" -w /w "$IMAGE" \
  python -m lab.grid_summary "$REL_OUT" > "$OUT_DIR/summary.md"

echo "== manifests in $OUT_DIR"
