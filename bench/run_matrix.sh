#!/usr/bin/env bash
# LAB-002: build both bench images and run the GRU-64 inference matrix.
# Run from the repository root (or anywhere): bash bench/run_matrix.sh
# Results land in bench/runs/<UTC timestamp>/ as JSON manifests.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

RUNTIME_IMAGE=ala-bench:runtime
TRAIN_IMAGE=ala-bench:train
ITERATIONS=${ITERATIONS:-5000}
WARMUP=${WARMUP:-200}
REPEATS=${REPEATS:-3}
PACED_SECONDS=${PACED_SECONDS:-10}
SEED=${SEED:-0}

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR="$ROOT/bench/runs/$STAMP"
mkdir -p "$OUT_DIR"

echo "== build $RUNTIME_IMAGE (target runtime)"
docker build --target runtime -t "$RUNTIME_IMAGE" "$ROOT/bench"
echo "== build $TRAIN_IMAGE (target train)"
docker build --target train -t "$TRAIN_IMAGE" "$ROOT/bench"

RUNTIME_ID=$(docker image inspect --format '{{.Id}}' "$RUNTIME_IMAGE")
TRAIN_ID=$(docker image inspect --format '{{.Id}}' "$TRAIN_IMAGE")

if git rev-parse --git-dir >/dev/null 2>&1; then
  COMMIT=$(git rev-parse HEAD)
  if [ -n "$(git status --porcelain)" ]; then DIRTY=yes; else DIRTY=no; fi
else
  COMMIT=unknown
  DIRTY=unknown
fi

# Under Git Bash a Windows path is needed for -v; on Linux pwd -W does not exist.
MOUNT=$(cd "$ROOT" && pwd -W 2>/dev/null || printf '%s' "$ROOT")
REL_OUT="bench/runs/$STAMP"

run_bench() {  # run_bench IMAGE IMAGE_ID RUNTIME AGENTS WEIGHTS THREADS NAME [extra...]
  local image=$1 image_id=$2 runtime=$3 agents=$4 weights=$5 threads=$6 name=$7
  shift 7
  echo "== $name"
  MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$MOUNT:/w" -w /w "$image" \
    python -m bench.run --runtime "$runtime" --agents "$agents" --weights "$weights" \
      --threads "$threads" --iterations "$ITERATIONS" --warmup "$WARMUP" --seed "$SEED" \
      --commit "$COMMIT" --dirty "$DIRTY" --image "$image_id" \
      --out "$REL_OUT/$name.json" "$@"
}

LOADS=("1 shared" "20 shared" "20 individual" "256 shared")
for runtime in numpy torch; do
  if [ "$runtime" = numpy ]; then image=$RUNTIME_IMAGE; image_id=$RUNTIME_ID
  else image=$TRAIN_IMAGE; image_id=$TRAIN_ID; fi
  for threads in 1 2 4 8; do
    for load in "${LOADS[@]}"; do
      read -r agents weights <<<"$load"
      for repetition in $(seq 1 "$REPEATS"); do
        run_bench "$image" "$image_id" "$runtime" "$agents" "$weights" "$threads" \
          "${runtime}-a${agents}-${weights}-t${threads}-r${repetition}"
      done
    done
  done
done

PACED_LOADS=("1 shared" "20 shared" "20 individual")
for runtime in numpy torch; do
  if [ "$runtime" = numpy ]; then image=$RUNTIME_IMAGE; image_id=$RUNTIME_ID
  else image=$TRAIN_IMAGE; image_id=$TRAIN_ID; fi
  for load in "${PACED_LOADS[@]}"; do
    read -r agents weights <<<"$load"
    for hz in 10 20; do
      run_bench "$image" "$image_id" "$runtime" "$agents" "$weights" 1 \
        "${runtime}-paced-a${agents}-${weights}-${hz}hz" --hz "$hz" --seconds "$PACED_SECONDS"
    done
  done
done

echo "== summarize into $OUT_DIR/summary.md"
# The summarizer is standard library only, so the plain Python image is enough. A parity
# mismatch makes it exit non-zero, which fails the script through set -e.
MSYS_NO_PATHCONV=1 docker run --rm --network none \
  -v "$MOUNT:/w" -w /w python:3.13-slim \
  python -m bench.summarize "$REL_OUT" > "$OUT_DIR/summary.md"

echo "== manifests in $OUT_DIR"
