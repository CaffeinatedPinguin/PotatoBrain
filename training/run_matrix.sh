#!/usr/bin/env bash
# LAB-003: build both bench images, run the E1 training matrix, then summarize it.
# Run from the repository root (or anywhere): bash training/run_matrix.sh
# Results land in training/runs/<UTC timestamp>/<name>/; REPEATS overrides the throughput repeats.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

RUNTIME_IMAGE=ala-bench:runtime
TRAIN_IMAGE=ala-bench:train
REPEATS=${REPEATS:-3}

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR="$ROOT/training/runs/$STAMP"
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
REL_OUT="training/runs/$STAMP"

image_for() {  # image_for BACKEND -> prints "IMAGE IMAGE_ID"
  if [ "$1" = numpy ]; then printf '%s %s' "$RUNTIME_IMAGE" "$RUNTIME_ID"
  else printf '%s %s' "$TRAIN_IMAGE" "$TRAIN_ID"; fi
}

run_training() {  # run_training IMAGE IMAGE_ID BACKEND NAME [extra...]
  local image=$1 image_id=$2 backend=$3 name=$4
  shift 4
  echo "== $name"
  MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$MOUNT:/w" -w /w "$image" \
    python -m training.run --backend "$backend" --commit "$COMMIT" --dirty "$DIRTY" \
      --image "$image_id" --out "$REL_OUT/$name" "$@"
}

for backend in numpy torch; do
  read -r image image_id <<<"$(image_for "$backend")"
  for threads in 1 2 4 8; do
    for inputs in 6 101; do
      for repetition in $(seq 1 "$REPEATS"); do
        run_training "$image" "$image_id" "$backend" \
          "thr-$backend-i$inputs-t$threads-r$repetition" \
          --delay 20 --inputs "$inputs" --seed 0 --updates 200 --eval-every 200 \
          --threads "$threads"
      done
    done
  done
done

for backend in numpy torch; do
  read -r image image_id <<<"$(image_for "$backend")"
  for delay in 5 20; do
    for seed in 0 1 2; do
      name="ttt-$backend-d$delay-s$seed"
      run_training "$image" "$image_id" "$backend" "$name" \
        --delay "$delay" --inputs 6 --seed "$seed" --updates 4000 --eval-every 50 \
        --threads 1 --stop-at-target
      # Parity needs torch, so every checkpoint, NumPy included, is checked in the train image.
      MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
        -v "$MOUNT:/w" -w /w "$TRAIN_IMAGE" \
        python -m training.parity "$REL_OUT/$name/checkpoint.npz" \
          --out "$REL_OUT/$name/parity.json"
    done
  done
done

echo "== summarize into $OUT_DIR/summary.md"
# Standard library only, so plain Python is enough; a problem fails the script through set -e.
MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$MOUNT:/w" -w /w python:3.13-slim \
  python -m training.summarize "$REL_OUT" > "$OUT_DIR/summary.md.tmp"
mv "$OUT_DIR/summary.md.tmp" "$OUT_DIR/summary.md"

echo "== runs in $OUT_DIR"
