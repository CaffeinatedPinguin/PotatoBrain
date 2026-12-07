#!/usr/bin/env bash
# LAB-005 pilot: RL training cost and learnability on the development machine, validation seeds only.
# Run from a clean tree on an otherwise idle machine: bash training/rl_pilot.sh
# The workloads are fixed here in advance. Results land in training/runs/rl-<UTC>/ (ignored by git).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
IMAGE=ala-bench:train
MAX_UPDATES=${MAX_UPDATES:-3000}
SCALING_UPDATES=${SCALING_UPDATES:-2000}

docker build -q --target train -t "$IMAGE" bench
IMAGE_ID=$(docker image inspect --format '{{.Id}}' "$IMAGE")
COMMIT=$(git rev-parse HEAD)
if [ -n "$(git status --porcelain)" ]; then DIRTY=yes; else DIRTY=no; fi
MOUNT=$(pwd -W 2>/dev/null || pwd)
OUT="training/runs/rl-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"

train() { # train NAME [rl_run arguments]
  local name=$1
  shift
  MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$MOUNT:/w" -w /w "$IMAGE" \
    python -m training.rl_run --threads 1 --commit "$COMMIT" --dirty "$DIRTY" --image "$IMAGE_ID" --out "$OUT/$name" "$@"
}

# 1. Learnability and time breakdown, one run at a time. E2 delay 0 is the sanity check.
for spec in "e2 0" "e2 5" "e2 20" "e2 60" "e1 5" "e1 20"; do
  read -r task delay <<<"$spec"
  for seed in 0 1 2; do
    echo "== learn-$task-d$delay-s$seed $(date +%T)"
    train "learn-$task-d$delay-s$seed" --task "$task" --delay "$delay" --seed "$seed" \
      --updates "$MAX_UPDATES" --stop-at-target </dev/null
  done
done

# 2. Throughput of N independent trainings started together (one thread each).
for parallel in 1 4 8 12 16; do
  echo "== scale-$parallel $(date +%T)"
  start=$(date +%s.%N)
  pids=()
  for i in $(seq 1 "$parallel"); do
    train "scale-n$parallel-$i" --task e2 --delay 20 --seed "$i" --updates "$SCALING_UPDATES" \
      --eval-every "$SCALING_UPDATES" </dev/null &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  awk -v a="$start" -v b="$(date +%s.%N)" -v n="$parallel" 'BEGIN { printf "%d %.2f\n", n, b - a }' >>"$OUT/scaling.txt"
done

MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$MOUNT:/w" -w /w "$IMAGE" \
  python training/rl_pilot_report.py "$OUT" >"$OUT/summary.md"
echo "== $OUT"
