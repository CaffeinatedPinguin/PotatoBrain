#!/usr/bin/env bash
# LAB-004c: run one official EXP-001/EXP-002 evaluation matrix into training/runs/<NAME>.
# Environment: METHOD=supervised|rl, SPLIT=val|test, SEEDS="0 1 2", EXPERIMENT (test only),
# DELAYS="5 20 60", UNSEEN="10 40 90", UPDATES=2000, EPISODES=2000, JOBS=8, NAME.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

METHOD=${METHOD:-supervised}
SPLIT=${SPLIT:-val}
SEEDS=${SEEDS:-"0 1 2"}
EXPERIMENT=${EXPERIMENT:-}
DELAYS=${DELAYS:-"5 20 60"}
UNSEEN=${UNSEEN:-"10 40 90"}
UPDATES=${UPDATES:-2000}
EPISODES=${EPISODES:-2000}
JOBS=${JOBS:-8}

die() { echo "training/exp_run.sh: $*" >&2; exit 1; }

case "$METHOD" in supervised|rl) ;; *) die "METHOD must be supervised or rl" ;; esac
case "$SPLIT" in val|test) ;; *) die "SPLIT must be val or test" ;; esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "JOBS must be a positive integer"
for value in $SEEDS $DELAYS $UNSEEN; do
  [[ "$value" =~ ^[0-9]+$ ]] || die "SEEDS, DELAYS and UNSEEN must be integers"
done
if [ -n "$EXPERIMENT" ]; then
  [[ "$EXPERIMENT" =~ ^EXP-[0-9]{3}$ ]] || die "EXPERIMENT must match EXP-NNN"
fi

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
NAME=${NAME:-"$METHOD-$SPLIT-$STAMP"}
OUT_REL="training/runs/$NAME"

# A result directory that already holds results is never reused, for either split.
if [ -d "$ROOT/$OUT_REL" ] \
   && [ -n "$(find "$ROOT/$OUT_REL" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
  die "$OUT_REL already exists and is not empty"
fi

# A test run must be refused before anything is created.
if [ "$SPLIT" = test ]; then
  [ "$UPDATES" = 4000 ] || die "SPLIT=test requires UPDATES=4000"
  [ "$EPISODES" = 2000 ] || die "SPLIT=test requires EPISODES=2000"
  seen=" "
  count=0
  for seed in $SEEDS; do
    case "$seen" in *" $seed "*) die "SPLIT=test requires SEEDS 100..109 without duplicates" ;; esac
    case " 100 101 102 103 104 105 106 107 108 109 " in
      *" $seed "*) ;;
      *) die "SPLIT=test requires SEEDS exactly 100..109" ;;
    esac
    seen="$seen$seed "
    count=$((count + 1))
  done
  [ "$count" = 10 ] || die "SPLIT=test requires SEEDS exactly 100..109"
  [ "$DELAYS" = "5 20 60" ] || die 'SPLIT=test requires DELAYS="5 20 60"'
  [ "$UNSEEN" = "10 40 90" ] || die 'SPLIT=test requires UNSEEN="10 40 90"'
  [ -n "$EXPERIMENT" ] || die "SPLIT=test requires EXPERIMENT=EXP-NNN"
  git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1 \
    || die "SPLIT=test requires a git work tree"
  [ -z "$(git -C "$ROOT" status --porcelain)" ] || die "SPLIT=test requires a clean tree"
  compgen -G "$ROOT/docs/experiments/$EXPERIMENT-*.md" >/dev/null \
    || die "no docs/experiments/$EXPERIMENT-*.md entry"
  [ ! -e "$ROOT/$OUT_REL" ] || die "$OUT_REL already exists"
fi

COMMIT=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
if [ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]; then DIRTY=yes; else DIRTY=no; fi
RUNTIME_ID=$(docker image inspect --format '{{.Id}}' ala-bench:runtime)
TRAIN_ID=$(docker image inspect --format '{{.Id}}' ala-bench:train)
MOUNT=$(cd "$ROOT" && pwd -W 2>/dev/null || printf '%s' "$ROOT")
mkdir -p "$ROOT/$OUT_REL"

EXPERIMENT_ARG=()
if [ -n "$EXPERIMENT" ]; then
  EXPERIMENT_ARG=(--experiment "$EXPERIMENT")
fi

run_container() {  # run_container IMAGE ARGS...
  local image=$1
  shift
  MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$MOUNT:/w" -w /w "$image" "$@"
}

run_one() {  # run_one METHOD DELAY SEED
  local method=$1 delay=$2 seed=$3
  local rel="$OUT_REL/$method-d$delay-s$seed"
  mkdir -p "$ROOT/$rel"
  if [ "$method" = supervised ]; then
    run_container ala-bench:train python -m training.run --backend torch --delay "$delay" \
      --seed "$seed" --batch 64 --lr 0.01 --data-start $((seed * 10000000)) \
      --updates "$UPDATES" --threads 1 \
      --commit "$COMMIT" --dirty "$DIRTY" --image "$TRAIN_ID" --out "$rel"
  else
    run_container ala-bench:train python -m training.rl_run --task e1 --delay "$delay" \
      --seed "$seed" --batch 64 --lr 0.01 --updates "$UPDATES" --threads 1 \
      --commit "$COMMIT" --dirty "$DIRTY" \
      --image "$TRAIN_ID" --out "$rel"
  fi
  run_container ala-bench:runtime python -m training.e1_eval "$rel/checkpoint.npz" \
    --delay "$delay" --split "$SPLIT" --episodes "$EPISODES" "${EXPERIMENT_ARG[@]}" \
    --commit "$COMMIT" --dirty "$DIRTY" --image "$RUNTIME_ID" --out "$rel/eval-d$delay.json"
  if [ "$delay" = 20 ]; then
    local unseen
    for unseen in $UNSEEN; do
      run_container ala-bench:runtime python -m training.e1_eval "$rel/checkpoint.npz" \
        --delay "$unseen" --split "$SPLIT" --episodes "$EPISODES" "${EXPERIMENT_ARG[@]}" \
        --commit "$COMMIT" --dirty "$DIRTY" --image "$RUNTIME_ID" \
        --out "$rel/eval-d$unseen.json"
    done
  fi
  if [ "$method" = supervised ]; then
    run_container ala-bench:train python -m training.probe "$rel/checkpoint.npz" \
      --delay "$delay" --split "$SPLIT" --episodes "$EPISODES" "${EXPERIMENT_ARG[@]}" \
      --commit "$COMMIT" --dirty "$DIRTY" --image "$TRAIN_ID" --out "$rel/probe.json"
  fi
  run_container ala-bench:train python -m training.decisions "$rel/checkpoint.npz" \
    --delay "$delay" --split "$SPLIT" --episodes "$EPISODES" "${EXPERIMENT_ARG[@]}" \
    --commit "$COMMIT" --dirty "$DIRTY" --image "$TRAIN_ID" --out "$rel/decisions.json"
}

fail=0
running=0
for delay in $DELAYS; do
  for seed in $SEEDS; do
    run_one "$METHOD" "$delay" "$seed" &
    running=$((running + 1))
    if [ "$running" -ge "$JOBS" ]; then
      wait -n || fail=1
      running=$((running - 1))
    fi
  done
done
while [ "$running" -gt 0 ]; do
  wait -n || fail=1
  running=$((running - 1))
done

[ "$fail" = 0 ] || die "at least one job failed"
echo "== results in $OUT_REL"
echo "== summarize: python -m training.exp_summary $OUT_REL --split $SPLIT --out summary.md --json summary.json"
