#!/usr/bin/env bash
# LAB-006: run one official EXP-003 evaluation matrix into training/runs/<NAME>.
# Environment: VARIANT=5a|5b, SPLIT=val|test, SEEDS="0 1 2", EXPERIMENT (test only),
# DELAYS/UNSEEN default to "5 20 60"/"10 40 90", or "60"/"" for SPLIT=test,
# UPDATES=2000, EPISODES=2000, JOBS=8, NAME, LEDGER, TEST_BLOCK_KIND=test|parity|paired.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"

VARIANT=${VARIANT:-5a}
SPLIT=${SPLIT:-val}
SEEDS=${SEEDS:-"0 1 2"}
EXPERIMENT=${EXPERIMENT:-}
if [ "$SPLIT" = test ]; then
  DELAYS=${DELAYS:-"60"}
  UNSEEN=${UNSEEN:-}
else
  DELAYS=${DELAYS:-"5 20 60"}
  UNSEEN=${UNSEEN:-"10 40 90"}
fi
UPDATES=${UPDATES:-2000}
EPISODES=${EPISODES:-2000}
JOBS=${JOBS:-8}

die() { echo "training/mem_exp_run.sh: $*" >&2; exit 1; }
[ -f "$ROOT/scripts/test_ledger.sh" ] || die "scripts/test_ledger.sh is missing"
. "$ROOT/scripts/test_ledger.sh"

case "$VARIANT" in 5a|5b) ;; *) die "VARIANT must be 5a or 5b" ;; esac
case "$SPLIT" in val|test) ;; *) die "SPLIT must be val or test" ;; esac
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "JOBS must be a positive integer"
for value in $SEEDS $DELAYS $UNSEEN; do
  [[ "$value" =~ ^[0-9]+$ ]] || die "SEEDS, DELAYS and UNSEEN must be integers"
done
if [ -n "$EXPERIMENT" ]; then
  [[ "$EXPERIMENT" =~ ^EXP-[0-9]{3}$ ]] || die "EXPERIMENT must match EXP-NNN"
fi

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
NAME=${NAME:-"$VARIANT-$SPLIT-$STAMP"}
OUT_REL="training/runs/$NAME"
LEDGER=${LEDGER:-"$ROOT/docs/experiments/test-ledger.tsv"}
KIND=${TEST_BLOCK_KIND:-test}
shared=""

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
  [ "$DELAYS" = "60" ] || die 'SPLIT=test requires DELAYS="60"'
  [ "$UNSEEN" = "" ] || die 'SPLIT=test requires UNSEEN=""'
  [ -n "$EXPERIMENT" ] || die "SPLIT=test requires EXPERIMENT=EXP-NNN"
  case "$KIND" in test|parity|paired) ;; *) die "TEST_BLOCK_KIND must be test, parity or paired" ;; esac
  test_ledger_check "$LEDGER" "$EXPERIMENT" "$DELAYS" "$UNSEEN" "$EPISODES" "$KIND" \
    || die "$TEST_LEDGER_ERROR"
  shared=$TEST_LEDGER_SHARED
  [ -z "$shared" ] || echo "training/mem_exp_run.sh: WARNING $shared already used the test block" \
    "(delays $DELAYS, $EPISODES episodes)" >&2
  git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1 \
    || die "SPLIT=test requires a git work tree"
  [ -z "$(git -C "$ROOT" status --porcelain)" ] || die "SPLIT=test requires a clean tree"
  compgen -G "$ROOT/docs/experiments/$EXPERIMENT-*.md" >/dev/null \
    || die "no docs/experiments/$EXPERIMENT-*.md entry"
  [ ! -e "$ROOT/$OUT_REL" ] || die "$OUT_REL already exists"
fi

COMMIT=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)
if [ -n "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ]; then DIRTY=yes; else DIRTY=no; fi
if [ "$SPLIT" = test ]; then
  # The row is written after every check and before the first container, so an interrupted run
  # still consumes its block.
  test_ledger_record "$LEDGER" "$EXPERIMENT" "$DELAYS" "$UNSEEN" "$EPISODES" "$SEEDS" \
    "$COMMIT" "$KIND" "$shared"
  LEDGER_UTC=$TEST_LEDGER_UTC
fi
TRAIN_ID=$(docker image inspect --format '{{.Id}}' ala-bench:train)
MOUNT=$(cd "$ROOT" && pwd -W 2>/dev/null || printf '%s' "$ROOT")
mkdir -p "$ROOT/$OUT_REL"
if [ -n "$shared" ]; then
  printf '%s\n' "$shared" > "$ROOT/$OUT_REL/test-block-shared-with.txt"
fi

EXPERIMENT_ARG=()
if [ -n "$EXPERIMENT" ]; then
  EXPERIMENT_ARG=(--experiment "$EXPERIMENT")
fi
TEST_BLOCK_ARG=()
if [ "$SPLIT" = test ]; then
  test_ledger_token "$ROOT/$OUT_REL/test-block.json" "$EXPERIMENT" "$COMMIT" \
    "$LEDGER_UTC" "$DELAYS" "$UNSEEN" "$EPISODES" 0 "$KIND"
  TEST_BLOCK_ARG=(--test-block "$OUT_REL/test-block.json")
fi

run_container() {  # run_container IMAGE ARGS...
  local image=$1
  shift
  MSYS_NO_PATHCONV=1 docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$MOUNT:/w" -w /w "$image" "$@"
}

run_one() {  # run_one DELAY SEED
  local delay=$1 seed=$2
  local rel="$OUT_REL/$VARIANT-d$delay-s$seed"
  mkdir -p "$ROOT/$rel"
  run_container ala-bench:train python -m training.mem_run --variant "$VARIANT" \
    --delay "$delay" --seed "$seed" --batch 64 --lr 0.01 \
    --data-start $((seed * 10000000)) --updates "$UPDATES" --threads 1 \
    --commit "$COMMIT" --dirty "$DIRTY" --image "$TRAIN_ID" --out "$rel"
  run_container ala-bench:train python -m training.mem_e1_eval "$rel/checkpoint.npz" \
    --delay "$delay" --split "$SPLIT" --episodes "$EPISODES" "${EXPERIMENT_ARG[@]}" \
    "${TEST_BLOCK_ARG[@]}" --commit "$COMMIT" --dirty "$DIRTY" --image "$TRAIN_ID" \
    --out "$rel/eval-d$delay.json"
  run_container ala-bench:train python -m training.decisions "$rel/checkpoint.npz" \
    --delay "$delay" --split "$SPLIT" --episodes "$EPISODES" "${EXPERIMENT_ARG[@]}" \
    "${TEST_BLOCK_ARG[@]}" --commit "$COMMIT" --dirty "$DIRTY" --image "$TRAIN_ID" \
    --out "$rel/decisions.json"
  if [ "$delay" = 20 ]; then
    local unseen
    for unseen in $UNSEEN; do
      run_container ala-bench:train python -m training.mem_e1_eval "$rel/checkpoint.npz" \
        --delay "$unseen" --split "$SPLIT" --episodes "$EPISODES" "${EXPERIMENT_ARG[@]}" \
        "${TEST_BLOCK_ARG[@]}" --commit "$COMMIT" --dirty "$DIRTY" --image "$TRAIN_ID" \
        --out "$rel/eval-d$unseen.json"
      run_container ala-bench:train python -m training.decisions "$rel/checkpoint.npz" \
        --delay "$unseen" --split "$SPLIT" --episodes "$EPISODES" "${EXPERIMENT_ARG[@]}" \
        "${TEST_BLOCK_ARG[@]}" --commit "$COMMIT" --dirty "$DIRTY" --image "$TRAIN_ID" \
        --out "$rel/decisions-d$unseen.json"
    done
  fi
}

fail=0
running=0
for delay in $DELAYS; do
  for seed in $SEEDS; do
    run_one "$delay" "$seed" &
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
echo "== summarize: python -m training.mem_exp_summary $OUT_REL --baseline <EXP-001> --split $SPLIT --out summary.md --json summary.json"
