#!/usr/bin/env bash
# Shared test-block ledger for the runners; new rows keep seven columns plus optional shared/kind.
TEST_LEDGER_HEADER=$'utc\texperiment\tdelays\tunseen\tepisodes\tseeds\tcommit'
TEST_LEDGER_ERROR="" TEST_LEDGER_SHARED="" TEST_LEDGER_UTC=""

_delays_overlap() {  # lhs rhs
  local a b
  for a in $1; do for b in $2; do [ "$a" = "$b" ] && return 0; done; done
  return 1
}
_delay_sets_equal() {
  local a
  for a in $1; do case " $2 " in *" $a "*) ;; *) return 1 ;; esac; done
  for a in $2; do case " $1 " in *" $a "*) ;; *) return 1 ;; esac; done
  return 0
}
_episode_range() {  # value -> sets EP_START EP_END (half-open)
  if [[ "$1" =~ ^([0-9]+)$ ]]; then EP_START=0; EP_END=$1
  elif [[ "$1" =~ ^([0-9]+)-([0-9]+)$ ]]; then
    EP_START=${BASH_REMATCH[1]}; EP_END=$((BASH_REMATCH[2] + 1))
  else return 1; fi
}

test_ledger_check() {  # ledger experiment delays unseen episodes [kind] [start]
  local ledger=$1 experiment=$2 delays=$3 unseen=$4 episodes=$5 kind=${6:-test} start=${7:-0}
  local utc led_experiment led_delays led_unseen led_episodes led_seeds led_commit led_kind row_kind line
  local new_start=$start new_end=$((start + episodes)) led_start led_end prior=0
  TEST_LEDGER_ERROR="" TEST_LEDGER_SHARED=""
  [ -f "$ledger" ] || { [ "$kind" = test ] || { TEST_LEDGER_ERROR="$kind requires a prior test row for $experiment on this block"; return 1; }; return 0; }
  while IFS= read -r line; do
    [ -n "$line" ] || continue
    line=${line//$'\t'/|}
    IFS='|' read -r utc led_experiment led_delays led_unseen led_episodes led_seeds led_commit led_kind <<< "$line"
    [ "$utc" = utc ] && continue
    [ -n "$led_experiment" ] || continue
    row_kind=${led_kind:-test}
    case "$row_kind" in shared-with:*) row_kind=test ;; esac
    _episode_range "$led_episodes" || continue
    led_start=$EP_START; led_end=$EP_END
    local ranges_overlap=0 ranges_equal=0 delays_overlap=0
    [ "$new_start" -lt "$led_end" ] && [ "$led_start" -lt "$new_end" ] && ranges_overlap=1
    [ "$new_start" = "$led_start" ] && [ "$new_end" = "$led_end" ] && ranges_equal=1
    _delays_overlap "$delays" "$led_delays" && delays_overlap=1
    if [ "$row_kind" = test ] && [ "$led_experiment" = "$experiment" ] \
       && [ "$ranges_equal" = 1 ] && _delay_sets_equal "$delays" "$led_delays"; then
      prior=1
    fi
    if [ "$kind" = test ] && [ "$led_experiment" = "$experiment" ]; then
      TEST_LEDGER_ERROR="$experiment is already recorded in $ledger; a test block is used once"
      return 1
    fi
    if [ "$ranges_overlap" = 1 ] && [ "$delays_overlap" = 1 ]; then
      if [ "$ranges_equal" = 1 ]; then
        [ "$led_experiment" = "$experiment" ] || TEST_LEDGER_SHARED="$led_experiment"
        continue
      fi
      TEST_LEDGER_ERROR="$experiment ($episodes episodes) partially overlaps the $led_experiment test block ($led_episodes episodes) in $ledger"
      return 1
    fi
  done < "$ledger"
  if [ "$kind" != test ] && [ "$prior" = 0 ]; then
    TEST_LEDGER_ERROR="$kind requires a prior test row for $experiment on this block"
    return 1
  fi
  return 0
}
test_ledger_record() {  # ledger experiment delays unseen episodes seeds commit [kind] [shared]
  local ledger=$1 experiment=$2 delays=$3 unseen=$4 episodes=$5 seeds=$6 commit=$7
  local kind=${8:-test} shared=${9:-} extra=""
  if [ "$kind" != test ]; then extra=$'\t'"$kind"
  elif [ -n "$shared" ]; then extra=$'\t'"shared-with:$shared"; fi
  [ -f "$ledger" ] || printf '%s\n' "$TEST_LEDGER_HEADER" > "$ledger"
  TEST_LEDGER_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s%s\n' "$TEST_LEDGER_UTC" "$experiment" \
    "$delays" "$unseen" "$episodes" "$seeds" "$commit" "$extra" >> "$ledger"
}
test_ledger_token() {  # path experiment commit utc delays unseen episodes start [kind]
  printf '{"experiment": "%s", "commit": "%s", "utc": "%s", "delays": "%s", "unseen": "%s", "episodes": %s, "start": %s, "kind": "%s"}\n' \
    "$2" "$3" "$4" "$5" "$6" "$7" "$8" "${9:-test}" > "$1"
}
