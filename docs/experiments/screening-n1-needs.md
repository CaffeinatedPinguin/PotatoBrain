# N1 screening: two decaying needs and the choice of goal

`val` screening, not citable. Run 2026-12-14, commit `local`, dirty, image `python:3.13.18-slim`
(Python 3.13.18), 0.86 s process CPU under the full test suite. Command and seeds:
[manifest](../results/skill/n1-needs-val-manifest.txt); raw JSON stays in the git-ignored `lab/runs/`.

## Design

The S0 world is unchanged (8 bits, 8 hidden one-bit rules). The start is seeded; the two needs are
two bits that change in its component. A need is `bit == 1`; reaching it fills the level, and filling
it again requires leaving (bit 0) and returning (bit 1), so the refill distance depends on the state.
Both levels start at 4, fall by 1 per tick and refill to 4; a level at 0 is a failure. The metric is
the share of 120 ticks with both levels above 0.

The agent sees the item, levels, goal bits and its own action results. Practice is the S0 96-pair
stream; `FeatureModelAgent` is frozen after `prepare`. Every policy gets the same model and stream and
differs only in the goal choice: `fixed` alternates A/B and switches only after the selected need is
refilled, `greedy` takes the lower level, `plan` the smallest `level - plan length` (earliest deadline
first, falling back to the level when a plan is missing), `random` the floor. `oracle` uses the same
rule with `IdealAgent` (true rules), so it measures the model, not an optimal policy. Plans are
shortest leave-and-return paths (`PLAN_NODES=512`). `needs_task` requires both bits to take 0 and 1 in
the start's component and verifies a refill plan from every reachable state. Fixed before the run:
`MAX_LEVEL=4`, `ticks=120`, `practice=96`, 30 worlds, seeds 0-2. A pilot fixed the level and tick
budget before the 30-world run; the official calibration is reported below.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Does a deadline-aware plan choice beat a fixed rotation and urgency, and by how much? 30 worlds, 3 seeds, 120 ticks cost 0.86 s CPU; a ranking here, not a mechanism, `test`, or an architecture choice. |
| 2-3 | Starts and bits are seeded; goals are visible, costs are not. The agent sees only its own `(item, operation, result)`; the oracle is explicit. Controls: fixed rotation, greedy, random; oracle and model share the planner. |
| 4-5 | Oracle 0.483 < 1.0; weakest learned 0.483 > random 0.332; best learned 0.499 minus random 0.332 = 0.168 < 0.2, so the run is inconclusive. Same worlds, bits, stream and model; only goal choice differs. |
| 6-7 | Held out: worlds 0-29, `val` only, one family, level and experience size. Per-world-seed rows are in the JSON; no timeouts. |
| 8-9 | No residents or resets; cost is one practice stream plus the plan cache and ticks. Next: one recorded difficulty change (rate or level) to raise best minus random above 0.2 before repeating. |

## Results on `val` (30 worlds, seeds 0-2, 120 ticks; 90 runs per policy)

`alive` is the mean over worlds per seed, then the median over seeds; the range is over all 90 runs;
`failures` counts a level reaching 0, `refills` counts fills, `no plan` counts decisions whose selected
need had no plan; all three are medians of per-seed means.

| policy | alive (range) | failures | refills | no plan |
|---|---|---|---|---|
| fixed | 0.499 (0.183-0.525) | 57.5 | 59.1 | 0.0 |
| greedy | 0.498 (0.125-0.525) | 57.4 | 59.0 | 0.0 |
| plan | 0.483 (0.025-0.525) | 54.2 | 55.8 | 0.0 |
| oracle | 0.483 (0.025-0.525) | 54.2 | 55.8 | 0.0 |
| random | 0.332 (0.042-0.425) | 24.4 | 58.9 | 0.0 |

Plan and oracle alive shares agree in all 90 world-seed pairs (random per seed: 0.332, 0.367, 0.289).

## What it shows and what it does not

- **Inconclusive at the 0.2 threshold.** The best learned policy (fixed 0.499) is 0.168 above random
  (0.332); the project threshold is 0.2, so this run does not select a rule. `plan` is 0.015-0.016
  below `fixed`/`greedy` (wins 36 of 90 pairs, ties 48, loses 6, with a min of 0.025 against fixed's
  0.183), but that is a description, not a selection.
- **Urgency is level with a fixed rotation.** 0.499 against 0.498; the difference is far below the
  threshold and does not separate them.
- **The model is not the bottleneck.** Plan and oracle scores are equal in every run; the loss belongs
  to the plan-length rule. The oracle shares that rule and is not a global ceiling: fixed and greedy
  beat it.
- **Failures, refills and no-plan.** Plan refills less often (55.8 vs 59.1) and has fewer failures
  (54.2 vs 57.5); random has 24.4 failures because it leaves needs at zero. No selected need lacked a
  plan in this run (`no plan` 0.0), so the level fallback was not exercised.
- **Not shown:** one family, one level, one practice size, three seeds, `val` only. The 0.168
  best-minus-random gap is below the 0.2 threshold; a larger or harder run would be needed to select.
- **Decision:** inconclusive; no goal-selection rule is selected from this screening.

## Research validity (after)

0-2 hold: per-seed means and ranges, the agent never sees the rules, the only oracle is explicit.
3-5: controls share the stream and model; the oracle is not a global ceiling. 6-9: one family,
`val` only, per-run rows, no resident; the best-minus-random gap is 0.168, so no rule is selected.
