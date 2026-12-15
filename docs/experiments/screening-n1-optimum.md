# N1 optimum: exact ceiling and the order/model decomposition

`val` screening, not citable. Run 2026-12-14, commit `local`, dirty, image `python:3.13.18-slim` (Python 3.13.18), 40.6 s process CPU under the full test suite. Command and seeds: [manifest](../results/skill/n1-optimum-val-manifest.txt); raw JSON stays in git-ignored `lab/runs/`.

## Design

S0 world, `needs_task`, practice 96, `MAX_LEVEL=4`, 120 ticks, 30 worlds and seeds 0-2 are unchanged from [screening-n1-needs.md](screening-n1-needs.md). Both optima are exact finite-horizon DP on `(item, level0, level1)` (256 x 5 x 5 = 6400 states): decay first, one action per tick, refill on a 0 -> 1 bit transition; the satisfied flag equals `item[bit] == 1` in `skill_needs.run`. The full optimum may choose any of 8 operations each tick. The constrained optimum has the existing interface: choose one of the two needs, then take the first step of its cached refill plan (`PlanCache`, `PLAN_NODES=512`, same planner budget as the strategies; a missing plan uses operation 0, an unknown prediction means no change). Both see the item and levels and have horizon 120. True-rule optima are full-information ceilings, not resident-reachable (hidden rules); learned-model versions use the same frozen feature model and observations and are resident-reachable (the constrained one matches the current policy interface), with extra planning cost and no extra experience. Existing `fixed`, `greedy`, `plan`, `random` run on oracle and learned `PlanCache` with the same dynamics, worlds, seeds and stream.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Full and constrained ceilings split ordering from execution/lookahead and model loss; 40.6 s CPU. Only this family, level and practice; not a mechanism, `test`, or architecture choice. |
| 2-3 | Seeds/goals visible, rules hidden; true-rule optima are explicit oracle ceilings. Controls: fixed, greedy, plan, random and both optima under each model. |
| 4-5 | Optima 0.506 < 1.0, random 0.332, not saturated. Same stream, model, ticks and budget; full DP has exact predictions and free operation choice, constrained DP and strategies share the refill-plan interface. |
| 6-7 | Held out: `val` worlds 0-29, seeds 0-2, one family/level/practice; per-world-seed rows in JSON; no timeouts. |
| 8-9 | No resident or reset; cost is one practice stream, caches and four DP solves per world. Next: a different practice/difficulty is a new owner-approved scope. |

## Results on `val` (30 worlds, seeds 0-2, 120 ticks)

Alive share is the median over seeds of per-seed means over worlds (mean over 30 deterministic worlds for optima); loss is against the full true-rule optimum (0.5056). `model_mismatches` in the JSON counts 128 differing predictions over 61,440 `(item, operation)` pairs across 30 worlds, yet no reported cell median moved.

| order | true rules | learned model | loss (learned) |
|---|---|---|---|
| full optimal | 0.5056 | 0.5056 | 0.0000 |
| constrained optimal | 0.5056 | 0.5056 | 0.0000 |
| fixed | 0.4994 | 0.4994 | 0.0061 |
| greedy | 0.4978 | 0.4978 | 0.0078 |
| plan | 0.4825 | 0.4825 | 0.0231 |
| random | 0.3319 | 0.3319 | 0.1736 |

The constrained optimum equals the full optimum on all 30 worlds. Decomposition of learned-model loss: `total = order + execution + model + rest`, with order = constrained optimum - strategy under true rules, execution = full optimum - constrained optimum, model = full optimum - full optimum under learned model, rest = interaction residual.

| order | total | order | execution | model | rest |
|---|---|---|---|---|---|
| fixed | 0.0061 | 0.0061 | 0.0000 | 0.0000 | 0.0000 |
| greedy | 0.0078 | 0.0078 | 0.0000 | 0.0000 | 0.0000 |
| plan | 0.0231 | 0.0231 | 0.0000 | 0.0000 | 0.0000 |
| random | 0.1736 | 0.1736 | 0.0000 | 0.0000 | 0.0000 |

## What it shows and what it does not

- **Simple control is close to both ceilings.** `fixed` reaches 0.4994 against 0.5056 full and constrained optimum (98.8 % of the ceiling; gap 0.0061). The gap is below the 0.2 resolution threshold, so it is inconclusive as a ranking between `fixed` and optimum; no complex policy is required to approach the ceiling, and `plan` does not beat `fixed`.
- **All measured loss is need-choice ordering.** Order loss is 0.0000-0.1736; execution/lookahead loss is 0.0000, model loss is 0.0000 and rest is 0.0000. Longer lookahead beyond the refill-plan interface adds nothing at this level/practice, and the learned model is not the bottleneck (negative results, not a mechanism claim).
- **Sub-0.2 differences stay inconclusive.** `fixed` vs `greedy` (0.0017), `fixed` vs `plan` (0.0169), `fixed` vs optimum (0.0061) select nothing.
- **Not shown:** one family, level, practice size, `val` only, no resident; the true-rule ceilings are full-information bounds, not learner policies.

## Research validity (after)

0-2 hold: exact full and constrained DP versus existing strategies on the same dynamics, per-seed rows and mismatch counts in JSON, resident never sees rules. 3-5: controls share stream, model and budget; oracle ceilings explicit and not saturated. 6-9: `val` only, one family, no resident; `fixed` is within 0.0061 of the ceiling, execution 0.0000, model loss 0.0000, rest 0.0000, no rule selected by a sub-0.2 gap.
