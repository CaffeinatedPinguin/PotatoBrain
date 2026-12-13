# S4 screening: planning against one-step selection on the same model

`val` screening for candidate selection, not an experiment entry and not citable; no number here is
a result. Run 2026-12-13 on branch `task/s4plan`, `commit: local`, `dirty: yes`, image
`python:3.13.18-slim`, Python 3.13.18, peak RSS 35,188 KiB, about 90 s CPU. Command and seeds:
[manifest](../results/skill/s4-planning-val-manifest.txt). Raw JSON stays in the git-ignored
`lab/runs/`; no archive is committed.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_eval --split val --variant composition --frozen yes --worlds 30 --tasks 4 \
  --depths 4,8 --practice 32,48,64,96 --agents model,oneshot,greedy --seeds 0,1,2 \
  --commit local --dirty yes --image python:3.13.18-slim \
  --out lab/runs/s4-composition-val.json
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_eval --split val --variant open --frozen yes --worlds 30 --tasks 4 \
  --depths 3,6 --practice 32,48,64,96 --agents model,oneshot,greedy --seeds 0,1,2 \
  --commit local --dirty yes --image python:3.13.18-slim \
  --out lab/runs/s4-open-val.json
```

## Design

The composition world has two independent depth-4 detour gadgets on disjoint bits: depth 4 needs one
gadget (the other at its goal), depth 8 both, and every shortest path first flips a detour bit away
from the goal. Practice 32/48/64/96 is the composition practice (the two single starts first, then
seeded pairs, never both gadgets ready); the frozen test deep-copies the agent after practice and
never observes during the test.

`model` is `ModelAgent` (`FeatureModelAgent` plus the BFS planner, `MAX_NODES = 256`). `oneshot`
(`OneStepAgent`) is the same `FeatureModelAgent` and the same observations, but `act` only predicts
the eight operations and takes the one with the smallest predicted Hamming distance to the goal;
ties use the seeded stream, an unknown prediction is no change, and no node is expanded. A test
compares the model state after identical practice, so the two agents differ only in action selection.

The detour cells are structural: the only forward step increases the Hamming distance, while every
step that does not increase it leaves the item unchanged, so a selector that never accepts an
increase cannot start. These cells cannot separate worse search from cannot start.

The control pre-applies the detour step to the start (detour bit 1, both chain bits 0), so the path
left is a forced decrease of depth 3 (one gadget) or 6 (both): the composition depths 4/8 minus one
detour step per gadget. The generator requires `all_shortest_paths_detour` False (some shortest path
has no increasing step); with `Hamming(start, goal) = depth`, every shortest path is free of one.
That depth difference is structural. It removes the guaranteed failure, not every disadvantage:
at the first control state the forward chain step and the inverse detour step both cut Hamming by
one, so the seeded tie decides whether the one-step moves forward or undoes the detour.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: how much of the frozen S3 result comes from search when the model, its practice and the action set are fixed, and what planning costs (act CPU, nodes, experiences). The control removes the guaranteed one-step failure. Two runs, practice below the 128 ceiling, 30 worlds and 3 seeds keep it under 20 min CPU. |
| 1 | Supports "on this variant, with this model and practice, planning changes the frozen solved rate by X on detour tasks and by Z on the control, at cost C"; not a mechanism, general intelligence, `test` or an architecture ranking. |
| 2 | Agents see only `(item, goal)` and observed transitions; starts are outside practice and the frozen test gives no observations. The detour cells are impossible for a strict one-step selector, which is why the control exists; control starts come after the away step and their shortest paths are verified. Operation indices are seeded and practice removes half the items. |
| 3 | Controls: `random` (floor), `greedy` (learned one-step table, not the same model), `oneshot` (same model, no search), plus task-check `random_walk_control`, `greedy_true` and `fixed_ops`. `history` is reported but its prior fails here (a detour bit is targeted twice), so `normalized` is not a ranking. |
| 4 | Practice 32/48/64/96. S3 had 0.221/0.008 at 32 and 1.000 at 128, so 128 is not repeated; 96 is the closest point below the ceiling. A floor at 96 or a ceiling at 32 is inconclusive, not negative. |
| 5 | Same world, practice pairs, observations, action set, model class, seeds and frozen protocol. Only action selection differs: the planner may expand 256 states per decision, the one-step evaluates eight predictions. Observe, build and act are timed separately. |
| 6 | Held out: 30 world instances and starts outside practice; one crafted family. Only `val`; no `test`, no new family. |
| 7 | Per-seed rows and totals are in the run JSON; the table reports medians over three seeds. Unsolved tasks and actions are counted; no learning curves or timeouts. Seeds are agent seeds. |
| 8 | Not applicable: no residents, no episode resets. Cost is the experience count and CPU of these runs, not summed with other components. |
| 9 | Next: a control whose first state has no tie (below), so a remaining gap is model error or search recovery, not a coin flip. |

## Results on `val` (frozen, 30 worlds, 4 tasks, median of 3 seeds)

`learn` is observe plus build; `model act` and `one-step act` are all actions of all tasks, solved
and unsolved; `nodes` are the planner's expanded states; `actions` is the number of frozen test
decisions. Costs sum three seeds; experiences are practice pairs (the two start states under all
eight operations included). The frozen test adds 0 observations. `greedy`/`random` stay at
0.000-0.028; `history` is 0.000 on detour and 0.132-0.509 on depth 3 control but is outside its
prior, so it is not a reference.

| family | practice | depth | model | one-step | experiences | learn ms | model act ms | one-step act ms | model nodes | actions m/o |
|---|---|---|---|---|---|---|---|---|---|---|
| detour | 32 | 4 | 0.221 | 0.000 | 2880 | 117.8 | 711.0 | 68.1 | 26144 | 1653/1848 |
| detour | 48 | 4 | 0.688 | 0.000 | 4320 | 183.2 | 397.3 | 72.0 | 13977 | 1266/1848 |
| detour | 64 | 4 | 0.948 | 0.000 | 5760 | 219.1 | 197.3 | 69.5 | 7179 | 972/1848 |
| detour | 96 | 4 | 1.000 | 0.000 | 8640 | 323.9 | 186.0 | 73.6 | 6264 | 924/1848 |
| detour | 32 | 8 | 0.008 | 0.000 | 2880 | 123.2 | 3592.9 | 202.7 | 133332 | 5717/5760 |
| detour | 48 | 8 | 0.592 | 0.000 | 4320 | 169.3 | 2076.5 | 198.6 | 79197 | 4070/5760 |
| detour | 64 | 8 | 0.892 | 0.000 | 5760 | 210.0 | 1770.6 | 198.7 | 68716 | 3289/5760 |
| detour | 96 | 8 | 1.000 | 0.000 | 8640 | 303.2 | 1730.5 | 207.3 | 64260 | 2880/5760 |
| control | 32 | 3 | 0.217 | 0.104 | 2880 | 115.0 | 695.8 | 57.4 | 26696 | 1730/1801 |
| control | 48 | 3 | 0.708 | 0.321 | 4320 | 168.6 | 298.7 | 50.7 | 11112 | 1251/1555 |
| control | 64 | 3 | 0.934 | 0.340 | 5760 | 210.7 | 148.5 | 52.0 | 5626 | 1023/1497 |
| control | 96 | 3 | 1.000 | 0.377 | 8640 | 294.0 | 116.1 | 51.0 | 4506 | 954/1470 |
| control | 32 | 6 | 0.054 | 0.036 | 2880 | 128.6 | 1350.6 | 70.3 | 46089 | 1992/1981 |
| control | 48 | 6 | 0.643 | 0.179 | 4320 | 177.4 | 649.1 | 63.1 | 22747 | 1393/1812 |
| control | 64 | 6 | 0.821 | 0.196 | 5760 | 219.7 | 606.9 | 59.4 | 22385 | 1213/1794 |
| control | 96 | 6 | 1.000 | 0.321 | 8640 | 317.7 | 507.7 | 59.2 | 18393 | 1008/1740 |

Detour cells have 77 (depth 4) and 120 (depth 8) tasks per seed, control cells 106 (depth 3) and 56
(depth 6; 3 worlds have no control task). Per-seed rates are in the run JSON; the one-step control
rates are seed-dependent (0.623/0.377/0.377 on depth 3 at 96). The detour 32-practice medians
reproduce S3 (0.221 and 0.008). The one-step and model learn columns agree within a few ms (same
model, same practice).

## What it shows and what it does not

- **Detour cells (structural).** With the same model and experience, planning solves 0.221/0.008 at
  32 practice and 1.000 at 96 (depth 4/8); one-step selection solves none. `every_path_detours =
  1.000` on both depths and `greedy_true` (true rules, no learning) also solves none: a structural
  floor, not model quality.
- **Control (no away step).** Planning still leads: 1.000 against 0.377 (depth 3) and 0.321 (depth
  6) at 96 practice. The control removes the guaranteed failure, not every disadvantage: the first
  state ties the forward chain step against the inverse detour step, so the seeded tie decides
  whether the one-step progresses or undoes the detour. `greedy_true` with a fixed tie solves 0.377
  (depth 3) and 0.071 (depth 6); the one-step at 96 is not separable from it here, so the no-tie
  control below decides. The tasks per world (up to four) differ only in spare bits (no rule reads
  them) and the one-step starts from the same RNG state, so they are one trial repeated up to four
  times (at most 60 distinct depth-3 and 27 depth-6 starts).
- **Cost.** Planning dominates when the model is weak: at depth 8 practice 32 it spends 3.6 s act
  CPU and 133k nodes against 0.20 s and 0 nodes (about 18x). It gets cheaper as the model improves:
  depth 8 practice 96 uses 1.7 s and 64k nodes (about 8x), depth 4 practice 96 0.19 s and 6.3k
  nodes (about 2.5x). At 96 learning (324/294 ms) exceeds depth-4 and depth-3 model act (186/116 ms),
  so learning dominates those shallow cells; the deeper cells stay planning-dominated. The frozen
  run also does a separate learning pass, not counted here.
- **Ceiling and floor.** The model is at 1.000 at 96 in every cell, so those are a selection
  condition, not a ranking; the 48 and 64 cells discriminate. The one-step is at a floor on the
  detour cells by construction; the control is the only place it is non-zero.
- **Not shown.** No mechanism, general intelligence, `test` or architecture ranking. One crafted
  rule family, one generator, `val` only, three seeds. The control is one step per gadget shorter
  (3/6 against 4/8), and the one-step rule is a specific myopic selector with seeded ties, not "no
  planning" in general. The planner budget is 256 nodes; cost and solved rate depend on it. Other
  rule families are not tested. The control tie prevents reading the control gap as model error
  alone.

## Next

A detour-free control whose first state has no tie between a productive and an unproductive move:
apply the detour and the first chain step (depth 2 for one gadget, 4 for both); two productive moves
may tie, but no unproductive move ties with them. If the one-step then matches planning, the gap above
is tie breaking; if it still lags, search is recovering model errors.
