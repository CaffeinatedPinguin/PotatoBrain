# S2 screening: a forced chain with a step away from the goal

`val` screening for candidate selection, not an experiment entry and not citable; no number here is a
result. Run 2026-12-13 on branch `task/s2detour`; the commit is local and not published (`commit:
local`, `dirty: yes`, image `python:3.13.18-slim`, Python 3.13.18, peak RSS 38,412 KiB). Record:
[manifest](../results/skill/s2-detour-val-manifest.txt) (`s2-detour-val.json`, 30 worlds, up to 4 tasks,
depths 4/6/8, seeds 0-2); the repository keeps no archives, so the JSON is not stored.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_eval --split val --variant detour --frozen yes --worlds 30 --tasks 4 \
  --depths 4,6,8 --practice 0,8,32,128 \
  --agents random,greedy,table,history,model --seeds 0,1,2 \
  --commit local --dirty yes --image python:3.13.18-slim \
  --out lab/runs/s2-detour-val.json
```

## Design

The S0/S1 world cannot hold the target: a shortest path whose dependency chain equals its length fires
every step, and a repeated firing needs its condition restored in between, which shortens the chain;
all targets are distinct, so `Hamming(start, goal) = depth` and no step moves away (the 0/300 depth-4
intersection).

`lab.skill.detour_world(split, index, depth)` is a new variant; the old `world` is unchanged. A seeded
role split gives a detour bit, `depth - 2` chain bits and a fixed bit, and a seeded operation
permutation hides the chain order. The chain flips the detour bit while the first chain bit is 0, walks
the chain and restores the detour bit once the last chain bit is 1; the fixed bit never changes, so
unused operations never fire. The unique shortest path is the chain, its first step increases the
Hamming distance, and `chain_bounds` returns `(depth, depth)`; `detour_tasks` keeps a task only when BFS
distance, `chain_bounds` and `all_shortest_paths_detour` (a DAG dynamic program) agree. Every generated
start has its detour, chain and fixed bits at 0 and only free bits vary, so depth 8 (six chain bits, no
free bit) has one possible start `(0,) * 8`: a feasibility point, not a generalisation test.

**Frozen check (primary):** after practice the agent is deep-copied per task and never calls `observe`,
so every task sees the same knowledge and the result is independent of task order (tested). A separate
pass uses the old protocol, observing during the test, and is reported as `solved_learning`, never
mixed. The feature model's trees are built once after practice (`prepare`), before the copy and before
any `act` is measured, so the plan CPU elsewhere in this file excludes the build; the build cost is
reported separately as `build_cpu_us` (one build per world, row total). Per task, the planner's
expanded nodes and act CPU are split into solved and unsolved groups.
The old S0/S1 evaluator observes during the test (checked in `lab/skill_eval.py`), so those published
numbers include in-test learning; the old variant is unchanged and keeps that behaviour (`--frozen`
defaults to `no`).

Screening: `val` only, 30 worlds, up to 4 tasks, practice 0/8/32/128, five agents, seeds 0-2, no
threshold; depth 4 is primary, 8 is the generator's highest and 6 covers its sparse cell. About 30 s.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: does the learned feature model plan the forced detour from practice knowledge alone, below saturation, and how much of the earlier result came from in-test learning? The frozen and learning columns answer the second part; cost is measured separately. The S0/S1 matrix has no such task. |
| 1 | It would support "on this variant, agents X solve Y frozen at practice Z, at cost C"; not a mechanism, general intelligence, `test` performance, in-test adaptation or an architecture ranking. |
| 2 | Agents see only `(item, goal)` and observed transitions; frozen tasks get no test observations. Starts are outside practice. `greedy_true` should fail (the away step is needed); random walk and `fixed_ops` are controls. Free bits are arbitrary, practice removes half the starts, and operation indices are permuted, so the zero start or index order is not a solution. |
| 3 | Controls: random, learned greedy, `table`, `history`, `model`, plus `random_walk_control`, `greedy_true`, `fixed_ops`. `history` assumes pairwise different targets; this variant targets the detour bit twice and never the fixed bit, so it is outside its family: `normalized` is not a ranking. |
| 4 | Difficulty: practice 0/8/32/128 and depths 4, 6, 8. Fewer starts per depth make deep cells sparse; a ceiling at 128 or a floor at 0 is inconclusive, not negative. |
| 5 | Observations, practice pairs, action set and planner budget are equal. Priors are not: `history` is wrong here, `model` gets object features, `table` neither; reported separately. |
| 6 | Held out: starts outside practice and world instances; one fixed rule family. Only `val`; no `test`, no new family. |
| 7 | Per-seed rows are in the run's JSON with frozen and learning medians; costs are per task in both outcome groups. No learning curves or timeouts; seeds are agent seeds, not episodes. |
| 8 | Not applicable: no residents, no episode resets. Cost is per act/observe and peak RSS of this run, not summed. |
| 9 | Next: composition (two independent detour gadgets on disjoint bits) with the same frozen protocol and cost fields at practice below saturation, separating a single-chain learner from a two-chain composer; move practice first if every agent is at a ceiling or floor. |

## Results on `val` (frozen median; `model` test-learning and cost; 3 seeds)

| practice | depth | model frozen | model learn | history | greedy | table | random | nodes/task solved | unsolved | µs/task solved | unsolved |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 4 | 0.000 | 0.008 | 0.000 | 0.000 | 0.000 | 0.000 | – | 8.0 | – | 47 |
| 8 | 4 | 0.000 | 0.109 | 0.000 | 0.000 | 0.000 | 0.000 | – | 123.4 | – | 2636 |
| 32 | 4 | 0.101 | 0.546 | 0.000 | 0.008 | 0.008 | 0.000 | 14.3 | 32.2 | 355 | 836 |
| 128 | 4 | 1.000 | 1.000 | 0.000 | 0.008 | 0.008 | 0.000 | 11.6 | – | 281 | – |
| 0 | 6 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 12.0 | 12.0 | 63 | 65 |
| 8 | 6 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | – | 250.1 | – | 5451 |
| 32 | 6 | 0.082 | 0.525 | 0.000 | 0.000 | 0.000 | 0.000 | 38.8 | 166.2 | 1098 | 4288 |
| 128 | 6 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 40.3 | – | 987 | – |
| 0 | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | – | 16.0 | – | 88 |
| 8 | 8 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | – | 386.1 | – | 8602 |
| 32 | 8 | 0.000 | 0.200 | 0.000 | 0.000 | 0.000 | 0.000 | – | 621.2 | – | 16738 |
| 128 | 8 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 130.5 | – | 3437 | – |

`–` means no task in that outcome group; nodes and CPU are mean per task (medians over the three
seeds), `µs` is act CPU only and excludes copying, observation and the model build. Cost columns are
`model`; the run's JSON has the same fields for every planner and the learning medians for every agent
(not stored: see the manifest). The build is separate, `build_cpu_us`: one build per world after
practice, 0.06/2.2/34-35/108-115 ms per row at practice 0/8/32/128 (0.07, 1.1 and 3.6-3.8 ms per
world).

| depth | tasks | worlds without tasks | min chain = depth | every path detours | Hamming = depth | random walk | greedy_true | fixed_ops |
|---|---|---|---|---|---|---|---|---|
| 4 | 119 | 0 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.034 |
| 6 | 61 | 2 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 8 | 15 | 15 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## What it shows and what it does not

- Frozen, the feature model generalises poorly from 32 practice: 0.101 at depth 4 and 0.082 at depth 6.
  The earlier 0.546 and 0.525 came mostly from in-test learning (the learn column); at 128 practice
  frozen is 1.000 at every depth, which is saturated and only a selection condition for a next design,
  not a validation. The frozen model solves 0.000 at practice 0 and 8 at depth 4, so the small-practice
  cases are a floor.
- Planning cost grows with depth and with failure: at practice 32 a solved depth-4/6 task costs 14/39
  nodes and 0.36/1.1 ms, an unsolved one 32/166 nodes and 0.8/4.3 ms; at depth 8 practice 32 all tasks
  are unsolved at 621 nodes and 16.7 ms. At 128 the model is cheap where it succeeds (12-131 nodes,
  0.3-3.4 ms), so the learned rules, not search, carry the result.
- Controls stay at 0.000-0.008 frozen; the Hamming oracle solves none and fixed index order 3.4 % only
  at depth 4, so no shortcut is systematic. `history` is outside its assumptions and frozen at 0.000
  with no test observations, so its cells and the empty `normalized` set are not a fair reference;
  `beats_reference` and `cells_beaten` are not computed for this variant.
- No mechanism or other family is shown: one crafted gadget, a unique shortest path over 256 states,
  one-condition trees that match its rules. The 128-practice cells are a selection condition, not
  independent validation (the independent check is in the tests). Every start has the detour, chain and
  fixed bits at 0, so depth 8 has one possible start `(0,) * 8` per world and 15 tasks overall: a
  feasibility point, with no conclusion about generalisation or composition.

## Research validity (after)

The before answers hold. 0-1: the frozen primary separates generalisation from in-test adaptation; the
128 cells are saturated, a selection condition rather than independent validation. 2-3: the task
checks show the property; the `greedy_true` oracle solves none, fixed order 3.4 % at depth 4; history is
invalid and `normalized` is empty. 4: practice 32 separates frozen from learned; 6: only `val`, one
family; 7: per-seed rows and costs are in the run's JSON (not stored, see the manifest). 8: no
resident. 9: the next test is composition under the frozen protocol.
