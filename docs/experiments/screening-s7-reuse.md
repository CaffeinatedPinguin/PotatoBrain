# S7 screening: reused plans and a smaller node budget

`val` screening for candidate selection, not citable; no number is a result. Run 2026-12-14 on
`task/s7reuse2` (`commit: local`, `dirty: yes`, `python:3.13.18-slim`, Python 3.13.18); commands, seeds and CPU in the [manifest](../results/skill/s7-reuse-val-manifest.txt).

## Design

Same `ModelAgent` and practice everywhere; only action selection differs. **(a) `model`** plans a BFS
before every action. **(b) `reuse`** runs the remaining plan and replans only when the state differs
from the prediction, the goal changes or the plan ends; seeing the state is not learning and
`--frozen yes` adds no `observe`.
An `observe` drops the plan being executed, so while learning `reuse` replans after every observation. **(c) `reuse_memory`** caches `(state, goal) -> predicted suffix`
for every state of a found plan, cleared on `observe`; it carries only predicted operations for the
same goal. **(d)** repeats (a) and (b) with `--budget 16, 32, 64, 128` expanded states per action.

Composition world, depths 4/8, practice 48/64/96, 30 worlds, seeds 0-2, frozen; 77 tasks per seed at
depth 4 and 120 at depth 8 (some worlds yield fewer than four depth-4 tasks). `nodes` and `us/task`
are means per task; `us/task` is `act` only (observe, `prepare`, deepcopy and the learned pass
excluded); memory is the final cache size over 30 worlds.

(c) cannot test cross-task transfer here: the rules read and target only the three active bits of each
gadget, so the spare bits are never read and tasks with different spares have disjoint reachable
sets; depth 8 has one start per spare, and the two depth-4 starts with the same spare meet only at the
goal. No two tasks in a cell share a non-goal state, so the cache acts only within a task; the reversed-order run is an empty control.

## Research validity (before)

| # | Answer |
|---|---|
| 0-3 | Will reuse cut planning CPU at the same frozen solved rate, and where does a smaller budget lose effectiveness? Six runs under 15 min CPU; not obvious beforehand because only the 256-node model was measured (S4). The result supports "with this model, practice and family, reuse changes frozen solved by 0 and nodes/CPU by X"; not a mechanism, general intelligence, `test` or a ranking. Agents see only `(item, goal)` and observed transitions; starts are outside practice and the frozen test adds no observations. Memory stores only predicted suffixes for the same goal, never hidden rules, and clears on `observe`. Controls: the same model without reuse, `random`, `history` (its prior fails here), the task-level random walk, `greedy_true` and fixed ops. |
| 4-6 | Practice 48/64/96 with depths 4 and 8. S4 was at 1.000 at 96, so 48 and 64 discriminate; 96 is a reported ceiling, and a floor after reuse says the model is the limit. Same world, practice, observations, action set, model class and seeds; only the action rule and node budget differ, with observe, build and act timed apart. Held out: 30 world instances and starts outside practice, one crafted family, `val` only. |
| 7-9 | Per-seed rows are in the run JSON; the table reports medians over three seeds over 77/120 tasks, solved and unsolved separate, no timeouts. Not applicable: no residents or episode resets; cost is the experience count and CPU of these runs. Next: a task pair that actually shares a state, below. |

## Results on `val` (frozen, 30 worlds, 4 tasks, median of 3 seeds; `m/r/x` = model/reuse/reuse_memory, `-` = no unsolved task)
| p | d | solved m/r/x | nodes solved m/r/x | nodes unsolved m/r/x | us/task solved m/r/x | us/task unsolved m/r/x | memory x |
|---|---|---|---|---|---|---|---|
| 48 | 4 | 0.688/0.688/0.688 | 42.3/19.5/19.5 | 100.6/85.2/54.1 | 1216/523/517 | 2874/2571/1575 | 362 |
| 48 | 8 | 0.592/0.592/0.592 | 177.1/50.0/50.0 | 287.7/253.5/113.9 | 4487/1125/1133 | 7343/6548/2660 | 919 |
| 64 | 4 | 0.948/0.948/0.948 | 27.0/16.1/16.1 | 106.0/106.0/99.0 | 726/400/412 | 2804/2823/2863 | 356 |
| 64 | 8 | 0.892/0.892/0.892 | 176.1/53.1/53.1 | 312.7/289.0/155.2 | 4436/1213/1301 | 8180/7636/3793 | 992 |
| 96 | 4 | 1.000/1.000/1.000 | 27.1/16.2/16.2 | - | 742/388/420 | - | 372 |
| 96 | 8 | 1.000/1.000/1.000 | 178.5/46.1/46.1 | - | 5416/1277/1136 | - | 1080 |

Budget 64/128 reproduce the 256 solved rate everywhere; 32 gives 0.636/0.948/1.000 (depth 4) and
0.275/0.433/0.475 (depth 8), 16 gives 0.623/0.935/1.000 and 0.083/0.125/0.100. `reuse` equals `model`
in solved at every budget; `us/task` is `act` only, and the new checks shift default S0-S4 act/observe CPU without changing solved, so old CPU columns are not directly comparable.
## What it shows and what it does not
- Reuse cuts nodes per solved task by about 2x (depth 4) and 3.5x (depth 8), and plan CPU by about 2-4x, with no solved-rate change; 96 is a ceiling, 48 and 64 discriminate.
- Budget 64 is enough for this family; 32 and 16 lose depth-8 tasks. (c) lowers unsolved nodes within a task but tests no cross-task transfer; hierarchical planning is not needed here.
- Not shown: another family, `test`, general planning, a mechanism or a ranking; memory exists only in the frozen check and the CPU is machine-specific.

## Next
A feasible pair in one 8-bit composition world: run a depth-8 task, then a depth-4 task whose start is
the state four operations along the depth-8 plan (same goal and spares), frozen and in both orders;
a cache hit in the second task would be the first direct test of cross-task transfer.
