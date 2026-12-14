# P2b screening: backward planning goal size against forward planning

`val` screening for candidate selection, not an experiment entry and not citable; no number here is
a result. Run 2026-12-14 on branch `task/p2b`, `commit: local`, `dirty: yes`, image
`python:3.13.18-slim`, Python 3.13.18, about 18 s for the ideal grid and 5 s for the learned
follow-up in the gate container. Commands and seeds:
[manifest](../results/skill/p2b-backward-val-manifest.txt). Raw JSON stays in the git-ignored
`lab/runs/`; no archive is committed.

The previous tables are not comparable with these cells: the chain now draws operation numbers from
the `depth+16` pool, which also changes the drawn values and tasks, and the first P2 table had a
`full` family that fixed all 16 bits. Every old cell is replaced; no old/new comparison is made.

## Design

A 16-bit world: a seeded chain of `depth` single-condition flip rules sets `depth` goal bits in a
forced order (rule `i` flips chain bit `i` when chain bit `i-1` already has its goal value; the first
rule reads a trigger bit). `0`, `8` or `16` distractor rules act on spare bits when their condition
holds, so they change the item but never a goal bit or a chain condition. The goal fixes the last
`1`, `2`, `4` or all eight chain bits; the selection rule is the same suffix in every case. The
operation pool has `depth+16` slots: the chain samples `depth` numbers from it with a seed that
excludes `k`, the distractors take the remaining numbers in a seeded order, and unused slots are
filled with never-firing rules, so an operation number does not reveal a distractor (the padding
rules themselves are recognisable by their value; the tested planners do not use that). The chain, its
bit roles, its operation numbers and the tasks are identical for every `k`; a test pins that
invariance. Known in advance: a partial goal and single-condition rules favour backward regression,
while forward search pays per distractor.

The planners see only the start and a `Goal` (the constrained bits and their values, sorted by bit
so the order leaks no chain order), never the full goal item or the depth; the full task stays with
the evaluator and the verifier. Both count expanded nodes and check the same limit at the same
moment (before the pop): a forward node is a state, a backward node is a set of bit conditions
`(mask, values)`, not a state. Every returned plan is
applied in the real world. `ideal` uses the true rules (zero planning error) and is the main screen;
`learned` uses one observation-only rule model for both planners, trained on random
`(item, operation)` practice with 10 samples per operation and reported only at `k = 8`; the model
is never told the bit roles, the goal bits or which operations are distractors.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Does the goal size, not a change of the world, move backward's threshold, and where does it overtake forward's distractor cost? 30 worlds, 2 tasks, depth 8, 4 goal sizes, 3 distractor counts, 3 seeds and 3 limits stay within the screening budget. |
| 1 | Supports "on this family, with these rules and limits, backward/forward solved X/Y at cost C"; not a mechanism, general intelligence, `test` or an architecture ranking. |
| 2 | Shortcuts: goal bits (sorted) and bit roles are not given, and the tested planners read no
distractor flag (padding rules are recognisable by value); chain numbers come from the `depth+16` pool, so a number does not mark a distractor; the chain, operation numbers and tasks are fixed across `k` (tested); practice is independent of task paths. |
| 3 | Controls: forward vs backward on identical rules and tasks, ideal vs learned rules, distractor counts 0/8/16 (search pressure) and goal sizes 1/2/4/all (backward goal-order pressure). |
| 4 | Limits 64/256/1024 are below the 2^16 state space. Ten samples per operation is below saturation: the observed learned cap is 0.433 at accuracy 0.887; the cap is measured, not derived from accuracy, and a ceiling or floor is inconclusive. |
| 5 | Same worlds, tasks, chain rules, practice distribution, models and node limits for both planners; only the search direction differs. CPU is the planning call only; verification is excluded. |
| 6 | Held out: 30 world instances and task starts drawn independently of practice; one crafted family and four chain-suffix goal sizes. Only `val`; no `test`. |
| 7 | Per-seed rows are in the run JSON; the table reports medians. Solved and unsolved tasks are counted separately with their nodes and CPU. |
| 8 | Not applicable: no residents or episode resets. Cost is the planning time and nodes in these runs. |
| 9 | Next: exact rules, one goal bit, a larger depth or more tasks; staying cheap at 64 nodes would show whether the effect is goal order or rule learning. |

## Results on `val` (medians of 3 seeds; solved at 64/256/1024; nodes and ms at 1024)

`1`/`2`/`4`/`all` are chain-suffix goal sizes; depth is 8. `nodes` and `ms` split solved/unsolved
tasks; `–` means no task in that group. Plans are verified in the real world. Backward nodes are
identical for every `k` at a fixed goal size; its CPU is essentially flat because the 24-slot pool
is fixed (0.16-0.19 ms at 46 nodes, 1.59-1.91 ms at 370).

| family | d | k | fwd solved 64/256/1024 | bwd solved 64/256/1024 | fwd nodes s/u | bwd nodes s/u | fwd ms s/u | bwd ms s/u |
|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 0 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 31/– | 46/– | 0.21/– | 0.16/– |
| 1 | 8 | 8 | 0.000/0.083/1.000 | 1.000/1.000/1.000 | 505/– | 46/– | 4.75/– | 0.19/– |
| 1 | 8 | 16 | 0.000/0.000/1.000 | 1.000/1.000/1.000 | 748/– | 46/– | 7.16/– | 0.17/– |
| 2 | 8 | 0 | 1.000/1.000/1.000 | 0.433/1.000/1.000 | 31/– | 73/– | 0.21/– | 0.28/– |
| 2 | 8 | 8 | 0.000/0.083/1.000 | 0.433/1.000/1.000 | 505/– | 73/– | 4.26/– | 0.28/– |
| 2 | 8 | 16 | 0.000/0.000/1.000 | 0.433/1.000/1.000 | 748/– | 73/– | 7.51/– | 0.31/– |
| 4 | 8 | 0 | 1.000/1.000/1.000 | 0.000/1.000/1.000 | 31/– | 184/– | 0.23/– | 0.76/– |
| 4 | 8 | 8 | 0.000/0.083/1.000 | 0.000/1.000/1.000 | 505/– | 184/– | 4.13/– | 0.75/– |
| 4 | 8 | 16 | 0.000/0.000/1.000 | 0.000/1.000/1.000 | 748/– | 184/– | 7.23/– | 0.81/– |
| all | 8 | 0 | 1.000/1.000/1.000 | 0.000/0.000/1.000 | 31/– | 370/– | 0.21/– | 1.59/– |
| all | 8 | 8 | 0.000/0.083/1.000 | 0.000/0.000/1.000 | 505/– | 370/– | 4.26/– | 1.91/– |
| all | 8 | 16 | 0.000/0.000/1.000 | 0.000/0.000/1.000 | 748/– | 370/– | 7.36/– | 1.66/– |

Learned rules at `k = 8` (10 samples per operation on average; accuracy 0.887 over the active
operations, observed cap 0.433):

| family | d | k | acc | fwd solved 64/256/1024 | bwd solved 64/256/1024 | fwd nodes s/u | bwd nodes s/u | fwd ms s/u | bwd ms s/u |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | 8 | 0.887 | 0.017/0.183/0.433 | 0.433/0.433/0.433 | 346/443 | 47/31 | 2.83/3.11 | 0.15/0.10 |
| 2 | 8 | 8 | 0.887 | 0.017/0.183/0.433 | 0.200/0.433/0.433 | 346/443 | 72/61 | 2.89/3.18 | 0.22/0.18 |
| 4 | 8 | 8 | 0.887 | 0.017/0.183/0.433 | 0.000/0.433/0.433 | 346/443 | 185/102 | 3.17/3.51 | 0.72/0.34 |
| all | 8 | 8 | 0.887 | 0.017/0.183/0.433 | 0.000/0.000/0.433 | 346/443 | 370/158 | 2.84/3.39 | 1.43/0.60 |

## What it shows and what it does not

- **Additive generator.** Backward solves at the same limit with the same nodes for `k` = 0, 8 and
  16 at every goal size (one bit 46, two 73, four 184, all 370 nodes). Its CPU is flat because the
  pool is fixed (0.16-0.19 ms at 46 nodes, 1.59-1.91 ms at 370). Forward pays in nodes: 31, 505 and
  748 at 1024.
- **Goal size is backward's cost.** Ideal backward solves every task first at 64 for one chain bit,
  at 256 for two or four, and at 1024 for the whole chain, whatever the distractor count; its cost
  rises 46 -> 73 -> 184 -> 370. The limit at which forward solves every task is set by `k` (64 at `k=0`, 1024 at `k=8/16`)
  and its nodes do not depend on goal size.
- **Crossover.** Without distractors forward wins for two or more goal bits (31 nodes against
  73/184/370); one bit is the narrow exception where both solve at 64 (31 against 46). With 8 or 16
  distractors backward wins up to four bits at 256 (184 against 505/748 at 1024); all bits need 1024
  for both, and backward is cheaper there only with distractors (370 against 505/748). At `k=0`
  forward is cheaper even for the whole chain (31 against 370).
- **Learned rules.** Accuracy 0.887 and the observed cap is 0.433; the cap is measured, not derived
  from accuracy. The same order appears: backward reaches the cap at 64 (one bit), 256 (two/four),
  1024 (all); forward only at 1024. The model is family-aware and observation-only, so this is not an
  independent learner.
- **Not shown.** No mechanism, general intelligence, `test` or architecture ranking. One crafted
  family, depth 8, one practice size, `val` only, 30 worlds, 2 tasks per world and 3 seeds. The node
  limit is the only budget, plan length is not ranked, and the learned model is family-aware (one
  target, one condition) and observation-only. A rule whose condition contradicts the goal is
  rejected by the regression and covered by a unit test; another test pins the generator invariance.
  The test split is not run (no registered experiment).

## Next

Keep the exact rules, raise depth (8 to 12 or 16) and tasks, and test one goal bit at 64 nodes: if
it stays cheap, the threshold is planning order, not rule learning.
