# S3 screening: composition of two forced chains

`val` screening for candidate selection, not citable; no number here is a result. Run 2026-12-13 on
branch `task/s3comp`, `commit: local`, `dirty: yes`, image `python:3.13.18-slim`, Python 3.13.18.
Command and seeds: [manifest](../results/skill/s3-composition-val-manifest.txt). Raw JSON stays in
the git-ignored `lab/runs/`; no archive is committed.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_eval --split val --variant composition --frozen yes --worlds 30 --tasks 4 \
  --depths 4,8 --practice 8,32,128,512 --agents random,greedy,table,model --seeds 0,1,2 \
  --commit local --dirty yes --image python:3.13.18-slim \
  --out lab/runs/s3-composition-val.json
```

## Design

Two independent depth-4 detour gadgets on disjoint bits (`composition_world`): each owns a detour,
two chain and a spare bit, so no operation reads or writes the other gadget. Each unique shortest
path is a forced chain with a Hamming-increasing step; two fit in 8 bits and 8 operations, so a
combined task is depth 8 and every shortest path uses all eight operations once. `composition_tasks`
emits depth-4 single-chain tasks (one gadget ready, the other at its goal) and depth-8 two-chain
tasks (both ready), with the same goal per (world, spare bits); this separates knowing one chain
from composing two. `composition_practice` starts with all operations on the two single-chain starts (practice 8 covers only the first), then the seeded
practice order, and removes the four states with both gadgets ready, so a two-chain task never
appears in practice. Frozen (`--frozen yes`) deep-copies the agent per task and never observes. The
planner limit is `MAX_NODES = 256` expanded states per `act`; cost is nodes and act CPU per task.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Can a frozen agent, after practice that shows each chain, solve a task needing both, and at what planning cost? Single-chain cells are the control; 30 worlds, 4 tasks, 2 depths, 4 practice sizes, 3 seeds keeps it under 20 min CPU. |
| 1 | Supports "on this variant, agents X solve Y frozen at practice Z, at cost C"; not a mechanism, general intelligence, `test`, or an architecture ranking. |
| 2 | Depth-8 starts are outside practice; a depth-4 start differs from a practised single-chain start only in the inert spare bits, so depth 4 is a seen-state control, not held out. Roles and operation indices are seeded. `greedy_true` should fail (each chain needs an away step); a depth-4 task cannot use the other chain because that gadget is at its goal. |
| 3 | Controls: random, learned greedy, table, model, plus task-check random walk, `greedy_true`, fixed ops. `history` is reported but its pairwise-target prior fails here (a detour bit is targeted twice), so `normalized` is not a ranking. |
| 4 | Practice 8/32/128/512 and depths 4/8; a ceiling at 512 or floor at 8 is inconclusive. Single-chain cells show whether each chain was learned before composition is asked. |
| 5 | Same observations, practice pairs, action set and planner budget. Priors differ (`table` none, `model` object features, `history` wrong family) and are reported separately. |
| 6 | Held out: depth-8 starts (depth 4 only in the inert spare bits) and world instances; one family. Only `val`; no `test`. |
| 7 | Per-seed rows in the run JSON; the table reports medians. No learning curves or timeouts; seeds are agent seeds. |
| 8 | Not applicable: no residents or episode resets. Cost is per act/observe and peak RSS. |
| 9 | Next: if single-chain is high and two-chain 0, raise depth/practice and cap cost; if single-chain is also low, practice is the limit, not composition. |

## Results on `val` (frozen median; 3 seeds)

Depth 4 is a one-chain task, depth 8 needs both chains. `learn` is the separate pass that observes during the test.

| practice | depth | model frozen | model learn | table | greedy | random | nodes/task solved | unsolved | ms/task solved | unsolved |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 4 | 0.026 | 0.039 | 0.000 | 0.000 | 0.000 | 38 | 63 | 1.3 | 1.9 |
| 32 | 4 | 0.221 | 0.610 | 0.000 | 0.000 | 0.000 | 30 | 137 | 2.5 | 5.7 |
| 128 | 4 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 27 | – | 4.7 | – |
| 512 | 4 | 1.000 | 1.000 | 0.000 | 0.026 | 0.000 | 27 | – | 14.0 | – |
| 8 | 8 | 0.000 | 0.092 | 0.000 | 0.000 | 0.000 | – | 128 | – | 3.1 |
| 32 | 8 | 0.008 | 0.792 | 0.000 | 0.000 | 0.000 | 112 | 373 | 5.7 | 12.3 |
| 128 | 8 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 178 | – | 9.1 | – |
| 512 | 8 | 1.000 | 1.000 | 0.008 | 0.025 | 0.000 | 178 | – | 18.5 | – |

`–` means no task in that outcome group. Depth 4 has 77 tasks, depth 8 has 120. The unit tests check that every
depth-8 shortest path uses all eight operations, every depth-4 path one chain's four, and that no test start is a
practice item. `history` (added by the runner) is 0.000 frozen in every cell. Fixed index order solves 6.7 % of depth-8 tasks; `greedy_true` and the random walk solve none.

## What it shows and what it does not

- Once single-chain tasks are solved frozen (1.000 at 128 practice), two-chain tasks are solved too (1.000): with
  per-operation rules and this planner, combining the chains costs search (about 180 nodes against 27) but no
  extra experience in the cells measured. The 128 and 512 cells are a ceiling and cannot rank anything.
- At 32 practice one chain is solved 0.221 and two chains 0.008 (seeds 0.083, 0.000, 0.008). This does not show a
  composition failure: with so few examples the rules are wrong or missing. The 256-node limit covers the whole
  8-bit state space, so it is not the cause. No perfect-rules control was run.
- Learning during the test lifts the 32-practice two-chain cell to 0.792, so frozen and online results must not be
  mixed.
- Ignore the CPU columns across practice sizes: the run predates the cost fix, so act CPU includes building
  the model trees on the first decision of every task. Node counts are not affected.
- No mechanism, other family or `test`. The active goal bits are fixed per world. 0.000 at 8
  practice is a floor. One crafted gadget used twice, with disjoint bits, so there is no interaction between the
  chains: transfer and shared objects are not tested.

## Next

Interaction between chains (a shared bit or object that one chain changes and the other needs), with practice below
saturation, so composition is tested where the order of the parts matters.
