# P2 screening: backward planning from a partial goal against forward planning

`val` screening for candidate selection, not an experiment entry and not citable; no number here is
a result. Run 2026-12-14 on branch `task/p2back`, `commit: local`, `dirty: yes`, image
`python:3.13.18-slim`, Python 3.13.18, about 30 s CPU. Command and seeds:
[manifest](../results/skill/p2-backward-val-manifest.txt). Raw JSON stays in the git-ignored
`lab/runs/`; no archive is committed.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_backward --split val --worlds 30 --tasks 2 --depths 4,8 \
  --distractors 0,8,16 --families chain,full --limits 64,256,1024 --practice 10 \
  --seeds 0,1,2 --commit local --dirty yes --image python:3.13.18-slim \
  --out lab/runs/p2-backward-val.json
```

## Design

A 16-bit world: a seeded chain of `depth` single-condition flip rules sets `depth` goal bits in a
forced order (rule `i` flips chain bit `i` when chain bit `i-1` already has its goal value; the first
rule reads a trigger bit). `0`, `8` or `16` distractor rules act on spare bits when their condition
holds, so they change the item but never a goal bit or a chain condition. The partial goal fixes the
last two chain bits; the `full` family fixes every bit. Bit roles and operation numbers come from the
world seed; practice pairs and task starts come from separate seeded streams. Known in advance: a
partial goal and single-condition rules favour backward regression (only the goal bits are
constrained and each precondition is one bit), while forward search is charged for every distractor.

The planners see only the start and a `Goal` (the constrained bits and their values), never the full
goal item or the depth; the full task stays with the evaluator and the verifier. Both count expanded
nodes and check the same limit at the same moment (before the pop): a forward node is a state, a
backward node is a set of bit conditions `(mask, values)`, not a state. Every returned plan is
applied in the real world. `ideal` uses the true rules (zero planning error) and `learned` uses one
observation-only rule model for both planners, trained on random `(item, operation)` practice with 10
samples per operation; the model is never told the bit roles, the goal bits or which operations are
distractors.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Does backward planning solve partial-goal chain tasks that forward search misses under the same node budget, and does the advantage disappear with a full goal? 30 worlds, 2 tasks, 2 depths, 3 distractor counts, 3 seeds and 3 limits stay within the screening budget and separate the planners. |
| 1 | Supports "on this family, with these rules and limits, backward/forward solved X/Y at cost C"; not a mechanism, general intelligence, `test` or an architecture ranking. |
| 2 | Shortcuts: goal bits, bit roles and distractor flags are never given to either planner; operation numbers are seeded; practice is random and drawn independently of the task paths. The full-goal family is the intervention that removes the partial-goal advantage. |
| 3 | Controls: forward vs backward on identical rules and tasks, ideal vs learned rules, distractor counts 0/8/16 (search pressure) and the `full` family (no advantage expected). |
| 4 | Limits 64/256/1024 are below the 2^16 state space. Ten samples per operation is below saturation: rule accuracy is reported, and a ceiling or floor there is inconclusive, not negative. |
| 5 | Same worlds, tasks, rules, practice pairs, models and node limits for both planners; only the search direction differs. CPU is the planning call only; verification is excluded. |
| 6 | Held out: 30 world instances and task starts drawn independently of practice; one crafted family and its full-goal variant. Only `val`; no `test`, no new family. |
| 7 | Per-seed rows are in the run JSON; the table reports medians. Solved and unsolved tasks are counted separately with their nodes and CPU. |
| 8 | Not applicable: no residents or episode resets. Cost is the planning time and nodes in these runs. |
| 9 | Next: if the partial-goal gap is small, raise the goal size or depth on the same family before any wider matrix. |

## Results on `val` (medians of 3 seeds; solved at 64/256/1024; nodes and ms at 1024)

`chain` is the partial goal, `full` the full-item goal. `nodes` and `ms` split solved/unsolved tasks;
`–` means no task in that group. Plans are verified in the real world. Rule accuracy of the learned
model is 0.88-0.91 over the cells.

| family | d | k | fwd solved 64/256/1024 | bwd solved 64/256/1024 | fwd nodes s/u | bwd nodes s/u | fwd ms s/u | bwd ms s/u |
|---|---|---|---|---|---|---|---|---|
| chain | 4 | 0 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 4/– | 10/– | 0.01/– | 0.02/– |
| chain | 4 | 8 | 0.933/1.000/1.000 | 1.000/1.000/1.000 | 36/– | 9/– | 0.23/– | 0.03/– |
| chain | 4 | 16 | 0.267/1.000/1.000 | 1.000/1.000/1.000 | 104/– | 9/– | 1.09/– | 0.03/– |
| chain | 8 | 0 | 1.000/1.000/1.000 | 0.333/1.000/1.000 | 30/– | 76/– | 0.14/– | 0.21/– |
| chain | 8 | 8 | 0.000/0.150/1.000 | 0.700/1.000/1.000 | 505/– | 68/– | 3.69/– | 0.22/– |
| chain | 8 | 16 | 0.000/0.000/1.000 | 0.367/1.000/1.000 | 779/– | 76/– | 8.08/– | 0.33/– |
| full | 4 | 0 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 4/– | 14/– | 0.02/– | 0.03/– |
| full | 4 | 8 | 0.933/1.000/1.000 | 0.300/1.000/1.000 | 36/– | 86/– | 0.27/– | 0.51/– |
| full | 4 | 16 | 0.267/1.000/1.000 | 0.033/0.617/1.000 | 104/– | 227/– | 1.08/– | 1.96/– |
| full | 8 | 0 | 1.000/1.000/1.000 | 0.000/1.000/1.000 | 30/– | 253/– | 0.14/– | 0.80/– |
| full | 8 | 8 | 0.000/0.150/1.000 | 0.000/0.000/0.000 | 505/– | –/1024 | 3.57/– | –/7.68 |
| full | 8 | 16 | 0.000/0.000/1.000 | 0.000/0.000/0.000 | 779/– | –/1024 | 8.58/– | –/11.45 |

Learned rules (10 samples per operation, rule accuracy 0.88-0.91):

| family | d | k | fwd solved 64/256/1024 | bwd solved 64/256/1024 | fwd nodes s/u | bwd nodes s/u | fwd ms s/u | bwd ms s/u |
|---|---|---|---|---|---|---|---|---|
| chain | 4 | 0 | 0.667/0.667/0.667 | 0.667/0.667/0.667 | 4/3 | 9/9 | 0.01/0.01 | 0.02/0.02 |
| chain | 4 | 8 | 0.567/0.633/0.633 | 0.633/0.633/0.633 | 29/228 | 9/10 | 0.18/1.35 | 0.02/0.02 |
| chain | 4 | 16 | 0.250/0.600/0.600 | 0.600/0.600/0.600 | 79/973 | 9/7 | 0.87/9.62 | 0.03/0.02 |
| chain | 8 | 0 | 0.267/0.267/0.267 | 0.000/0.267/0.267 | 31/23 | 70/66 | 0.14/0.12 | 0.19/0.17 |
| chain | 8 | 8 | 0.000/0.100/0.367 | 0.000/0.367/0.367 | 426/540 | 68/48 | 3.56/3.67 | 0.23/0.14 |
| chain | 8 | 16 | 0.000/0.017/0.367 | 0.000/0.367/0.367 | 659/628 | 71/77 | 7.78/6.77 | 0.26/0.30 |
| full | 4 | 0 | 0.667/0.667/0.667 | 0.667/0.667/0.667 | 4/3 | 14/8 | 0.02/0.01 | 0.03/0.02 |
| full | 4 | 8 | 0.567/0.633/0.633 | 0.233/0.633/0.633 | 29/228 | 77/333 | 0.20/1.54 | 0.38/1.57 |
| full | 4 | 16 | 0.250/0.600/0.600 | 0.033/0.517/0.600 | 79/973 | 176/1024 | 0.80/9.33 | 1.38/7.33 |
| full | 8 | 0 | 0.267/0.267/0.267 | 0.000/0.267/0.267 | 31/23 | 253/117 | 0.14/0.09 | 0.84/0.34 |
| full | 8 | 8 | 0.000/0.100/0.367 | 0.000/0.000/0.067 | 426/540 | 899/992 | 3.39/3.75 | 5.02/6.51 |
| full | 8 | 16 | 0.000/0.017/0.367 | 0.000/0.000/0.000 | 659/628 | –/1024 | 7.09/6.83 | –/10.22 |

## What it shows and what it does not

- **Partial goal, ideal rules.** Backward solves every chain cell at 64 nodes (depth 4) and 256
  nodes (depth 8), whatever the distractor count. With distractors forward needs 256 (depth 4, 16
  distractors) or 1024 nodes (depth 8) and its cost grows with their number (4 -> 104 nodes at depth 4,
  30 -> 779 at depth 8). At depth 8, 16 distractors backward solves 1.000 at 256 with 76 nodes against
  forward's 1.000 at 1024 with 779 nodes (about 24x act CPU). The distractor count is the variable
  that moves the boundary.
- **No distractors, ideal rules.** Forward wins: 4 and 30 nodes, and it solves at 64 where backward
  needs 256 at depth 8 (76 nodes; backward solves 0.333 at 64 there). The shortest plan is the chain,
  but rule 0 stays enabled by the trigger, so forward search also expands reset branches; backward
  pays for resolving the order of the goal bits.
- **Full goal, no advantage, but not a direction test.** With every bit a goal the backward planner
  has no advantage (depth 8 with 8 or 16 distractors: 0.000 at all limits; depth 4 with 16
  distractors: 1.000 only at 1024 with 227 nodes). This is **not** a clean "partial vs full" or
  direction comparison: the full goal changes two things at once. It adds the other chain bits (a
  larger goal, which alone raises the cost: 253 against 76 nodes at depth 8 without distractors) and
  it adds spare bits that the start already matches, which the regression can flip when distractor
  rules exist. The next test isolates goal size.
- **Learned rules.** Ten samples per operation give rule accuracy 0.88-0.91, below a ceiling and
  above a floor (learned depth-4 cells 0.600-0.667, depth-8 0.267-0.367 at the best limit). The
  learned rate is capped by missing chain rules (about 0.37 at depth 8), so the learned cells compare
  cost more than solved rate: at chain depth 8 with 8 distractors backward reaches the 0.367 cap at
  256 nodes, forward only at 1024. Missing distractor rules also remove branches from the forward
  search, so the learned forward is not a clean "noisier model" control.
- **Not shown.** No mechanism, general intelligence, `test` or architecture ranking. One crafted
  family, one goal size (two chain bits), one practice size, `val` only, three seeds, two tasks per
  world. Backward's depth-8 cost is condition-set branching; a different goal subset or more goal
  bits can move the boundary. The node limit is the only budget, plan length is not ranked, and the
  learned model is family-aware (one target, one condition) and observation-only. A rule whose
  condition contradicts the goal is rejected by the regression and covered by a unit test; a second
  test checks both plans' length against a true BFS at depths 4/8 and 0/16 distractors. The test
  split is not run (no registered experiment).

## Next

Keep the same world and vary only the goal size (one, two, four chain bits) at depth 8 with 8
distractors and ideal rules: the smallest test that locates where backward's goal-order cost
overtakes forward's distractor cost.
