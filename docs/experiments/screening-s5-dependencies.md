# S5 screening: a shared resource makes the order of two skills matter

`val` screening for candidate selection, not citable; run 2026-12-13 on `task/s5dep`, `commit:
local`, `dirty: yes`, image `python:3.13.18-slim`, Python 3.13.18, 43 s CPU, peak RSS 34,864 /
34,988 KiB. Command and seeds: [manifest](../results/skill/s5-dependencies-val-manifest.txt). Raw
JSON stays in the git-ignored `lab/runs/`; no archive is committed.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim python -m lab.skill_eval \
  --split val --variant dependency --frozen yes --worlds 30 --tasks 4 --depths 3 --practice 16,32,48,64,96 \
  --agents random,table,model,oneshot,ideal,ideal_oneshot --seeds 0,1,2 --commit local --dirty yes \
  --image python:3.13.18-slim --out lab/runs/s5-dependency-val.json
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim python -m lab.skill_eval \
  --split val --variant dependency_free --frozen yes --worlds 30 --tasks 4 --depths 3 --practice 16,32,48,64,96 \
  --agents random,table,model,oneshot,ideal,ideal_oneshot --seeds 0,1,2 --commit local --dirty yes \
  --image python:3.13.18-slim --out lab/runs/s5-control-val.json
```

## Design

Two goal bits must end at 1 and the shared resource at 0. Both goal steps read the resource (`= 1`);
one seeded side is the consumer: its goal step enables a spend that flips the resource to 0 and
blocks the other goal step until a charge flips it back. Roles, the consumer side and the eight
operation indices come from the world seed; rules keep the S0 one-condition form, except the charge
self-flip (`resource 0 -> resource`). A task starts with the resource on, goals off and spare bits
free; the goal sets both goals and spends, so the shortest path is 3 and every shortest path sets
both goals before the spend. Completing the consumer first (step, spend) blocks the other step;
recovery (charge, other step, spend) costs two extra steps, so consumer-first depth is 5.
`dependency_free` draws its own tasks and practice from the same worlds and reads an always-1 sensor in the goal steps and the
spend: no shared resource, either order reaches the goal in 3. Practice is random experience filtered
so no item matches a start on the read bits; starts are outside practice and new in read bits, not
only spare bits (the S3 flaw). The agent sees only `(state, operation, result)` and the goal.

`model`/`oneshot` share `FeatureModelAgent`; `ideal`/`ideal_oneshot` are explicit oracles whose
`predict` is the true world, with the same BFS and without. `table` and `random` are baselines;
`greedy_true`, `fixed_ops` and a random walk are task checks. `history` is added by the evaluator but
its `condition != target` prior fails (the charge self-flip), so `normalized` is not a ranking. The
planner limit is `MAX_NODES = 256`. Frozen deep-copies per task and never observes; a separate
learning pass observes during the test. All agents of one family see the same
worlds, starts and pairs. The two families do not: task draws and the practice filter differ, and only
58 of the 120 start states are shared.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | When skills share a resource, is the failure learning rules or planning the order, and how many experiences fix it. 30 worlds, 3 seeds, 5 sizes cost 43 s. |
| 1 | Supports "here, with this model and practice, planning changes the frozen rate by X and one-step by Z at cost C"; not a mechanism, general intelligence, `test` or an architecture ranking. |
| 2 | Starts differ from practice in read bits and lie outside it; roles and operations are seeded; no task start is solved in practice; `ideal` is an oracle, not a learner. |
| 3 | Controls: ideal with and without planning (perfect rules, so any gap is action selection), table, random, `greedy_true`, `fixed_ops`, a random walk; `dependency_free` removes the coupling. |
| 4 | Practice 16-96, depth 3; the pilot showed the learned model below 1.0 at 16/32, so it discriminates; the ideal ceiling is expected and not used for ranking. |
| 5 | Within a family: same worlds, starts, pairs, action set, seeds and protocol; only action selection and the oracle's `predict` differ; observe, build and act are timed apart. |
| 6 | Held out: 30 worlds and starts outside practice; one crafted family, one depth, `val` only, no `test`. |
| 7 | Per-seed rows and totals in the JSON; tables report medians over 3 seeds with actions and unsolved shares; no timeouts. |
| 8 | Not applicable: no residents or episode resets; cost is practice plus in-task actions and CPU, not summed with other components. |
| 9 | Next: the hierarchy test below (a larger state space or a budget far below the reachable states); the current 8-bit BFS is exhaustive. |

## Results on `val` (median of 3 seeds; 120 tasks per seed)

Frozen is the deep-copied pass; `learn` observes during the test; `unsolved` and `exp` are that
pass's unsolved share and all experiences (30 x practice + in-task actions, per seed); `nodes` is the
model planner's mean expanded states per decision.

| family | practice | model frozen | model learn | model unsolved | model exp | one-step frozen | one-step learn | one-step exp | ideal | ideal one-step | table | random | nodes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dependent | 16 | 0.067 | 0.517 | 0.483 | 1049 | 0.117 | 0.392 | 1095 | 1.000 | 0.700 | 0.000 | 0.000 | 10.7 |
| dependent | 32 | 0.467 | 0.825 | 0.175 | 1413 | 0.383 | 0.692 | 1460 | 1.000 | 0.700 | 0.008 | 0.000 | 5.5 |
| dependent | 48 | 0.683 | 0.900 | 0.100 | 1845 | 0.458 | 0.683 | 1930 | 1.000 | 0.700 | 0.008 | 0.000 | 3.6 |
| dependent | 64 | 0.967 | 1.000 | 0.000 | 2282 | 0.633 | 0.725 | 2382 | 1.000 | 0.700 | 0.017 | 0.000 | 3.0 |
| dependent | 96 | 0.967 | 1.000 | 0.000 | 3241 | 0.700 | 0.750 | 3331 | 1.000 | 0.700 | 0.017 | 0.000 | 2.8 |
| control | 16 | 0.133 | 0.642 | 0.358 | 1010 | 0.358 | 0.792 | 973 | 1.000 | 1.000 | 0.008 | 0.000 | 11.2 |
| control | 32 | 0.517 | 0.833 | 0.167 | 1401 | 0.667 | 0.908 | 1389 | 1.000 | 1.000 | 0.025 | 0.000 | 8.2 |
| control | 48 | 0.767 | 0.933 | 0.067 | 1830 | 0.883 | 0.967 | 1822 | 1.000 | 1.000 | 0.050 | 0.000 | 3.9 |
| control | 64 | 0.917 | 0.983 | 0.017 | 2290 | 0.933 | 0.983 | 2290 | 1.000 | 1.000 | 0.067 | 0.000 | 3.2 |
| control | 96 | 1.000 | 1.000 | 0.000 | 3240 | 1.000 | 1.000 | 3241 | 1.000 | 1.000 | 0.067 | 0.000 | 3.0 |

Task checks: dependent `consumer_first_longer = 1.000`, consumer-first extra exactly 2 steps in all
120 tasks; control 0.000 and extra 0. `greedy_true` solves 0.700 dependent and 1.000 control,
`fixed_ops` 0.100 and 0.267, the random walk 0.042 and 0.058.

## What it shows and what it does not

- **The order trap is a planning cost, not a learning cost.** With ideal rules, planning solves 1.000
  everywhere; the ideal one-step solves 1.000 on the control but 0.700 on the dependent family.
- **Rule learning is a separate bottleneck.** The learned planner rises from 0.067 to 0.967 frozen as
  practice grows; the learned one-step rises from 0.117 to 0.700, equal at 96 to the ideal one-step.
  At 96 both one-step agents sit at the 0.700 ceiling, so this run no longer measures one-step model
  error; the gap from 0.700 to the learned
  planner's 0.967 is the order trap that search recovers, and the last 0.033 to 1.000 is the learned
  planner's own model error. At 16 practice the learned planner (0.067) is below the learned one-step
  (0.117): searching a wrong model can be worse than following it greedily.
- **The control removes the gap:** the learned one-step reaches 1.000 at 96 and the ideal one-step is
  1.000 everywhere on the control's own starts and goals, so family differences are not paired per task.
- **Cost:** the dependent model needs 1049 all experiences at 16 practice and 3241 at 96, while
  in-task actions (`exp` minus 30 x practice) fall from 569 to 361; one-step needs 451-615 against
  361-569. On the control they converge only at 64-96 (360-370; at 16 the model uses 530 actions
  against 493, at 48 390 against 382).
- **Saturation:** the ideal cells are 1.000 at every size and the model is 0.967/1.000 at 64 and 96,
  so 64-96 are a ceiling and 16-48 discriminate. The pilot (8 worlds, seed 0) did not show that at
  96 (0.875), so all five sizes ran; no further size was added.
- **Not shown:** one crafted family, one depth, three seeds, `val` only. The ideal one-step is a
  specific myopic selector with seeded ties, not "no planning" in general. The charge self-flip is
  outside the S0 convention, so conclusions do not transfer unchanged to the original world. The
  control changes three rule reads and uses different task draws and practice pairs: it compares two
  families, not one variable on paired tasks.

## Hierarchical planning

`MAX_NODES = 256` is the whole 8-bit state space, so the planner's BFS is exhaustive here: the node
means (2.8-11.2 per decision, about 9/14 per solved/unsolved task at 96) only say the plans are
short, not that the budget is slack. This screening does **not** decide the hierarchy question; that
needs a larger state space, or a node budget far below the number of reachable states, so that flat
search must fail or become expensive. No hierarchical planner is implemented.

## Next

The smallest discriminating hierarchy test: the same shared-resource family on 12-16 bits (4k-64k
reachable states) with the flat BFS budget far below that (e.g. 64 nodes per decision), comparing flat
search, a hierarchical planner that first picks the partial goal, and one-step. If flat search fails
while hierarchy succeeds, the need is shown; if both fail, the family needs a different decomposition.
