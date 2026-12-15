# P3/U1 screening: plan fragments cut from own successful plans

`val` screening for candidate selection, not an experiment entry and not citable; no number here
is a result. Run 2026-12-14 on branch `task/p3u1`, `commit: local`, `dirty: yes`, image
`python:3.13.18-slim`, Python 3.13.18, about 12 s CPU. Command and seeds:
[manifest](../results/skill/u1-fragments-val-manifest.txt). Raw JSON stays in the git-ignored
`lab/runs/`; no archive is committed.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_fragments --split val --worlds 10 --tasks 4 --seeds 0,1,2 \
  --depths 2,4,8 --budget 10 --experience 256 --commit local --dirty yes \
  --image python:3.13.18-slim --out lab/runs/u1-fragments-val.json
```

## Design

World `lab.skill`: 8-bit items, 8 hidden rules, practice items are half of the items. Per world the
resident observes 256 single-operation practice pairs with the S1 feature model, then solves 16
seeded practice tasks (8 at verified depth 2, 8 at depth 3) whose start and goal are practice items.
`discover` reads only predictions, starts and goals and executes no world step; it cuts contiguous
sub-plans of length 2 and 3 from successful predicted plans and keeps those in at least 2 plans. It
reports `planned_steps` (sum of returned predicted plan lengths; failed plan calls add 0) and
`experienced_steps = 0`, and it reads no model memory. `evaluate` adds `practice_steps` (real practice
observations: 256 per learning agent and world, 0 for the oracle) and `experience_memory` (distinct
observed `(item, operation)` pairs supplied: practice plus test observations, 0 for the oracle),
separate from planned fragment memory (`memory_fragments`, `memory_ops`). Held-out tasks come from
`skill_tasks.tasks`: starts outside practice items, depths 2/4/8, 4 tasks per world and depth, 3
agent seeds. BFS may apply a primitive operation or a fragment as one transition and one node
(limit 10 per `act`); test limit is `2 * depth` and the resident keeps observing. Each result row also
reports `planned_steps` (sum of every plan length returned during the test, including plans on
unsolved tasks; no-plan calls add 0), `practice_steps`, `experienced_steps` (world actions executed
in the held-out test, including oracle actions) and `test_observations` (agent observations only,
0 for the oracle). Controls share practice observations, tasks and budget: `scratch`, `fragments`,
`random` (same count/lengths, uniform operations), `oracle` (true rules, evaluation only).
**B = 10 was fixed before the run** because scratch often fails at it.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | New knowledge: do own successful-plan fragments transfer to held-out tasks sharing the world/structure but not task pairs/goals at one node budget? Supports solved, nodes and plan-length comparison on this family; not a mechanism, general intelligence, `test` or architecture ranking. ~12 s CPU. |
| 2-3 | Agents see observations/predictions only; discovery is tested with a blind model and never reads rules/roles; test starts are outside practice items and task pairs are not discovery pairs; no decomposition, macros or intermediate goals are supplied. Controls: same model without fragments, random fragments of same count/lengths, true-rules oracle (ceiling only). |
| 4-6 | B = 10 fixed before the recorded run so scratch often fails (overall < 0.5); depth 2 is a ceiling, depth 8 a near-floor, depth 4 discriminating; only gaps >= 0.2 count. Same information, experience, action-set shape, test limit and tuning; only fragment contents differ. Held out: 10 `val` worlds, starts outside practice, new task pairs, 3 agent seeds; no `test`. |
| 7-9 | Per-(world, seed, agent, depth) rows in JSON; failures are budget/`2*depth` limits, not timeouts; 120 tasks per agent and depth. No residents or resets; practice has 256 real observations, discovery 16 tasks/world, planned vs experienced steps, plan vs experience memory and test observations reported separately. Next: a larger fragment library (more practice tasks, longer/less frequent fragments) at the same range if no separation. |

## Results on `val` (10 worlds, 3 seeds; 120 tasks per agent and depth; B = 10)

| agent | solved d2 / d4 / d8 (all) | nodes d2 / d4 / d8 | plan length d2 / d4 / d8 |
|---|---|---|---|
| scratch | 1.000 / 0.375 / 0.008 (0.461) | 3.7 / 62.7 / 159.6 | 2.00 / 2.87 / 2.00 |
| fragments | 1.000 / 0.467 / 0.025 (0.497) | 3.3 / 56.5 / 158.4 | 2.00 / 3.16 / 3.67 |
| random | 1.000 / 0.458 / 0.000 (0.486) | 3.5 / 55.0 / 160.0 | 2.00 / 3.34 / — |
| oracle | 1.000 / 0.475 / 0.000 (0.492) | 3.7 / 59.2 / 160.0 | 2.00 / 2.80 / — |

Plan length is the mean longest plan returned on solved tasks (— when none solved). Discovery:
160 practice tasks, 136 solved (85.0 %), 5.54 nodes and 0.121 ms per task, 328 planned steps
(predicted plan operations, not experiences), 196 candidates, 47 kept fragments over 10 worlds
(2-7 per world, mean 4.7; all length 2), plan memory 94 stored operations (mean 9.4 per world).
The planned/experienced and memory split changes only reporting fields and does not change any
recorded outcome number above; the recorded JSON predates the new counters and a rerun will add them.

## What it shows and what it does not

- **No fragment transfer effect at this budget.** At depth 4 fragments solve 46.7 %, scratch 37.5 %
  (9.2 points) and random 45.8 % (0.8 points from fragments); overall gaps are 3.6 and 1.1
  points. All are below 0.2, so the comparison is **inconclusive**, not positive; random fragments
  gain almost as much, consistent with any macro step widening search, not specific fragments.
- **Ceiling, floor and cost.** Depth 2 is 100 % for every agent (ceiling, inconclusive); depth 8
  is near zero (0.0-2.5 %) and the true-rules oracle solves 0/120 there, so the budget limits even
  the privileged planner (budget floor, not a negative result about fragments). Discovery is 16
  short tasks and 4.7 fragments (9.4 stored ops) per world; fragments/random lower depth-4 nodes
  slightly (56.5/55.0 vs 62.7) with slightly longer plans, a few seconds CPU overall.
- **Not shown.** No mechanism, general intelligence, `test` or architecture ranking; one family,
  budget and experience size, 10 worlds and 3 agent seeds; kept fragments are all length 2, so
  longer fragments were not exercised and failures are mostly budget hits during exploration.

## Research validity (after)

| # | Answer |
|---|---|
| 0-2 | Negative/inconclusive `val` signal: no gap reaches 0.2, so it does not support that own successful-plan fragments transfer beyond generic macros. Blind-model discovery, held-out starts and oracle-only true rules held; no leakage found. |
| 3-5 | Controls shared practice observations, tasks, action-set shape and budget; depth 2 is a ceiling and depth 8 a floor even for the oracle, leaving depth 4, where fragments vs scratch (9.2 points) and vs random (0.8) are below 0.2. |
| 6-8 | Only `val`, one family, per-world/seed rows in JSON, no resident; memory is small with discovery cost reported. Unresolved risk: 4.7 two-operation fragments per world may be too little coverage. |
| 9 | Smallest next test: keep B = 10 and depth 4, raise practice tasks and allow longer/less frequent fragments, comparing against the same random and scratch controls; below 0.2, record this direction negative for the family. |
