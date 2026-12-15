# I0 screening: one stream, minimal mechanisms, first bottleneck

`val` screening, not citable. Run 2026-12-15, commit `local`, `dirty: yes`, image
`python:3.13.18-slim` (Python 3.13.18), 13.7 s wall time on an idle machine. The 2026-12-14 run
reported 8.7 s process CPU under full-suite load; the measure and load differ, so the times are not
directly comparable. Command and seeds:
[manifest](../results/skill/i0-val-manifest.txt); raw JSON stays in git-ignored `lab/runs/`.

p81 rerun (2026-12-15): a live plan/search is invalidated when an observation contradicts stored
exact knowledge or switches context (`invalidations` in rows and summary); the Thinker planning
paths (direct, resumed, new) share one per-tick node budget; and rows/summary report per-path CPU
mean/max and node counts (`cpu_{direct,resumed,new,needs}_us_*`, `nodes_*`, `nodes_max_per_tick`).
The `needs` bucket measures the frozen N1 `PlanCache` refill planning per tick and is included in
`nodes_max_per_tick`; the shared cap is enforced only on the Thinker paths because
`lab/skill_needs.py` (outside p81 allowed files, frozen N1) exposes no node limit. Enforcement
would need `refill_plan(predict, item, bit, limit=PLAN_NODES)` and
`PlanCache.path(self, item, position, limit=None)` (or a resumable step/deferral) in
`lab/skill_needs.py`, with `lab/skill_i0.py` passing the remaining shared budget.

## Design

One agent and one tick stream without reset or phase/change labels: learn (32 practice pairs in A),
new depth-4 tasks (2), change A -> B (2 replaced rules) with the same 32 pairs in a new order plus
2 tasks, return B -> A with a third order plus 2 new tasks, then another problem kind: two
decaying needs on A (`NEEDS_TICKS=120`, `MAX_LEVEL=4`, `select_need("fixed", ...)`). The agent
composes `ContextAgent`/`ModelAgent` (learned feature model and exact memory), resumable `Thinker`
search (`resume`, one shared `BUDGET=16` nodes per tick across direct plan execution, resumed
search and a new search; waiting while the queue is live and exploring only when the model leaves
no plan; a knowledge contradiction or context switch invalidates a live plan/search and increments
`invalidations`, ignoring finished tasks and exhausted queues; a first observation of a new pair is
not a contradiction and keeps the plan) and the fixed need rotation. The needs phase keeps the
frozen N1 `PlanCache` (`PLAN_NODES` per refill plan); its planning CPU and nodes per tick are
measured in the `needs` path bucket and included in `nodes_max_per_tick`, but its cap enforcement
is blocked by the frozen `lab/skill_needs.py` signatures above. The agent owns one persistent RNG;
`start_task` takes no phase key, and fresh/after in `further` use the same seed. Tasks stop at
`TASK_ACTIONS=8` (2*depth) or `TASK_TICKS=16`. Checkpoints deep-copy the agent and check 4 held-out
tasks without learning; `further` gives fresh and after-life agents the same 96 new detour
experiences (`NEW_LEARN=96`, `NEW_TASKS=2`) and then 2 detour depth-4 tasks.

Variants share stream, tasks, ticks and budget: `i0_context`, `i0_overwrite`, `random` (uniform
floor), `ceiling` (true rules, evaluation only; same planner/rotation). Time wraps every tick;
checkpoints and further setup are excluded. Planning CPU mean/max and node totals/max are also
reported per path (`direct`, `resumed`, `new`, `needs`); `nodes_max_per_tick` includes every
planning tick (Thinker and needs), while the shared cap is enforced on the Thinker paths.
`first drop` is ticks from goal assignment to the
first action whose result strictly lowers true BFS distance to the goal (evaluator only), missing
charged `TASK_TICKS=16`; `solve ticks` is ticks to solution, unsolved also charged 16. 10 worlds x
3 seeds = 30 runs per variant; differences below 0.2 are inconclusive.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Value: do the simplest mechanisms compose in one stream, and what fails first? 120 runs, 13.7 s wall time on an idle machine (prior run 8.7 s process CPU under full-suite load; different measure/load, not directly comparable); supports only "in this 10-world val stream variant X has these rates/costs", not a mechanism decision, ranking or `test`. |
| 2-3 | Agents see items, goals and `(item, op, result)` only; no phase, changed list or rule. Starts are outside practice; true distance is never an agent input. Controls: overwrite (same model/planner), random floor, marked ceiling, same fixed rotation. |
| 4-5 | Ceiling solves 1.0, random 0 on tasks and 0.025 needs alive, so the range is below ceiling. Same stream, tasks, seeds, action/tick limits and node budget; only memory policy differs between I0 variants; ceiling is not a competitor. |
| 6-9 | Held out: 10 `val` worlds, starts outside practice, held checkpoints, detour depth-4 family. Per-seed rows in JSON; fixed limits make failures explicit; no timeouts or resets. |

## Results on `val` (medians of 30 world-seed runs per variant)

Checkpoints on held-out tasks: A after learn; A before B; B after B; A right after B (retention);
A after return (recovery); A after needs.

| variant | solved A1/B/A2 | exp/task | first drop | solve ticks | A learn / before B / B / A after B / return / needs | needs alive | fresh/after | CPU us mean/max | nodes max/tick | invalidations | contexts/obs/log |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i0_context | .500/.500/1.000 | 5.75 | 3.25 | 10.50 | .250/.750/.375/.250/.750/.750 | .508 | 1.000/1.000 | 128.9/2803.4 | 16 | 0 | 2/69/130 |
| i0_overwrite | .500/.500/1.000 | 5.00 | 3.50 | 10.25 | .250/.750/.500/.500/.750/.750 | .508 | 1.000/0.000 | 133.6/3115.5 | 16 | 3 total/30 runs | 1/61/0 |
| random | .000/.000/.000 | 8.00 | 3.75 | 16.00 | .000/.000/.000/.000/.000/.000 | .025 | - | 5.5/19.7 | 2 | 0 | 0/0/0 |
| ceiling | 1.000/1.000/1.000 | 4.00 | 2.00 | 5.00 | 1.000/1.000/1.000/1.000/1.000/1.000 | .508 | - | 9.4/101.7 | 16 | 0 | 0/0/0 |

Planning cost on `val` (medians; CPU us per path tick, nodes total per run):

| variant | direct | resumed | new | needs |
|---|---|---|---|---|
| i0_context | 62.9/351.7 (0) | 376.2/648.1 (229) | 1387.5/2800.7 (188.5) | 26.8/1737.3 (46) |
| i0_overwrite | 59.9/387.5 (0) | 436.0/642.3 (212) | 1647.7/3113.2 (174) | 23.4/1914.0 (37.5) |
| random | 0/0 (0) | 0/0 (0) | 0/0 (0) | 3.3/8.2 (62) |
| ceiling | 4.2/6.9 (0) | 35.0/64.9 (36) | 80.0/92.3 (89.5) | 4.3/83.6 (35.5) |

`nodes max/tick` is the median of each run's largest planning tick across all paths. Individual
`needs` ticks can exceed the 16-node Thinker cap (largest observed 56), confirming that needs cap
enforcement still needs the `lab/skill_needs.py` limit/deferral signature above.

## What it shows and what it does not

- **First bottleneck: the learned model on new tasks, before any rule change.** After only the 32
  learning pairs the A checkpoint is 0.250 (ceiling 1.000); on A1 tasks both I0 variants solve
  0.500 against 1.000, need 5.75/5.00 experiences per task against 4.00, first drop at 3.25/3.50
  ticks against 2.00, and solve in 10.50/10.25 penalized ticks against 5.00. A1 task experiences
  lift the checkpoint to 0.750; the gap is model coverage, not the 16-node cap (ceiling uses it).
  Mean CPU is 128.9/133.6 us per tick (overall, now including needs and all planning paths), max
  2.8/3.1 ms (rare new-search tree builds): the 0.4 ms average budget is still met.
- **Retention is separate from recovery.** A knowledge falls from 0.750 before B to 0.250 (context)
  / 0.500 (overwrite) right after B before A2; that 0.25 gap is in the overwrite direction, so
  context does not retain A better. After A2 stream and tasks both recover to 0.750 and stay 0.750
  after needs. Current B after B is 0.375 vs 0.500 (0.125 gap, inconclusive). A->A->A is W1.
  Context memory is 2 contexts, 69 exact results, log 130; overwrite 61 exact results.
- **Another family breaks overwriting after life.** After 96 new detour experiences fresh
  overwriting reaches 1.000, after-life overwriting stays 0.000; context reaches 1.000 both fresh
  and after life. Context fresh/after is a ceiling (inconclusive); overwrite contrast is a clear
  negative kept on record.
- **Invalidation is rare and counted.** `invalidations` is 0 for context, random and ceiling and 3
  total across the 30 overwrite runs; only live plans/search count, so most rule changes did not
  catch a running plan. The rerun reproduces the old solved/checkpoint cells, so the
  first-bottleneck and retention conclusions (and the <0.2 inconclusive rule) are unchanged.
- **Another problem kind exposes the rotation, not the model.** Both I0 variants and ceiling have
  needs alive 0.508 with `unknown=0.0` (random 0.025); fixed rotation caps the score even with true
  rules (N1 reported 0.499 on its task), so this phase says nothing about model quality.
- **Not shown:** one depth (4), one held-out family, 10 worlds, 3 model seeds, `val` only, no
  `test`; per-seed rows are in the JSON. The needs phase is frozen, and its shared cap remains
  unenforced until `lab/skill_needs.py` exposes the limit/deferral argument.

## Accounting counters (I0-R)
`skill_i0` now reports per phase `lived` (environment transitions lived), `delivered` (observe
calls), `updates` (observed result added or changed in the active model), `predictions` (one work
counter: `model.predict` calls covering search nodes and needs plan cache) and `cpu_us`. Behaviour
is unchanged: the 2026-12-15 I0-R rerun reproduces the behaviour cells (solved .500/.500/1.000,
checks .25/.75/.375/.25/.75/.75 context and .25/.75/.5/.5/.75/.75 overwrite, further 1.000/1.000 and
1.000/0.000). The 2026-12-15 rerun JSON (`lab/runs/i0r-val.json`) has no `accounting` field, so the
per-phase counter medians below remain from the 2026-12-14 I0 accounting run and need a separate I0
`val` run to refresh. Median per run over 30 rows, phase learn_A/A1/learn_B/B/learn_A2/A2/needs:
context lived 32/12/32/12/32/10.5/120, delivered same except needs 0, updates 32/12/30/12/1.5/10.5/0,
predictions 0/833/0/1119.5/0/939/330.5, cpu_us 174/5881/188/7125/337/6684/2435; overwrite updates
32/12/4/8/4/8/0, predictions 0/833/0/1614/0/741/270, needs lived 120 delivered 0 updates 0.
See [screening-i0r.md](screening-i0r.md).

## Research validity (after)
0-2 hold: no phase/change signal, phase key or rule reaches an agent; the only oracle is the
marked ceiling and evaluator-only distance. 3-5: overwrite, random and ceiling bound the
comparison; same stream, tasks, budget and limits; the 0.25 retention gap (overwrite higher) and
1.000 vs 0.000 further gap exceed 0.2, while context fresh/after (1.000/1.000), B after B
(0.125 gap) and needs (0.508 all) are ceiling/floor-inconclusive and not ranked. 6-8: `val`,
per-seed rows, memory and CPU reported apart; no resident or resets. p81 adds no oracle or phase
signal: invalidation reads only the model's observed knowledge/context, the shared node cap covers
the three Thinker planning paths (direct, resumed, new), and invalidations plus per-path CPU/nodes
(including the measured `needs` bucket in `nodes_max_per_tick`) are reported per row and summary.
The needs cap remains unenforced pending the `lab/skill_needs.py` limit/deferral signature above.
## Next
The smallest discriminating test: start from the first gap (A after learn 0.25, A1 0.5) with the
same model and budget, raising learning pairs in large jumps (32 -> 96) and depth (4 -> 8) until
both I0 variants drop, then test whether context still preserves retention and further learning
at that point; use an intermediate `NEW_LEARN` to separate context fresh vs after life.
