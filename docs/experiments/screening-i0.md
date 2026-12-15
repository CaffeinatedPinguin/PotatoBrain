# I0 screening: one stream, minimal mechanisms, first bottleneck

`val` screening, not citable. Run 2026-12-15, `commit: local (not published); dirty: yes`, image
`python:3.13.18-slim` (Python 3.13.18), 14 s wall time with other jobs in parallel (not citable
timing; earlier runs reported 13.7 s on an idle machine and 8.7 s process CPU under full-suite
load, so wall/CPU times are not directly comparable). Command and seeds:
[manifest](../results/skill/i0-val-manifest.txt); raw JSON (`lab/runs/i0-val.json`) stays in
git-ignored `lab/runs/`.

p81 (2026-12-15): a live plan/search is invalidated when an observation contradicts stored exact
knowledge or switches context (`invalidations` in rows and summary); the Thinker planning paths
(direct, resumed, new) share one per-tick node budget; and rows/summary report per-path CPU
mean/max and node counts (`cpu_{direct,resumed,new,needs}_us_*`, `nodes_*`, `nodes_max_per_tick`).
The `needs` bucket measured `PlanCache` refill planning per tick and was included in
`nodes_max_per_tick`, but in p81 only the Thinker paths were capped.

pbud (2026-12-15): the needs phase now spends from the same per-tick node budget `BUDGET` as the
Thinker paths. `lab/skill_needs.py` adds the optional `limit=PLAN_NODES` to `refill_plan` and
`limit=None` to `PlanCache.path`; refill planning and the Thinker now share one BFS loop in
`skill_thinking.Searcher` (refill states are `(item, left)` with a bit goal), so the node limit
and resuming use the same mechanism; with no limit the behaviour is unchanged. A limited call
keeps an unfinished search in `PlanCache.pending` and resumes it on a later call; if any recorded
prediction differs when it resumes, the stale partial tree and cache are discarded and the search
restarts from the root under the new knowledge. The selected need (for `fixed`, `turn`) is
planned first with the whole tick budget; when its search is deferred the item is kept and the
same pending search resumes on the next tick (no wasted budget, no starvation of the other need),
counted as `needs` `deferred` / summary `needs_deferred` and saved in `NeedsState.deferred`.
`nodes_max_per_tick` therefore stays at or below `BUDGET` including needs. A live plan also
stores the predicted transitions of its remaining steps (`Thinker.plan_predictions`); after
`observe`, a changed model prediction for any remaining step invalidates the plan and increments
the `predictions` cause. `invalidations` has a cause split (`invalidation_causes`:
`contradiction`, `context`, `predictions`) in rows and summary; an observation without a changed
plan prediction is not invalidated. A rerun of `val` after the shared-BFS and stale-deferral
changes left every outcome, accounting, node, deferral and invalidation number below unchanged
(CPU timings vary with parallel load and are not citable).

p114 (2026-12-15, r2): `Searcher` records predictions for item searches (`bit=None` too);
`verify(limit)` advances a bounded cursor and `changed()` checks all recorded predictions.
`verify_slice(budget)` alternates one checked prediction with free search ticks, so verification
is charged to the same per-tick node budget in `Thinker.decide` (`last_nodes`), `PlanCache.path`
(`cache.nodes` plus `verify_nodes`/`last_verify_nodes` and `last_verify_ns`) and in I0:
`nodes_verify` / `nodes_verify_max` / `cpu_verify_us_*` are reported and included in
`nodes_max_per_tick <= BUDGET=16` (for needs the verify nodes are already inside `nodes_needs`, so
`PathMeter` avoids double counting). Plan-prediction checks are deferred to the next tick when the
tick budget is full; I0 reserves one node on resumed searches for observation verification, and
an unfinished search invalidates on a changed checked prediction or conservatively when the
budget cannot check the whole tree. Pre-p114 saves default the new fields and resume identically.
A `val` rerun shows the same solved rates, needs alive, fresh/after and ceiling cells, while
verification spend moves some costs/counts: context B-after-B checkpoint .375 -> .250 (0.125 shift,
inconclusive), exp/task 5.75/5.00 -> 5.50/4.75, first drop 3.25/3.50 -> 3.50/3.50, memory log
130 -> 128.5 (observations 61 -> 60 overwrite), invalidation totals context 8 -> 9, overwrite
12 -> 13, `needs_deferred` totals 19/21 -> 48/126 (median still 0), `nodes_verify` medians
40.5/39.5/0/36 and `nodes_verify_max` 5/4.5/0/3.5 for context/overwrite/random/ceiling, and
`nodes_max_per_tick` still 16/16/1/16. Planning `resumed` medians are now 215/254 (context/
overwrite), `new` 196.5/182.5, `needs` 23.5/22.5. Accounting `predictions` now also counts
verification calls (context phases 0/854/0/1145.5/0/964/175.5, overwrite
0/854/0/1671.5/0/819.5/171). CPU timings differ with load and are not citable.

## Design

One agent and one tick stream without reset or phase/change labels: learn (32 practice pairs in A),
new depth-4 tasks (2), change A -> B (2 replaced rules) with the same 32 pairs in a new order plus
2 tasks, return B -> A with a third order plus 2 new tasks, then another problem kind: two
decaying needs on A (`NEEDS_TICKS=120`, `MAX_LEVEL=4`, `select_need("fixed", ...)`). The agent
composes `ContextAgent`/`ModelAgent` (learned feature model and exact memory), resumable `Thinker`
search (`resume`, one shared `BUDGET=16` nodes per tick across direct plan execution, resumed
search and a new search; waiting while the queue is live and exploring only when the model leaves
no plan; a knowledge contradiction or context switch invalidates a live plan/search and increments
`invalidations` under its cause, ignoring finished tasks and exhausted queues; a first observation
of a new pair is not a contradiction and keeps the plan only if no remaining plan prediction
changed; a changed model prediction for a remaining plan step invalidates with cause `predictions`)
and the fixed need rotation. The needs phase plans the selected need first with the same per-tick
`BUDGET`; an unfinished refill search stays in `PlanCache.pending` and the item is kept until the
same search finishes on a later tick (deferral counted as `deferred`/`needs_deferred`). Its
planning CPU and nodes per tick are measured in the `needs` path bucket and included in
`nodes_max_per_tick`, which stays at or below `BUDGET`. The agent owns one persistent RNG;
`start_task` takes no phase key, and fresh/after in `further` use the same seed. Tasks stop at
`TASK_ACTIONS=8` (2*depth) or `TASK_TICKS=16`. Checkpoints deep-copy the agent and check 4 held-out
tasks without learning; `further` gives fresh and after-life agents the same 96 new detour
experiences (`NEW_LEARN=96`, `NEW_TASKS=2`) and then 2 detour depth-4 tasks.

Variants share stream, tasks, ticks and budget: `i0_context`, `i0_overwrite`, `random` (uniform
floor), `ceiling` (true rules, evaluation only; same planner/rotation). Time wraps every tick;
checkpoints and further setup are excluded. Planning CPU mean/max and node totals/max are also
reported per path (`direct`, `resumed`, `new`, `needs`); `nodes_max_per_tick` includes every
planning tick (Thinker and needs) and the shared cap covers all four paths.
`first drop` is ticks from goal assignment to the
first action whose result strictly lowers true BFS distance to the goal (evaluator only), missing
charged `TASK_TICKS=16`; `solve ticks` is ticks to solution, unsolved also charged 16. 10 worlds x
3 seeds = 30 runs per variant; differences below 0.2 are inconclusive.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Value: do the simplest mechanisms compose in one stream, and what fails first? 120 runs, 14 s wall time with other jobs in parallel (not citable timing; prior runs 13.7 s idle / 8.7 s process CPU under load, not directly comparable); supports only "in this 10-world val stream variant X has these rates/costs", not a mechanism decision, ranking or `test`. |
| 2-3 | Agents see items, goals and `(item, op, result)` only; no phase, changed list or rule. Starts are outside practice; true distance is never an agent input. Controls: overwrite (same model/planner), random floor, marked ceiling, same fixed rotation. |
| 4-5 | Ceiling solves 1.0, random 0 on tasks and 0.025 needs alive, so the range is below ceiling. Same stream, tasks, seeds, action/tick limits and node budget; only memory policy differs between I0 variants; ceiling is not a competitor. |
| 6-9 | Held out: 10 `val` worlds, starts outside practice, held checkpoints, detour depth-4 family. Per-seed rows in JSON; fixed limits make failures explicit; no timeouts or resets. |

## Results on `val` (medians of 30 world-seed runs per variant; totals over all 30 rows)

Checkpoints on held-out tasks: A after learn; A before B; B after B; A right after B (retention);
A after return (recovery); A after needs. Invalidations are totals over all rows by cause
(`contradiction`/`context`/`predictions`) and `needs_deferred` is the total over all rows.

| variant | solved A1/B/A2 | exp/task | first drop | solve ticks | A learn / before B / B / A after B / return / needs | needs alive | fresh/after | CPU us mean/max | nodes max/tick | invalidation totals c/c/p (total) | needs_deferred total | contexts/obs/log |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i0_context | .500/.500/1.000 | 5.50 | 3.50 | 10.50 | .250/.750/.250/.250/.750/.750 | .508 | 1.000/1.000 | 148.0/3037.6 | 16 | 0/0/9 (9) | 48 | 2/69/128.5 |
| i0_overwrite | .500/.500/1.000 | 4.75 | 3.50 | 10.50 | .250/.750/.500/.500/.750/.750 | .508 | 1.000/0.000 | 153.2/3368.2 | 16 | 3/0/10 (13) | 126 | 1/60/0 |
| random | .000/.000/.000 | 8.00 | 3.75 | 16.00 | .000/.000/.000/.000/.000/.000 | .025 | - | 7.3/30.0 | 1 | 0/0/0 (0) | 0 | 0/0/0 |
| ceiling | 1.000/1.000/1.000 | 4.00 | 2.00 | 5.00 | 1.000/1.000/1.000/1.000/1.000/1.000 | .508 | - | 14.4/192.0 | 16 | 0/0/0 (0) | 9 | 0/0/0 |

Planning cost on `val` (medians; CPU us per path tick, nodes total per run):

| variant | direct | resumed | new | needs |
|---|---|---|---|---|
| i0_context | 15.7/34.1 (0) | 400.4/741.9 (215) | 1556.1/3017.1 (196.5) | 23.3/1322.2 (23.5) |
| i0_overwrite | 17.1/41.0 (0) | 483.9/747.7 (254) | 1752.7/3359.3 (182.5) | 20.8/1237.8 (22.5) |
| random | 0/0 (0) | 0/0 (0) | 0/0 (0) | 4.4/14.9 (37) |
| ceiling | 7.5/17.1 (0) | 80.2/133.9 (36) | 166.3/183.7 (89.5) | 4.4/119.0 (24) |

`nodes max/tick` is the median of each run's largest planning tick across all paths plus
prediction verification (reported separately as `nodes_verify` / `nodes_verify_max` and
`cpu_verify_us_mean` / `cpu_verify_us_max`); every row observed stays at or below `BUDGET=16`
(context/overwrite/ceiling medians 16, random 1; median `nodes_needs_max` 9/8/1/9; median
`nodes_verify` 40.5/39.5/0/36 and `nodes_verify_max` 5/4.5/0/3.5 for context/overwrite/random/
ceiling; verify CPU medians 88.0/93.5/0/4.3 us mean and 396.7/476.7/0/8.2 us max, not citable).
In the p81 run individual `needs` ticks could exceed 16 (largest observed 56); pbud caps every
path at 16 and p114 includes plan-prediction and needs-search verification in the same tick cap.

What changed in the prior pbud rerun versus the 2026-12-15 #81 run (labelled here as history):
all outcome cells were unchanged (solved A1/B/A2, checkpoints, needs alive, exp/task, first drop,
solve ticks, fresh/after, memory; differences 0 below the 0.2 threshold). Its CPU numbers were
135.5/2864.3 vs 128.9/2803.4 us context, 140.4/3203.7 vs 133.6/3115.5 overwrite, 6.4/20.5 vs
5.5/19.7 random, 11.0/120.8 vs 9.4/101.7 ceiling (not citable); needs nodes medians fell
(context 46->23.5, overwrite 37.5->22, random 62->37, ceiling 35.5->24) and `nodes max/tick` for
random fell 2->1. Invalidations by cause total over all rows were context 0/0/8, overwrite
3/0/9, random and ceiling 0 (3 contradiction + 0 context + 17 predictions), deferral totals
19/21/0/9 (49 events in 21/120 rows). The p114 rerun above keeps solved A1/B/A2, needs alive,
fresh/after and ceiling cells, changes context B-after-B .375->.250 and invalidation totals
context 8->9 / overwrite 12->13 (3 contradiction + 0 context + 19 predictions), and raises
deferral totals 19/21 -> 48/126 because verification is charged to the needs search budget;
median needs_deferred stays 0 and median needs alive stays .508.

### after merge (#134 + main/#114)

The `val` rerun from the manifest command after merging #134 with main (same 10 worlds, seeds
0-2, 4 variants) reproduces every stored outcome, accounting, node, deferral and invalidation
number above exactly: solved .500/.500/1.000, checks context .25/.75/.25/.25/.75/.75 and
overwrite .25/.75/.5/.5/.75/.75, needs alive .508, further 1.000/1.000 and 1.000/0.000, context
exp/task 5.50, first drop 3.50, solve ticks 10.50, overwrite 4.75/3.50/10.50, memory log
128.5/0 and observations 69/60, `needs_deferred` totals 48/126/0/9, invalidation totals
context 0/0/9 and overwrite 3/0/10, `nodes_verify` 40.5/39.5/0/36, `nodes_verify_max`
5/4.5/0/3.5, `nodes_max_per_tick` 16/16/1/16, accounting predictions
0/854/0/1145.5/0/964/175.5 (context) and 0/854/0/1671.5/0/819.5/171 (overwrite), and planning
node medians resumed 215/254, new 196.5/182.5, needs 23.5/22.5. Only CPU timings differ with
parallel load (context 146.6/2994.5 us mean/max, overwrite 152.4/3271.3, random 7.2/27.9,
ceiling 14.5/193.9) and are not citable; no budget assumption or result changed for this run.

## What it shows and what it does not

- **First bottleneck: the learned model on new tasks, before any rule change.** After only the 32
  learning pairs the A checkpoint is 0.250 (ceiling 1.000); on A1 tasks both I0 variants solve
  0.500 against 1.000, need 5.50/4.75 experiences per task against 4.00, first drop at 3.50/3.50
  ticks against 2.00, and solve in 10.50/10.50 penalized ticks against 5.00. A1 task experiences
  lift the checkpoint to 0.750; the gap is model coverage, not the 16-node cap (ceiling uses it).
  Mean CPU is 148.0/153.2 us per tick (overall, including needs and all planning paths), max
  3.0/3.4 ms (rare new-search tree builds): the 0.4 ms average budget is still met.
- **Retention is separate from recovery.** A knowledge falls from 0.750 before B to 0.250 (context)
  / 0.500 (overwrite) right after B before A2; that 0.25 gap is in the overwrite direction, so
  context does not retain A better. After A2 stream and tasks both recover to 0.750 and stay 0.750
  after needs. Current B after B is 0.250 vs 0.500 (0.25 gap, overwrite higher; above 0.2).
  A->A->A is W1. Context memory is 2 contexts, 69 exact results, log 128.5; overwrite 60 exact
  results.
- **Another family breaks overwriting after life.** After 96 new detour experiences fresh
  overwriting reaches 1.000, after-life overwriting stays 0.000; context reaches 1.000 both fresh
  and after life. Context fresh/after is a ceiling (inconclusive); overwrite contrast is a clear
  negative kept on record.
- **Invalidation is rare and counted.** In p81, `invalidations` was 0 for context, random and
  ceiling and 3 total across the 30 overwrite runs; p114 invalidates also on changed remaining
  plan predictions, unfinished-search prediction changes, or conservative budget exhaustion and
  splits causes: context 0/0/9 (9), overwrite 3/0/10 (13), random and ceiling 0, total 3/0/19
  (22). Only live plans/search count, and context-switch cause did not fire in these rows.
  Context B-after-B moved .375 -> .250 (0.125 < 0.2, inconclusive); other outcome cells are
  unchanged.
- **Another problem kind exposes the rotation, not the model.** Both I0 variants, ceiling and
  overwrite have needs alive 0.508 with `unknown=0.0` (random 0.025); fixed rotation caps the
  score even with true rules (N1 reported 0.499 on its task), so this phase says nothing about
  model quality. Needs deferral increased with charged verification (totals 48/126/0/9; median
  still 0) and did not move the median: .508 stayed .508; nodes_verify medians per tick are
  40.5/39.5/0/36 and nodes_max/tick remains <= 16.
- **Not shown:** one depth (4), one held-out family, 10 worlds, 3 model seeds, `val` only, no
  `test`; per-seed rows are in the JSON. The shared cap covers needs too, but needs deferral is
  exercised only where BUDGET=16 is binding (21/120 rows here); unit tests cover a binding
  budget of 1 and resumable continuation, while a smaller-budget `val` run (e.g. BUDGET=4) would
  exercise deferral more broadly and was not run. Whether deferral changes needs survival in
  other worlds/budgets is not established by this run.

## Accounting counters (I0-R)
`skill_i0` now reports per phase `lived` (environment transitions lived), `delivered` (observe
calls), `updates` (observed result added or changed in the active model), `predictions` (one work
counter: `model.predict` calls covering search nodes and needs plan cache) and `cpu_us`. The
2026-12-15 pbud run keeps the behaviour cells (solved .500/.500/1.000, checks
.25/.75/.375/.25/.75/.75 context and .25/.75/.5/.5/.75/.75 overwrite, further 1.000/1.000 and
1.000/0.000). Its summary medians per run, phase learn_A/A1/learn_B/B/learn_A2/A2/needs:
context lived 32/12/32/12/32/10.5/120, delivered same except needs 0, updates
32/12/30/12/1.5/10.5/0, predictions 0/833/0/1119.5/0/939/174.5, cpu_us
425/9245/444/10367/740/10072/3175; overwrite lived 32/12/32/9/32/8/120, delivered same except
needs 0, updates 32/12/4/8/4/8/0, predictions 0/833/0/1614/0/741/166, cpu_us
357/9165/362/13857/360/8895/3087. The 2026-12-15 p114 r2 rerun counts verification calls in
`predictions` and charges verification budget: context lived 32/12/32/12/32/11/120, delivered
same except needs 0, updates 32/12/30/12/1.5/11/0, predictions 0/854/0/1145.5/0/964/175.5;
overwrite lived 32/12/32/8.5/32/9/120, delivered same except needs 0, updates 32/12/4/7/4/9/0,
predictions 0/854/0/1671.5/0/819.5/171 (CPU timings not citable).
See [screening-i0r.md](screening-i0r.md).

## Research validity (after)
0-2 hold: no phase/change signal, phase key or rule reaches an agent; the only oracle is the
marked ceiling and evaluator-only distance. 3-5: overwrite, random and ceiling bound the
comparison; same stream, tasks, budget and limits; the 0.25 retention gap (overwrite higher) and
1.000 vs 0.000 further gap exceed 0.2, while context fresh/after (1.000/1.000), B after B
(0.125 gap) and needs (0.508 all) are ceiling/floor-inconclusive and not ranked. 6-8: `val`,
per-seed rows, memory and CPU reported apart; no resident or resets. p81 adds no oracle or phase
signal: invalidation reads only the model's observed knowledge/context, the shared node cap covers
the Thinker planning paths (direct, resumed, new), and invalidations plus per-path CPU/nodes
(including the measured `needs` bucket in `nodes_max_per_tick`) are reported per row and summary.
pbud adds no oracle either: the prediction check reads only the resident's own model predictions
for remaining plan transitions, invalidations are split by cause (totals 3/0/17 over rows), and
the shared per-tick cap covers needs planning with counted deferral (19/21/0/9 events, median 0)
without changing any outcome cell (differences 0 < 0.2). The deferred-search invalidation also
reads only the resident model's predictions, and the shared `Searcher` loop adds no oracle or
extra information; the rerun keeps the same outcome, node, deferral and invalidation numbers.
p114 adds no oracle either: unfinished item searches restart only on checked resident
predictions that changed (or conservatively when the remaining budget cannot verify the tree),
and all verification (remaining plan predictions, Thinker resume, deferred needs searches) is
charged to the same `nodes_max_per_tick <= BUDGET` cap and `nodes_verify`, with the bounded cursor
and deferral; val keeps solved rates, needs alive, fresh/after and ceiling, while context
B-after-B shifts .375->.250 (0.125 < 0.2 inconclusive), invalidation totals are 9/13 over 30 runs
(3 contradiction + 0 context + 19 predictions), deferral totals rise to 48/126 (median 0) and
`predictions` now counts verification calls. Existing save payloads from before p114 default the
new fields and resume identically (fixture test).
Limits: BUDGET=16 still leaves median needs_deferred 0 though totals rose; unit tests cover
budgets 1/2/4/16 (multi-tick resume, deeper-recorded-prediction change, deferred needs
verification, old-save defaults); a smaller-budget `val` run would probe deferral more broadly,
and cost/timing differences are not citable.
The after-merge rerun adds no oracle or phase signal either; it repeats the same deterministic
cells and budget numbers, with only non-citable CPU timing variation.
## Next
The smallest discriminating test: start from the first gap (A after learn 0.25, A1 0.5) with the
same model and budget, raising learning pairs in large jumps (32 -> 96) and depth (4 -> 8) until
both I0 variants drop, then test whether context still preserves retention and further learning
at that point; use an intermediate `NEW_LEARN` to separate context fresh vs after life.
