# M1.5 meta-future screening: preparation for future demands and learned method transfer

`val` pilot, not citable; it draws no architecture or budget decision. Code:
`lab.skill_prospective` (`--protocol future`) and `lab.skill_meta` (`--protocol method`), tests
`lab/tests/test_skill_prospective.py` and `lab/tests/test_skill_meta.py`. Raw JSON stays outside
git; command and settings are in [the manifest](../results/skill/meta-future-val-manifest.txt).

## Design (before the run)

**Questions.** (1) Can a scenario make preparation before a future demand measurably valuable
(resource/information obtained earlier shortens the later problem), and does the resident choose
that preparation itself from predicted consequences and observed needs instead of a scripted
target? (2) Does a problem-solving *way* learned from experience on earlier families transfer to
qualitatively new families, separated from knowledge transfer and compared with fresh learning
and strong fixed heuristics?

**Why existing pilots missed this.** `screening-meta.md` selected among five supplied strategies
with a UCB prior and found no material transfer; `screening-prospective.md` precomputed plans in
the background while needs decayed continuously with level 4, so planning ahead did not change
actions on the item and all arms remained within 0.03 alive. This pilot changes both questions:
preparation now changes the item state before the deadline clock starts (leaving the need bit at
0, so only the return segment remains), and the method is a learned continuous scoring rule, not
a choice among supplied strategies.

**One mechanism for preparation (`lab.skill_prospective`).** Reusing the S0 world, `needs_task`,
`RefillPlanner`, `_decay_and_alive`, `_update`, `FeatureModelAgent` and the 96-pair practice
stream: each `(val world, seed)` has two observable need levels (10 and 5/6, order seeded). In
12 calm ticks the evaluator does not decay needs; the resident may move the item. The need with
the lower observable level is the predicted near future demand (observable from levels, not a
hidden target field). After calm, the urgent phase starts and both levels decay by one per tick;
the episode ends when that demanded need is refilled (bit 0->1) within its remaining level or
when its level reaches 0. `prepare` derives the target from predicted urgency (`argmin` level)
and uses its learned model to execute the `RefillPlanner` leave prefix (staging the bit at 0)
during calm; `random_prep` uses the same mechanism but a random target need; `none` idles during
calm and later solves the full leave-return plan; `current` is the strong existing N1 eager
`PlanCache` + `plan`/`greedy` policy operating during calm and urgent; `ceiling` is a marked
privileged control with true rules (SCM `env.apply`) and the same `RefillPlanner`, not a resident
and not used for decisions. `test`/`train` are refused.

**One mechanism for method transfer (`lab.skill_meta`).** Reusing the same train families
(`fixed`, `switch`, `noisy`; 16 episodes each) and held-out `val` families (`context`,
`context_change`; 24 episodes each), 12 worlds, seeds 0,1, 4 actions, 24 ticks. The learner is
`ParamStrategy`: per observation it scores each action with a logistic linear rule over four
features `(bias, full-history mean, EMA recent evidence alpha=0.5, untried flag)`. It picks the
best score (seeded tie-break) and updates the four weights by one log-loss gradient step
(`lr=0.05`, clipped to [-5, 5]) after every real reward; episode statistics reset each episode
while the learned weight vector persists across episodes. Initial weights are
`(-1, 2, 1, 1)`. `learn_method` trains only on `train` families and returns only the 4 weights
(32 bytes), no items, rules or consequence table. Arms: `fresh` (initial weights, 0 pre-life
experience, learns during val), `method` (train-learned weights, no consequence store, keeps
updating in val), `reset` (charges/records the train method experiences, updates, CPU and bytes
then discards the weights before val; same behaviour as fresh by construction and a consistency
/ accounting control), `knowledge` (train consequence store from `learn_knowledge`, initial
weights, no learned method weights; isolates memorized facts), `memory` (`count_greedy` strong
fixed explicit-memory heuristic), `recent` (`recent_greedy` strong fixed recent-window
heuristic), `random` fixed random strategy floor, and `oracle` true hidden action (`ceiling=True`).
`test` is refused by evaluation and CLI.

**Literature actually read.**
- MAML, Finn, Abbeel, Levine 2017, <https://arxiv.org/abs/1703.03400> (abstract): meta-learning
  trains a model on a variety of learning tasks so a new task can be solved with a small number
  of training samples/gradient steps; used as framing for a learned method prior, not as a
  gradient learner here.
- RL^2, Duan et al. 2016, <https://arxiv.org/abs/1611.02779> (abstract): a slow RL algorithm
  learns the weights of a fast RL procedure that receives observations, actions, rewards and
  termination and retains state across episodes of previously unseen MDPs; tested on bandits and
  finite MDPs. Here only a four-weight scoring rule is learned slowly on train families and
  applied to unseen val structures.
- Prospective memory, <https://en.wikipedia.org/wiki/Prospective_memory> (read 2026-12-15):
  "remembering to perform a planned action or recall a planned intention at some future point in
  time"; event-based versus time-based cues, and delayed-execute costs interrupted by delays.
  This motivates pre-staging a future need before its cue/deadline.
- Implementation intentions, <https://en.wikipedia.org/wiki/Implementation_intention> (read
  2026-12-15): Gollwitzer's if-then plans link a future cue/situation to a prepared response,
  reducing deliberation at the future point; used only as motivation for consequence-derived
  preparation, without scripted cues.

**Pre-registered criteria (before the run).** All differences below 0.2 are inconclusive; a
negative result is valid. For preparation, primary: `prepare` success within the deadline minus
`none` success >= 0.2 AND minus `random_prep` success >= 0.2; secondary: relative reduction of
median `urgent_ticks` among successes >= 0.25. `prep_material` requires both. Also report
`prepare - current`, `ceiling - prepare`, `ceiling - none`, per-variant staged share, costs.
For method transfer: same pre-fixed criterion as the meta pilot — paired per-world median
relative reduction in `experiences_to_threshold` >= 0.25 AND shorter in >= 0.75 worlds, or a
`return_all` difference >= 0.2, for `method` vs `fresh` and vs each strong heuristic (`memory`,
`recent`); `knowledge` vs `fresh`/`memory` separates knowledge transfer. Report separately
experiences, replays, updates, CPU and memory/state bytes, per-seed rows, marked ceiling and
refusals. Timings in the shared test container are not citable.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | New knowledge: whether pre-staging a future need before its deadline is chosen from observed levels and predicted consequences and gives a >= 0.2 measurable success/benefit over no/random preparation, and whether continuous method weights learned on 3 train families transfer to 2 unseen structure families beyond fresh/fixed-heuristic controls and separately from memorized consequences. Cost: two small val pilots (12x2 preparation runs per variant, 12x2x8 method runs) below a broad sweep. |
| 1 | Positive results would support only these synthetic scenarios at this scale; they would not show general intelligence, optimal planning, or general method transfer. Negative results refute only this mechanism. |
| 2 | No oracle in agents: `prepare` sees levels, item and its learned model, never world rules or future schedule; `ceiling` alone gets true rules and is marked. `none`, `random_prep`, `current` expose no-prep, wrong-target and incidental-preparation shortcuts; `fresh`, `memory`, `recent`, `random` expose method shortcuts; `knowledge` exposes fact leakage. |
| 3 | Strong controls: `none`, `random_prep` (same staging mechanism, random target), existing eager N1 `PlanCache` `current`, marked true-rule `ceiling`; for method: `fresh` (same learner, no train), `reset` (charged/discarded), `memory`/`recent` strong fixed heuristics, `random`, `knowledge` store-only, marked `oracle`. |
| 4 | Discrimination: preparation levels are set so the full leave-return path and the staged return path can differ around the deadline; if `ceiling` and arms stay within 0.2, report floor/saturation/inconclusive, not a rejection. Method families have non-saturated returns (oracle 1.0, heuristics below) and a pre-registered 0.6 threshold. |
| 5 | Fair comparison: same worlds, seeds, item/task, observation stream, practice model, action set, horizons and deadlines across arms; method arms share features/lr/init and differ only in pre-life payload; pre-life train experiences/updates/CPU/bytes are separated from val experiences/updates/replays; method weight updates and knowledge hits reported apart. |
| 6 | Generalization: method train families are fixed/switch/noisy and both val families are new structures; preparation uses held-out val worlds/seeds only. No `test`; no tuning on test. |
| 7 | Per-world/per-seed rows in JSON and per-seed means/medians plus paired spreads in this document; no timeouts dropped; seed 0/1 (and 0/1/2 for preparation) are model seeds, worlds are the sampling unit. |
| 8 | Lifelong cost: preparation is one calm+urgent life per world/seed with frozen model (no life updates/replays), reporting actions, nodes, plan-cell memory and CPU; method reports 32-byte weights, updates per life, knowledge store bytes, and frozen-heuristic equity. No claim about other components. |
| 9 | Next smallest test if inconclusive: raise deadline/path-gap difficulty on `val` for preparation (pre-register before rerun) or add a held-out family where full-history and recent heuristics conflict for method; stop a direction if the marked ceiling still does not separate by 0.2. |

## Results on `val` (run 2026-12-15/16)

Both pilots ran in `python:3.13.18-slim` (Python 3.13.18) inside the gate container on a dirty
worktree (commit metadata not reachable from the read-only worktree; recorded `dirty=yes`). Raw
JSON was generated in the container and not archived; the summaries below were printed from the
report objects (small inline script) and are reproducible with the manifest commands. Timings are
inside the shared test container and are **not citable**.

### Preparation pilot (`lab.skill_prospective --protocol future`)

Settings: 30 `val` worlds, seeds 0-2, practice 96, calm 12, urgent 24, max level 10 (levels 5/6
vs 10), frozen `FeatureModelAgent` (128/61440 exhaustive prediction mismatches; 0 executed
mismatches in these runs). 90 runs per variant; summary medians over per-seed means unless
noted. Raw report object sha256 `e9ad0855eaafdf814f475eb7aa33fe0ca5c2883f2426245425eedac3c342353f`
(184,055 bytes); `evaluate_future` CPU 1.86 s (non-citable).

| variant | success | staged | urgent_ticks | calm_actions | life_exp | prep_nodes | mem_max | cpu_us (non-citable) |
|---|---|---|---|---|---|---|---|---|
| none | 0.9667 (min 0, max 1) | 0.4667 | 2.033 | 0.0 | 2.0 | 0.0 | 2.03 | 179.4 |
| random_prep | 1.0000 (0-1) | 0.8333 | 1.467 | 0.8 | 2.3 | 1.67 | 1.73 | 206.5 |
| prepare | 1.0000 (1-1) | 1.0 | 1.2 | 0.867 | 2.033 | 2.4 | 1.6 | 177.4 |
| current | 1.0000 (1-1) | 0.5333 | 1.467 | 12.0 | 13.467 | 0.0 | 5.2 | 1303.7 |
| ceiling (marked) | 1.0000 (1-1) | 1.0 | 1.2 | 0.867 | 2.033 | 2.4 | N/A | 47.4 |

Per-seed rows (means over 30 worlds): `none` success .9667/.9667/.9667, staged
.4667/.6000/.4000, urgent ticks 2.133/2.033/2.000; `random_prep` success
1.0/.9667/1.0, staged .8333/.9000/.7667, urgent ticks 1.467/1.467/1.500; `prepare` success
1/1/1, staged 1/1/1, urgent ticks 1.200/1.267/1.133, calm .933/.767/.867; `current` success
1/1/1, staged .533/.567/.467, urgent ticks 1.467/1.433/1.533; `ceiling` success 1/1/1, staged
1/1/1, urgent ticks 1.200/1.267/1.133. Every non-ceiling row has `practice_experiences=96`,
`ceiling=0`; all rows have `replays=0`, `updates=0` (frozen model, no life learning).

Calibration: `prepare - none = +0.0333`, `prepare - random_prep = 0.0`,
`prepare - current = 0.0`, `ceiling - prepare = 0.0`, `ceiling - none = +0.0333`,
`current - none = +0.0333`; every success gap is < 0.2 (`inconclusive` all true). Successful
median `urgent_ticks`: none 2, random_prep 1, prepare 1, current 1, ceiling 1; latency relative
reduction none->prepare 0.50 (`latency_material=true`), but `success_material=false` so
`prep_material=false`. `prepare` did stage the predicted target bit (100 % staged) using model
consequences (`prep_nodes` 2.4 vs 0) and had lower action/CPU cost than `current` (13.5 vs 2.0
life actions), while `random_prep` also reached near ceiling and `none` survived because on
~47 % of runs the target bit already started at 0 and the full path usually fit the deadline.

### Method-transfer pilot (`lab.skill_meta --protocol method`)

Settings: train families fixed/switch/noisy 16 episodes each; val families context/context_change
24 episodes each, 12 worlds, seeds 0-1, 4 actions, 24 ticks; 384 rows. Raw report object sha256
`74988b55b76b82e52f35edb813f96957afcf398cb4a98ff60afe6ef9687813ad` (284,566 bytes);
`evaluate_method` CPU 5.02 s (non-citable). Training per seed: 48 episodes, 1,152 experiences,
1,152 updates, 32 weight bytes, `replays=0`, CPU 28,309/28,323 us (non-citable); learned weights
seed 0 `[-2.1126, 1.7834, 2.0918, 1.0443]`, seed 1 `[-2.2586, 1.7876, 2.1478, 0.9681]` (init
`[-1, 2, 1, 1]`); knowledge store 1,152 experiences/updates/facts, 64 bytes, CPU 8,660/8,618 us.

Summary (median over 12 worlds of seed-averaged values; `exp` = `experiences_to_threshold`):

| family | arm | return_all | return_last4 | exp | first_success | value/method updates | state bytes | cpu act us (non-citable) |
|---|---|---|---|---|---|---|---|---|
| context | fresh | 0.8724 | 0.8698 | 24 | 3.0 | 576/576 | 0 | 13,799.6 |
| context | method | 0.8724 | 0.8698 | 24 | 3.0 | 576/576 | 32 | 13,738.0 |
| context | reset | 0.8724 | 0.8698 | 24 | 3.0 | 576/576 | 0 | 13,752.1 |
| context | knowledge | 0.8707 | 0.8568 | 24 | 3.0 | 576/576 | 64 | 13,904.4 |
| context | memory | 0.7500 | 0.7500 | 24 | 2.5 | 576/0 | 0 | 3,605.4 |
| context | recent | 0.7500 | 0.7500 | 24 | 2.5 | 576/0 | 0 | 4,178.0 |
| context | random | 0.2530 | 0.2474 | 601 | 4.25 | 0/0 | 0 | 2,081.1 |
| context | oracle (marked) | 1.0000 | 1.0000 | 24 | 1.0 | 0/0 | 0 | 0 |
| context_change | fresh | 0.6406 | 0.6198 | 30 | 2.25 | 576/576 | 0 | 13,842.6 |
| context_change | method | 0.6619 | 0.6484 | 30 | 2.25 | 576/576 | 32 | 13,799.4 |
| context_change | reset | 0.6406 | 0.6198 | 30 | 2.25 | 576/576 | 0 | 13,780.0 |
| context_change | knowledge | 0.6910 | 0.6563 | 36 | 3.0 | 576/576 | 64 | 13,938.4 |
| context_change | memory | 0.4935 | 0.4688 | 108 | 2.25 | 576/0 | 0 | 3,646.6 |
| context_change | recent | 0.4983 | 0.4688 | 120 | 2.5 | 576/0 | 0 | 4,224.8 |
| context_change | random | 0.2465 | 0.2266 | 601 | 4.0 | 0/0 | 0 | 2,102.2 |
| context_change | oracle (marked) | 1.0000 | 1.0000 | 24 | 1.0 | 0/0 | 0 | 0 |

Per-seed rows for `context_change` (medians over 12 worlds; `fresh` and `reset` identical):
fresh seed 0/1 return .6345/.6363, last4 .6302/.6146, exp 36/24, first 2.0/2.5; method
.6571/.6554, last4 .6771/.6302, exp 24/24, first 2.0/2.5; reset same as fresh; knowledge
.6884/.6918, last4 .6667/.6458, exp 24/24, first 2.0/2.5, hits 284/284; memory .4983/.4878,
exp 96/108; recent .4974/.4974, exp 120/108; random .2509/.2491, exp 601/601; oracle 1/1.
`context` per-seed: fresh .8750/.8698, method .8750/.8698, reset same fresh, knowledge
.8724/.8707 (hits 286.5), memory/recent .75, random .253/.257, oracle 1. Rows: `experiences=576`
all, `replays=0` all, `pre_life_experiences/updates=1152/1152` for method/reset/knowledge,
`prior_bytes=32` method only, `state_bytes=32` method and `64` knowledge, fixed heuristics
`value_updates=576`, `method_updates=0`; `pre_life_cpu_us` median 28,315.8 us method,
8,638.9 us knowledge (non-citable).

Paired per-world (n=12) and pre-fixed criteria:
- `context`: `method` vs `fresh` relative exp reduction 0.0, shorter 0.0, return diff 0.0 ->
  not material. `method` vs `memory`/`recent` exp reduction 0.0 (both reach threshold in first
  episode), return diff +0.1224 in all worlds (range +.111 to +.139) -> below 0.2, not material
  by criterion. `knowledge` vs `fresh` return diff -0.0026, reduction 0.0 -> not material;
  `knowledge` vs `memory` return +0.1207, reduction 0.0 -> not material.
- `context_change`: `method` vs `fresh` relative exp reduction 0.0 (median), shorter in 0.333
  worlds, return diff +0.0247 (range +.0165 to +.0295) -> not material. `method` vs `memory`:
  relative reduction 0.725, shorter 0.833 worlds, return +0.1727 (<0.2 but criterion met by
  experience reduction) -> material; `method` vs `recent`: reduction 0.75, shorter 0.917,
  return +0.1654 -> material. `knowledge` vs `fresh`: reduction 0.0, shorter 0.333, return
  +0.0560 -> not material; `knowledge` vs `memory`: reduction 0.6625, shorter 0.833, return
  +0.1923 -> material. `method` vs `oracle`: oracle gap -0.3381, marked ceiling; oracle return
  1.0 on both families, `best_non_oracle` .6910, so not at ceiling.

## What it shows and what it does not

- **Preparation: inconclusive due ceiling, not a positive transfer claim.** `prepare` learned to
  stage the predicted urgent need (staged 1.0, calm prep_actions .867, model-derived leave
  prefix) and cut median urgent latency from 2 to 1 tick (-50 %), and it is far cheaper than the
  eager `current` control in life actions (2.03 vs 13.47) and CPU. But all arms sit near the
  success ceiling (0.967-1.0), every success gap is < 0.2, and `prep_material=false` by the
  pre-registered criterion. On ~47 % of worlds the target bit starts 0, and full paths usually
  fit the deadline, so the pilot does not establish a measurable success/failure benefit; it
  only shows that the mechanism chooses and executes preparation from predicted consequences and
  observed levels, and that a harder deadline/path gap is needed. This is a clean
  floor/ceiling-limited negative/inconclusive result, not over-interpreted.
- **Method: online learned scoring beats fixed heuristics, but pre-life method transfer is not
  material.** On `context_change`, all Param arms (fresh/method/reset/knowledge) outperform the
  fixed `memory`/`recent` heuristics materially (e.g., fresh return .641 vs memory .493 and
  recent .498; experienced method .662), showing the learned scoring method works in-life. However
  `method` vs `fresh` is not material on either family (return +0.0 / +0.0247; relative exp
  reduction 0.0), so the train-learned 32-byte weights do not provide a material pre-life
  advantage beyond learning the same weights from scratch during val. `reset` is behaviorally
  identical to `fresh` (accounting control). Knowledge transfer is separated and also not
  material vs `fresh` (+0.056 return on `context_change`, -0.003 on `context`), while the stale
  train store has real observation hits (~284-286 per row) and beats only the weaker fixed
  `memory` control on `context_change` (material by experience reduction, return +0.192 still
  below 0.2). Oracle is 1.0 and marked; all non-oracle arms are well below it, so the task is
  not saturated at ceiling, though the 0.6 threshold is easy (all learned arms reach it).
- **Not shown:** general intelligence, general method transfer, optimal preparation, other
  task families, longer lives, or any architecture choice. Negative/inconclusive results here
  refute only these smallest scenarios at this scale. Timings are non-citable. The worktree was
  dirty and commit metadata was not reachable, so this screening is not final proof under the
  owner rule (commit + clean worktree rerun needed for citability).

## Research validity (after)

0-2 hold: both pilots use `val` only; agents see observations/levels/model predictions only,
the only true-rule control is the marked `ceiling`/`oracle`; no test split was used and the CLI
refuses it. 3-5: strong controls (`none`, `random_prep`, eager `PlanCache` `current`, exact
ceiling-like true-rule ceiling; `fresh`, `reset`, fixed `memory`/`recent`, `random`, `knowledge`,
`oracle`) share worlds, seeds, streams, actions and horizons; pre-life experiences/updates/CPU/
bytes are separated from val experiences/updates/replays and reported per row/per seed; memory
units are explicit (`plan_cells` vs `not_applicable`) and timings non-citable. 6-7: method train
families are fixed/switch/noisy and both val families are new; preparation uses held-out val
worlds 0-29 and seeds 0-2; per-world/per-seed rows are in the reports and summarized above; no
timeouts or dropped rows. 8-9: persistent method state is 32 bytes (multiplied by no other
state), preparation uses one life per world/seed with frozen model and no replays/updates; next
smallest test for preparation is a pre-registered tighter deadline/path gap (or lower starting
levels/longer leave-return paths) where `ceiling - none` separates by >= 0.2 without ceiling
saturation; for method, a held-out family where full-history vs recent conflict harder and a
longer budget before fresh converges, or stop this tiny scoring rule if still no material prior
gain.
