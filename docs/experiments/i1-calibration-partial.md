# CAL7 partial-credit task family and detour6 all-or-nothing diagnosis

New experiment document for the I1 continuation. It keeps existing protocols, thresholds,
commands and results in [i1-protocol.md](i1-protocol.md), [i1-continuation.md](i1-continuation.md),
[i1-integration.md](i1-integration.md), [i1-calibration.md](i1-calibration.md) and
[i1-nt2.md](i1-nt2.md) unchanged. Only `train` (calibration) and `val` (verification) are used;
`test` is refused by API and CLI. The new module is `lab/i1_calibration_partial.py`; it changes
neither `lab/i1_calibration.py` nor `lab/i1_life.py`, `lab/skill_i0.py` or any existing result.
The existing calibrated level `detour6` is kept unchanged as the regression/reference control.

## Question and relation to existing experiments

Question: why is the calibrated `detour6` stage-6 result all-or-nothing per world-seed (fresh
solves 0/4 or 4/4 tasks), and can one additional task family built from existing generators give
partial solutions per world-seed through independent critical points, verified by a
train-calibrated, frozen `val` check with a marked oracle ceiling and the current resident as
strong control?

Relation to existing work: `lab/i1_calibration.py` (CAL6, [i1-calibration.md](i1-calibration.md))
selects `detour6` on train and verifies fresh 0.467 on val; its rows are all-or-nothing per
world-seed (train 64/96, val 28/60, each row 0/4 or 4/4). `lab/i1_nt2.py` (NT2,
[i1-nt2.md](i1-nt2.md)) reproduces the same pattern on `detour6` and diagnoses negative transfer
of an experienced life. `lab/skill.py` (`detour_world`, `composition_world`) and
`lab/skill_tasks.py` (`detour_tasks`, `composition_tasks`, `composition_practice_items`) already
provide forced-chain detour gadgets; S3 ([screening-s3-composition.md](screening-s3-composition.md))
tested one-chain vs two-chain composition with delivered practice, not self-acquired fresh
residents or within-world partial credit. `lab/skill_i0.py`/`lab/i1_life.py` hold the existing
resident, SelfAcquirer, frozen evaluation, counters, oracle and memory helpers reused here.
Existing memory/planning/SF screens are not repeated; this is a task-family/diagnostic question
about independent critical points and partial outcomes.

### Sources actually read (2026-12-17)

- Harutyunyan, Dabney, Mesnard, Azar, Piot, Heess, van Hasselt, Wayne, Singh, Precup, Munos,
  "Hindsight Credit Assignment", [arXiv:1912.02503](https://arxiv.org/abs/1912.02503) abstract
  (full paper not read). Quoted: "We consider the problem of efficient credit assignment in
  reinforcement learning. In order to efficiently and meaningfully utilize new data, we propose
  to explicitly assign credit to past decisions based on the likelihood of them having led to the
  observed outcome." This motivates diagnosing which transitions/tasks a resident actually
  mastered instead of reading only an all-or-nothing aggregate; it is not claimed as a tested
  mechanism here.
- Local [research-validity.md](research-validity.md) checklist (read this round): a saturated or
  floor task cannot compare architectures and per-seed/per-world outcomes, uncertainty and
  controls must be reported separately.
- No other external source was read; other literature is not cited.

## Diagnosis of detour6 all-or-nothing (existing data and code)

Existing published data already show the pattern: in CAL6 train `detour6` solved 64/96 tasks
(24 world-seed rows, fresh per-seed 28/32, 24/32, 12/32) and val 28/60 (15 rows: 7 rows 4/4 and
8 rows 0/4, raw rows in [i1-calibration-manifest.txt](../results/i1-calibration-manifest.txt));
NT2 r1 fresh val table has only 0.000/1.000 rows and pooled 24/60. The structural cause is in
`lab/skill.py:detour_world` and `lab/skill_tasks.py:detour_tasks` plus
`lab/i1_calibration.py:tasks_for_level`: one `detour6` world has one seeded forced chain of six
operations (`detour_ops`, roles from `detour_roles`), and every task is generated from pattern
states with the same detour/fixed/chain bits (`start_bit=0`, `fixed=0`, chain bits 0); tasks
differ only in the inert free bits. Consequently all four tasks in a world require the same six
chain rules/transitions (one single critical set), and the frozen planner needs the whole chain
learned: if any required transition is missing/wrong no task is solved, if the whole chain is
known all four are solved. CAL7's `diagnose_detour6` measures this directly per world-seed:
shared path operation set, shared fired-rule set, per-task outcomes, all-or-nothing flag,
pairwise task agreement and per-path knowledge (`active_ok`, missing, wrong) on the existing
tasks, without changing detour6.

## New partial family and simple interface

One simplest mechanism, reusing existing code only: the two independent depth-4 gadgets of
`lab/skill.py:composition_world` on disjoint bits and ops. Both gadgets start in the existing
`_spare_items` ready state, which `composition_practice_items` already excludes from practice.
Each task asks for one gadget's existing depth-4 forced chain to its goal (`COMPOSITION_GOAL`),
leaving the other gadget ready; the two gadgets share no bit or operation, so their critical
transitions are independent. `_all_partial_tasks` enumerates the eight verified tasks (four per
gadget, two spare-bit variants each) with the existing `shortest_path`, `chain_bounds` and
`all_shortest_paths_detour` checks; `tasks_for_level(split, index, count)` returns the balanced
prefix alternating gadget 0 and gadget 1 (count 4 = two tasks per gadget). This is the
`partial` family; parameters `depth=4`, `gadgets=2`, `tasks_per_gadget=2`, `NEW_TASKS=4`,
`NEW_LEARN=64`, default components are fixed and frozen.

Simple interface for NT3/RET1: `task_world(split, index)` returns the existing
`composition_world`; `tasks_for_level(split, index, count=NEW_TASKS)` returns the balanced
partial task list; `task_gadget(task, split, index)` names the required independent gadget (an
evaluator diagnostic, not given to agents); `evaluate`/`calibrate`/`verify`/`diagnose_detour6`
and the CLI `python -m lab.i1_calibration_partial --mode ...` expose the protocol. No oracle or
privileged state reaches the resident.

Controls and budgets: the strong control is the current default fresh resident
`i1_life.Resident("resident", env, seed, DEFAULT_COMPONENTS)` given `NEW_LEARN=64` self-chosen
observations by the existing `_self_acquire`/`SelfAcquirer`, then frozen evaluation via the
existing per-task `_play_task` loop (same `TASK_ACTIONS`/`TASK_TICKS`/node budget as CAL6).
`scratch` is the same fresh transition with zero new experiences (floor); the marked
evaluation-only `I0Agent(TrueRules(env), seed)` is the oracle ceiling; `detour6` through
`lab.i1_calibration` is the unchanged reference/regression control for the diagnosis.
`test` is refused by every function and CLI mode.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: (a) confirms the structural cause of the detour6 0/1 world-seed pattern from code plus per-task diagnostic, and (b) tests one small family with independent critical points for genuine partial per world-seed; low compute (8 train and 5 val worlds x 3 seeds), decides whether NT3/RET1 can use a partial slice instead of all-or-nothing detour6. |
| 1 | Claim: only this controlled 8-bit composition/partial family with the existing default fresh resident, 64 self-chosen observations, 4 frozen tasks and train/val splits; detour6 diagnosis is an evaluator analysis of existing tasks; no `test`, no general-intelligence or architecture claim. |
| 2 | Shortcuts/leakage: agents see observations, state and task goal only; no gadget label, world rules, oracle or diagnostic reaches the resident; `task_gadget` is evaluator-only; partial starts are existing composition starts outside composition practice; oracle/scratch expose reachability and trivial solving; `test` refused by API/CLI; no selection or tuning on `val`. |
| 3 | Controls: current default resident as strong fresh control, zero-experience `scratch` floor, marked `TrueRules` oracle ceiling, unchanged detour6 as all-or-nothing reference/regression; tests execute real tasks and check independent gadget operation sets, forced chains, per-task outcomes, shared detour6 rules/outcomes, actual counters/memory, criterion and `test` refusal. |
| 4 | Discriminating difficulty: detour6 is structurally all-or-nothing; the new family is accepted only when fresh is intermediate per world-seed (strictly inside 0.2-0.8) often enough and within-world task spread is non-zero; floor/ceiling rows are reported separately, not hidden; differences <0.2 are inconclusive. |
| 5 | Fair comparison: same worlds/seeds/task count/64-experience budget/action-tick-node limits/default components for all rows; experiences, own/delivered, updates, predictions, replays, CPU, model state bytes and memory reported apart; shared-host timings are not citable. |
| 6 | Generalization: train worlds/seeds for calibration and separate val worlds for verification; world rules and roles are seeded and unseen in both; `test` never used; family reuses composition world, not a new hidden world. |
| 7 | Outcomes/uncertainty: per-world/seed raw rows in JSON and rendered tables, per-task outcome lists and per-gadget labels, pooled rate with Wilson interval over tasks (world-correlated, descriptive), per-seed/per-world ranges; small 8/5-world pilot and practical 0.2 threshold kept apart from statistical uncertainty. |
| 8 | Lifelong/cost: one fresh transition resident per world-seed with 64 uninterrupted self-acquired observations, no episode reset inside acquisition; counters and model state bytes separate; oracle only evaluation; no privileged component in the resident. |
| 9 | Next smallest test: if the train criterion passes, freeze and verify on val; if both pass, expose `partial` through the documented interface for the next cumulative-learning integration. If either fails or is uncertain, keep the negative result and inspect per-gadget acquisition/knowledge coverage before changing the family; no broad tuning. |

## Registered decisions before running (what changes the verdict)

Criteria are fixed here before the pilot runs and are not changed after seeing its results:

- **Train calibration criterion**: the `partial` family is *complete* when every evaluated
  train world (8 worlds x seeds 0,1,2) returns `NEW_TASKS=4` tasks, all tasks are reachable and
  the marked oracle solved rate is 1.0. It is *calibrated* when, in addition, at least 25% of
  the 24 world-seed rows have fresh solved rate strictly inside (0.2, 0.8), and the mean
  within-world-seed task standard deviation over rows is at least 0.10. The fixed family
  parameters above are frozen regardless of outcome.
- **Val verification**: `partial` is verified on val (5 worlds x seeds 0,1,2) with the same
  complete/reachable/oracle criterion and the same intermediate-fraction and mean-std
  thresholds. A train pass and val fail is recorded as a negative transfer/screening result, not
  a reason to re-tune on val. A negative result is valid.
- **Diagnosis criterion (detour6)**: detour6 is all-or-nothing if every evaluated train/val row
  has identical task outcomes (all-or-nothing fraction 1.0, pairwise agreement 1.0) and all
  tasks in a world share the same required operation set and fired-rule set. Any row with
  non-identical task outcomes or shared sets false is reported, not hidden.
- **Controls/validity**: oracle is a marked ceiling (not an agent); scratch is a floor; if
  oracle < 1.0 or a task is unreachable, the level cannot be called calibrated. `test` is
  refused; no existing result/threshold changes; shared-host CPU timings are not citable;
  differences < 0.2 are inconclusive.
- **Decisions changed by outcomes**: if train+val pass, NT3/RET1 may use the frozen `partial`
  slice as a calibrated family that permits within-world partial scores and the detour6
  all-or-nothing cause is confirmed structurally; if train passes but val fails, the family is
  unstable across worlds and is not handed to NT3/RET1 as calibrated; if train fails, the
  independent-gadget design is insufficient and the next step is a written per-gadget
  knowledge/acquisition diagnosis, not a parameter sweep or a new mechanism; detour6 remains
  the unchanged regression/reference level in every case.

## Results on `train` and `val`

Run on 2026-12-17 in the gate `python:3.13.18-slim` container (Python 3.13.18), base commit
`c257bfa70aeebd5870f927e9b126a37aac39df5f` with `dirty: yes` (worktree changes are the files in
this task); the exact command/settings and run note are in
[i1-calibration-partial-manifest.txt](../results/i1-calibration-partial-manifest.txt). Results
below were rendered from the JSON report by `lab.i1_calibration_partial.render_report` (raw JSON
is git-ignored and not committed). Only `train` and `val` were used; `test` is refused. CPU is
measured on a shared host and is **not citable**.

### Answers to the task questions

1. **Cause of detour6 all-or-nothing (diagnosis).** Structural: all four `detour6` tasks of a
   world are generated from pattern states differing only in inert free bits; every task
   requires the same six chain operations and the same six fired rules (`shared_path_ops` and
   `shared_rule_set` are true on 24/24 train and 15/15 val diagnostic rows). The diagnostic
   reproduces the existing CAL6 rates exactly (train 64/96 = 0.667, val 28/60 = 0.467), with
   `all_or_nothing_fraction = 1.0` and mean pairwise task agreement `1.0` on both splits. In
   every success row the frozen path snapshot knows all path transitions; in 6/8 train and 8/8
   val failure rows it has wrong predictions on the shortest path (wrong 1 or 3). Two train
   failure rows (world 5, seeds 0 and 1) have a fully known shortest path in the snapshot yet
   solve 0/4 in frozen play, so missing/wrong chain knowledge explains most but not all detour6
   failures (planner/budget or another cause in those 2 rows is unresolved).
2. **Additional partial task family.** `partial` (two independent depth-4 composition gadgets,
   both ready at the existing `_spare_items` starts outside composition practice; each task
   requires only one gadget's four forced ops; balanced prefix alternating gadget 0/1, four
   tasks = two per gadget) allows partial per world-seed outcomes. Observed fresh outcomes
   include 0/4, 2/4, 3/4 and 4/4 (train partial rows 17/24; val 11/15); the independent gadgets
   are solver-visible only through the different required operation sets, never as a label to
   the agent.
3. **Train calibration, freeze, val.** The registered criterion passed on train and on val; the
   fixed family parameters (`depth=4`, two gadgets, two tasks per gadget, `NEW_TASKS=4`,
   `NEW_LEARN=64`, components `context`+`voi`) were not changed after seeing any split.
4. **Oracle ceiling.** Marked evaluation-only `I0Agent(TrueRules)` solves 1.0 on every train and
   val task in the partial family; all tasks are reachable; `scratch` solves 0.000 everywhere;
   no oracle/privileged state is inside the resident.
5. **Interface for NT3/RET1.** `task_world(split, index)` and
   `tasks_for_level(split, index, count=NEW_TASKS)` return the frozen partial world/tasks;
   `task_gadget` is evaluator-only; `evaluate`/`calibrate`/`verify`/`diagnose_detour6` and the
   CLI are the runnable protocol.

### Summary tables (rendered from JSON)

| split | runs | tasks | solved | fresh | wilson95 (descriptive) | min..max | oracle | scratch | intermediate fraction | mean within std | criterion |
|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 24 | 96 | 46 | 0.479 | 0.382..0.578 | 0.0..1.0 | 1.000 | 0.000 | 0.708 (17/24) | 0.354 | yes |
| val | 15 | 60 | 31 | 0.517 | 0.393..0.638 | 0.0..1.0 | 1.000 | 0.000 | 0.733 (11/15) | 0.362 | yes |

Train per-seed solved rates (seeds 0,1,2): 0.375 (12/32), 0.625 (20/32), 0.4375 (14/32);
train per-world pooled rates worlds 0..7: 0.333, 0.333, 0.333, 0.500, 0.667, 0.667, 0.333,
0.667. Val per-seed solved rates: 0.650 (13/20), 0.600 (12/20), 0.300 (6/20); val per-world
pooled rates worlds 0..4: 0.333, 0.833, 0.500, 0.500, 0.417. Train-val pooled difference is
+0.037 (< 0.2, inconclusive/statistically compatible); all rows have oracle 1.0 and scratch 0.0.

Calibration JSON decision: `calibrated=true`,
`intermediate_fraction=0.7083333333333334`, `mean_within_std=0.3541666666666667`,
`frozen={family: partial_gadgets, depth: 4, gadgets: 2, tasks_per_gadget: 2, tasks: 4,
new_learn: 64, components: [context, voi]}`; val decision:
`calibrated_on_train=true, verified_on_val=true, fresh_rate=0.5166666666666667,
oracle_rate=1.0, scratch_rate=0.0`. All row outcomes/gadgets/counters below are the actual
JSON row fields (`exp` = experiences, `own`/`del` separate, `upd` = updates, `pred` =
predictions, `rep` = replays; every row has `exp=64, own=64, del=0, pred=0, rep=0, contexts=1`).

### Train partial raw rows (24 world-seed rows)

| seed | world | tasks | solved | fresh | outcomes | gadgets | oracle | scratch | upd | cpu_us | acquire_cpu_us | state_bytes | obs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 4 | 0 | 0.000 | [0,0,0,0] | [0,1,0,1] | 1.0 | 0.0 | 61 | 17021.0 | 1580.6 | 15505 | 61 |
| 0 | 1 | 4 | 0 | 0.000 | [0,0,0,0] | [0,1,0,1] | 1.0 | 0.0 | 64 | 19327.3 | 1389.2 | 15616 | 64 |
| 0 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,1,0,1] | 1.0 | 0.0 | 62 | 28545.9 | 1479.0 | 15508 | 62 |
| 0 | 3 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 15874.2 | 1392.8 | 15752 | 64 |
| 0 | 4 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 64 | 18089.8 | 1396.3 | 15667 | 64 |
| 0 | 5 | 4 | 4 | 1.000 | [1,1,1,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 9887.7 | 1403.4 | 15871 | 64 |
| 0 | 6 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 16085.2 | 1400.9 | 15650 | 64 |
| 0 | 7 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 63 | 26267.5 | 1449.6 | 15647 | 63 |
| 1 | 0 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 64 | 10613.9 | 1465.4 | 15793 | 64 |
| 1 | 1 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 17078.6 | 1390.2 | 15776 | 64 |
| 1 | 2 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 63 | 15099.1 | 1429.0 | 15688 | 63 |
| 1 | 3 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 62 | 15960.5 | 1478.8 | 15668 | 62 |
| 1 | 4 | 4 | 4 | 1.000 | [1,1,1,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 10087.6 | 1388.1 | 15844 | 64 |
| 1 | 5 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 21861.7 | 1412.7 | 15776 | 64 |
| 1 | 6 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 64 | 14834.8 | 1394.5 | 15827 | 64 |
| 1 | 7 | 4 | 4 | 1.000 | [1,1,1,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 9801.9 | 1389.5 | 15776 | 64 |
| 2 | 0 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 62 | 22119.8 | 1482.3 | 15783 | 62 |
| 2 | 1 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 11890.5 | 1387.0 | 15789 | 64 |
| 2 | 2 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 13255.7 | 1386.4 | 15823 | 64 |
| 2 | 3 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 63 | 11697.0 | 1436.1 | 15718 | 63 |
| 2 | 4 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 61 | 20246.0 | 1529.2 | 15712 | 61 |
| 2 | 5 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 63 | 18664.9 | 1451.8 | 15786 | 63 |
| 2 | 6 | 4 | 0 | 0.000 | [0,0,0,0] | [0,1,0,1] | 1.0 | 0.0 | 63 | 28267.1 | 1451.4 | 15718 | 63 |
| 2 | 7 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 62 | 14091.2 | 1483.2 | 15732 | 62 |

### Val partial raw rows (15 world-seed rows)

| seed | world | tasks | solved | fresh | outcomes | gadgets | oracle | scratch | upd | cpu_us | acquire_cpu_us | state_bytes | obs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 11506.0 | 1401.7 | 15769 | 64 |
| 0 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 9972.0 | 1395.1 | 15752 | 64 |
| 0 | 2 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 11669.7 | 1392.5 | 15752 | 64 |
| 0 | 3 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 61 | 15990.3 | 1525.6 | 15522 | 61 |
| 0 | 4 | 4 | 3 | 0.750 | [0,1,1,1] | [0,1,0,1] | 1.0 | 0.0 | 63 | 24537.4 | 1441.2 | 15562 | 63 |
| 1 | 0 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 64 | 17986.5 | 1391.0 | 15708 | 64 |
| 1 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [0,1,0,1] | 1.0 | 0.0 | 64 | 10232.3 | 1397.7 | 15878 | 64 |
| 1 | 2 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 64 | 11349.2 | 1403.7 | 15725 | 64 |
| 1 | 3 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 63 | 17642.8 | 1442.2 | 15773 | 63 |
| 1 | 4 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 61 | 18181.7 | 2757.8 | 15716 | 61 |
| 2 | 0 | 4 | 0 | 0.000 | [0,0,0,0] | [0,1,0,1] | 1.0 | 0.0 | 63 | 20442.5 | 1445.6 | 15871 | 63 |
| 2 | 1 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 63 | 10713.3 | 1436.9 | 15854 | 63 |
| 2 | 2 | 4 | 2 | 0.500 | [1,0,1,0] | [0,1,0,1] | 1.0 | 0.0 | 61 | 17615.6 | 1514.9 | 15610 | 61 |
| 2 | 3 | 4 | 2 | 0.500 | [0,1,0,1] | [0,1,0,1] | 1.0 | 0.0 | 63 | 27274.6 | 1431.5 | 15888 | 63 |
| 2 | 4 | 4 | 0 | 0.000 | [0,0,0,0] | [0,1,0,1] | 1.0 | 0.0 | 62 | 20692.9 | 1492.4 | 15766 | 62 |

Within-world task std is 0 for all-or-nothing rows, 0.5 for 2/4 rows and 0.433 for the 3/4 row
(val seed 0 world 4); mean within std train 0.354, val 0.362; mean within spread 0.708 / 0.733.
Experiences are 64 in every row; replays 0, delivered 0, predictions 0; updates train 61..64,
val 61..64; state bytes train 15505..15871, val 15522..15888; contexts 1, observations 61..64.
CPU/acquire CPU ranges (shared host, non-citable): train 9801.9..28545.9 / 1386.4..1580.6 us,
val 9972.0..27274.6 / 1391.0..2757.8 us.

### Detour6 diagnostic raw rows (train 24, val 15)

All rows have `experiences=64, own=64, delivered=0, replays=0, shared_path_ops=true,
shared_rule_set=true, all_or_nothing=true, pairwise_agreement=1.0`; diagnostic updates train
59..64, val 39..64; state bytes 14545..15872; per-world rule_ops (identical per world):
train worlds 0..7 = [0,1,2,3,6,7], [0,3,4,5,6,7], [1,2,3,4,5,7], [0,1,2,3,4,5],
[0,2,3,5,6,7], [0,1,2,3,4,7], [0,1,2,4,6,7], [0,1,3,4,5,6]; val worlds 0..4 =
[0,1,2,3,5,6], [0,1,2,3,5,7], [0,1,2,3,4,6], [0,1,2,3,5,6], [0,1,2,3,4,5].
Summary JSON: train fresh 0.667 (64/96; per seed 28/32, 24/32, 12/32), val fresh 0.467
(28/60; per seed 20, 8, 8 solved of 20); all-or-nothing fraction 1.0, mean pairwise agreement
1.0, shared ops/rules 1.0 on both splits.

| split | world | seed | tasks | solved | fresh | outcomes | path_known | missing | wrong | upd | cpu_us | state_bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | 0 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 64 | 30765.7 | 15633 |
| train | 1 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 60 | 29595.5 | 15400 |
| train | 2 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 62 | 29341.7 | 15525 |
| train | 3 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 62 | 30339.2 | 15457 |
| train | 4 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 61 | 29609.4 | 15505 |
| train | 5 | 0 | 4 | 0 | 0.000 | [0,0,0,0] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 60 | 30685.3 | 15417 |
| train | 6 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 60 | 30441.3 | 15349 |
| train | 7 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 61 | 29733.3 | 15420 |
| train | 0 | 1 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 60 | 37046.3 | 15492 |
| train | 1 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 59 | 30218.1 | 15506 |
| train | 2 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 61 | 29327.4 | 15529 |
| train | 3 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 62 | 29768.8 | 15634 |
| train | 4 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 61 | 30168.2 | 15512 |
| train | 5 | 1 | 4 | 0 | 0.000 | [0,0,0,0] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 60 | 31476.7 | 15509 |
| train | 6 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 61 | 29899.8 | 15580 |
| train | 7 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 63 | 30653.1 | 15620 |
| train | 0 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 60 | 45997.0 | 15522 |
| train | 1 | 2 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 61 | 29534.1 | 15644 |
| train | 2 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 61 | 38927.1 | 15593 |
| train | 3 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 61 | 38071.2 | 15627 |
| train | 4 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 62 | 43581.7 | 15630 |
| train | 5 | 2 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 63 | 30418.2 | 15633 |
| train | 6 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 60 | 47891.8 | 15590 |
| train | 7 | 2 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 60 | 29089.3 | 15505 |
| val | 0 | 0 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [3,3,3,3] | 64 | 62657.3 | 15786 |
| val | 1 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 62 | 29069.7 | 15440 |
| val | 2 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 64 | 30459.8 | 15548 |
| val | 3 | 0 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 60 | 28798.3 | 15417 |
| val | 4 | 0 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 62 | 44161.0 | 15440 |
| val | 0 | 1 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 62 | 49719.9 | 15872 |
| val | 1 | 1 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 60 | 42647.3 | 15509 |
| val | 2 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 61 | 29296.9 | 15580 |
| val | 3 | 1 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 39 | 34914.5 | 14545 |
| val | 4 | 1 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 60 | 28898.4 | 15509 |
| val | 0 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [3,3,3,3] | 63 | 34671.7 | 15837 |
| val | 1 | 2 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 61 | 29661.1 | 15593 |
| val | 2 | 2 | 4 | 4 | 1.000 | [1,1,1,1] | [1,1,1,1] | [0,0,0,0] | [0,0,0,0] | 63 | 29989.1 | 15718 |
| val | 3 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 58 | 42418.2 | 15533 |
| val | 4 | 2 | 4 | 0 | 0.000 | [0,0,0,0] | [0,0,0,0] | [0,0,0,0] | [1,1,1,1] | 61 | 38928.9 | 15576 |

### What the run shows and does not show

- **Detour6 all-or-nothing is structural and replicated.** Every detour6 world-seed row (24
  train + 15 val) has identical per-task outcomes (all 0/4 or 4/4; pairwise agreement 1.0) and
  all tasks share the exact six-op path and six fired rules (1.0 shared fractions); the
  diagnostic reproduces CAL6 fresh rates exactly. Most failures (6/8 train, 8/8 val) have wrong
  shortest-path predictions in the frozen snapshot; two train failures (world 5 seeds 0,1) have
  a fully known shortest path yet 0/4 in play, so this diagnostic is not a complete causal
  explanation for those rows and no extra mechanism is added for them.
- **Partial family passes the registered criterion on train and val.** Train intermediate
  fraction 17/24 = 0.708 and mean within std 0.354; val 11/15 = 0.733 and 0.362 (thresholds
  0.25 and 0.10). Pooled fresh 0.479 train vs 0.517 val (difference +0.037, below the 0.2
  practical threshold; both near 0.5 with per-world spread 0.333..0.667 train and
  0.333..0.833 val). Observations include 0/4, 2/4, 3/4 and 4/4 tasks solved; 2/4 rows solve one
  whole gadget (outcomes [1,0,1,0] or [0,1,0,1]), and one val row (seed 0 world 4) solves 3/4.
  All tasks are reachable, marked oracle 1.0, scratch floor 0.0, and the strong control is the
  current default fresh resident (no architecture comparison is claimed).
- **Uncertainty vs practical threshold.** The 24/15 world-seed sample is small; pooled Wilson
  intervals over tasks are descriptive and world-correlated (train 0.382..0.578, val
  0.393..0.638), per-seed rates vary (train 0.375/0.625/0.438; val 0.650/0.600/0.300), and
  per-world spread is 0..1 in rows. The train-val difference +0.037 is far below 0.2 and the
  two splits are compatible on this small pilot; this is a screening/calibration result, not a
  precise rate or a claim of general intelligence. No paired architecture comparison is made,
  so the 0.2 threshold is not used to declare any architecture difference.
- **Costs and counters.** Every partial row has 64 own experiences, 0 delivered, 0 replays, 0
  predictions on the acquisition agent, one context, 61..64 updates, 15.5..15.9 KB state and
  observations 61..64; CPU is ~9.8..28.5 ms (train) and ~10.0..27.3 ms (val) from a shared host
  and **not citable**; acquisition CPU 1.39..2.76 ms per row (one val outlier 2.76 ms under
  load). Diagnostic rows have 64 experiences, 0 delivered/replays, updates 39..64 and state
  bytes 14.5..15.9 KB. Experiences, replays/updates, predictions, CPU and memory are reported
  separately per world-seed row above.
- **Limits.** Only 8 train and 5 val worlds, seeds 0,1,2, one fresh acquisition component
  default (`context`+`voi`); no after-life resident integration run here; two independent
  gadgets give at most two critical points (tasks per gadget can correlate, apart from the
  spare-bit variation seen in one val row); the detour6 diagnostic two-row planner/path
  mismatch is unresolved; the run was on a dirty worktree at base commit
  `c257bfa70aeebd5870f927e9b126a37aac39df5f` (screening, not a committed final proof);
  `test` was never used and is refused.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: detour6 all-or-nothing is structurally confirmed (same six-op/six-rule set across tasks, 1.0 all-or-nothing and pairwise agreement, exact CAL6 rates reproduced), and the frozen independent-gadget `partial` family yields intermediate fresh rates on 17/24 train and 11/15 val rows (pooled 0.479/0.517, 0..1 per world) instead of only 0/4 or 4/4. Scope is this controlled 8-bit composition/partial family and fresh resident on `train`/`val`; no `test`, no general-intelligence or architecture claim. |
| 2-3 | Leakage/controls: agents see observations/state/goal only; no gadget label, rules, oracle or diagnostic reaches the resident; `task_gadget` is evaluator-only; oracle is marked and solves 1.0, scratch is 0.0, all tasks reachable; tests execute the real task/gadget sets, forced chains, per-task outcomes, detour6 shared-chain outcomes, criterion, counters and `test` refusal; existing `detour6` generator/tasks unchanged. |
| 4-5 | Difficulty/fairness: partial fresh is non-saturated on both splits (criterion 0.708/0.733 intermediate, mean std 0.354/0.362); detour6 remains all-or-nothing reference; same worlds/seeds/tasks/64-experience/node budgets/default components; experiences/own/delivered/updates/predictions/replays/CPU/state bytes separate; shared-host CPU not citable; differences <0.2 are inconclusive and train-val +0.037 is within that. |
| 6-8 | Generalization/uncertainty/lifelong: train calibration worlds 0..7 and separate val worlds 0..4, `test` refused; per-seed/per-world rows, descriptive Wilson intervals, per-row outcomes and per-world spreads reported; one fresh resident per world-seed with 64 uninterrupted self-acquired observations; no oracle in the resident. |
| 9 | Next smallest test: expose the frozen `partial` world/tasks through the documented interface for the next NT3/RET1 after-life vs fresh integration on the same val slice; do not tune on val. If a difference is <0.2 or near floor/ceiling, record it as inconclusive and inspect per-gadget acquisition/knowledge first. The two detour6 train path-known-yet-failed rows are recorded as a separate unresolved diagnostic limitation, not a reason to add mechanisms. |
