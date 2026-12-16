# SF integrated into I0 needs (`val`, not citable)

Run 2026-12-15 on `val`, commit `local` (not published), dirty `yes`, image
`python:3.13.18-slim`, Python 3.13.18, 10 worlds, seeds 0-2, practice 96, 120 ticks,
`MAX_LEVEL=3`, `BUDGET=16`, `gamma=0.95`, hidden priority change at a seeded tick near the
middle (`change_jitter=20`, `(0,1,0) -> (0,0,1)`), `test` refused. Method references:
Barreto et al., *Successor Features for Transfer in Reinforcement Learning*,
arXiv:1606.05312 (https://arxiv.org/abs/1606.05312); Barreto et al., *Transfer in Deep
Reinforcement Learning using Successor Features and Generalised Policy Improvement*,
arXiv:1901.10964 (https://arxiv.org/abs/1901.10964); the pilot
[screening-successor-features.md](screening-successor-features.md) and
[screening-sf-extend.md](screening-sf-extend.md) supply the SF solve, weights and extension
mechanism. Command/extraction script and the deterministic-export hash are in the manifest
[sf-i0-val-manifest.txt](../results/skill/sf-i0-val-manifest.txt) (deterministic hash
`e021581fbe01732da485854765da9cd9ea6405ff82b41ae8e1989119aa92011d`). Timings were recorded
inside a shared read-only test container and are indicative, not citable.

## Design

One integration, `lab/skill_sf_i0.py`, wraps `lab/skill_i0.py` and `lab/skill_sf*.py`
without a second SF/planning implementation: `SFI0Agent(I0Agent)` attaches the same I0
feature model and shares its per-tick `BUDGET=16` between `Thinker` search and the SF job
on I0 decision ticks; `_needs_phase` gains an optional `source` hook (default unchanged);
`SuccessorSolve` / `SuccessorSolveSet` in `lab/skill_sf.py` are the single successor-table
algorithm and are resumable with plain serialisable state; `lab/skill_save.py` whitelists
the SF classes; `skill_sf_i0` imports `skill_sf_extend` lazily so fresh imports and the
manifest script work. The needs phase uses an I0 resident model fitted on the same 96
practice observations per world, the same needs task, path cache and scalar reward; the
priority tracker is the existing `PriorityTracker` and sees only features and scalar reward,
never the change tick or flag.

Arms: `sf_i0` (SF GPI need choice over the learned transition model, tables pre-solved as
preparation cost and GPI revalued on detected weight change, 0 new experiences), current I0
`fixed`, `weighted_plan` (existing weight-aware deadline rule using the same tracked
weights), constant `need0`/`need1`, `replan` (from-scratch finite-horizon scalar DP on weight
change), and marked privileged true-rule `oracle` (true transitions/schedule, evaluation
only). The update check re-observes the 96 practice pairs under `changed_world` and compares
stale vs refreshed SF. Feature extension uses the existing `skill_sf_extend` append-only
tables: the computable feature is the three higher-threshold `healthy` columns in the same
A MDP; the feature requiring new experience is the operation-0 next-state-code feature in
the changed-rule B MDP. For B, old columns come from `tables_b` (re-solved under
`bundle_b`, not stale `tables_a`) and the new column is solved under the same `bundle_b`;
old-weight retention is checked by rollout scores against the true-rule oracle for the five
old weights on each world's true MDP, not only by zero-padded policy identity. Save/resume
saves a partially solved SF job mid-way through `lab.skill_save`, resumes in a fresh object,
then runs the same further needs ticks. `test` is refused in `evaluate` and CLI; no oracle or
given item-use rule is in a resident.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: does SF integrated as an I0 needs source beat simple weight-aware controls under changing weights, what do preparation/update/storage/CPU/tick cost, does a resumable SF job match the unlimited solve under the per-tick budget, how does a computable feature extension differ from a new feature requiring experiences, and can SF state save/resume identically? Cheap 10-world `val` screen separating mechanics from an architecture claim. |
| 1 | Claim: only these rates/costs on the N1 needs toy task at `val`, provided 3 or 6 observable features, one deterministic learned model seed and one hidden weight schedule. Does not show feature discovery, general intelligence, superiority over weighted_plan, `test` or a lifelong full-I0-stream result. Differences < 0.2 are inconclusive. |
| 2 | Shortcuts/leakage: residents see items, levels, own actions/results and scalar reward only; tracker infers weights from reward, never reads the change tick; `oracle` is marked `privileged=true` and uses true rules only for evaluation; `test` refused; no item-use or scripted survival policy. |
| 3 | Strong controls: current I0 `fixed`, weight-aware `weighted_plan`, constant `need0`/`need1`, from-scratch `replan`, marked true-rule `oracle`, stale vs refreshed SF update, old vs learned feature mismatch and old-weight truth-score checks; comparators share worlds, task, practice stream, action set, ticks, change tick and budget. |
| 4 | Difficulty: oracle is below 1 (unsaturated but high); strong learned arms may approach it, so a near-ceiling cell is reported as inconclusive/not evidence of superiority, and a large gap to the fixed/constant controls is not attributed to SF over weighted_plan. Costs are reported even when scores tie. |
| 5 | Fair comparison: same 96 practice observations and frozen model for learned arms, same `BUDGET=16`, same change tick per world/seed; experiences, replays, model updates, SF table updates/revaluations, cells/bytes, model/preparation/solve/revalue/act CPU, nodes and RSS are separate; oracle pays 0 experiences and is marked. |
| 6 | Generalization: held out are 10 `val` worlds and seeds 0-2 (rollout/change seeds), hidden weight change and changed-rule update; no `test`, no new task family. |
| 7 | Outcomes and uncertainty: per-world/per-seed rows and per-seed means in JSON; timer medians over seeds; all runs finish to horizon; timings under shared container load are not citable; peak RSS is process high-water, not isolated per arm. |
| 8 | Lifelong cost: one stream per resident without resets, separate preparation/update/storage/CPU/tick and per-feature extension experience cost; limits: the main screen runs the I0 needs phase on an I0 resident model, not a full I0 task stream, and save/resume is checked on a partial SF solve plus needs ticks. |
| 9 | Next smallest test: if SF matches `weighted_plan`/`replan` here, test on a harder unsaturated needs task (larger level/horizon or changed dynamics) where the simple deadline rule fails, keeping the same shared budget and cost accounting; otherwise stop SF-I0 score work and keep only cheaper integration pieces. |

## Results on `val` (medians over seeds 0-2 of per-seed means over 10 worlds)

Main changing-weight phase (`replays=0`; `sf_i0` fallback ticks 0, weight changes 1 per run;
`oracle` marked privileged). Costs are per world/seed mean (`prep/solve/revalue/act` in us):

| arm | score | alive | exp | updates | shared_updates | revalue_cells | memory_cells | state_bytes | prep_cpu_us | solve_cpu_us | revalue_cpu_us | initial_revalue_us | act_cpu_us | max path nodes/tick | combined nodes/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sf_i0 | 0.9800 | 0.0192 | 96 | 4096 | 49152 | 8192 | 53248 | 607871 | 159825.2 | 41720.3 | 11354.6 | 11561.4 | 3562.9 | 17.8 | 17.8 |
| fixed | 0.5092 | 0.0675 | 96 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 3391.3 | 17.9 | 17.9 |
| weighted_plan | 0.9800 | 0.0192 | 96 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 3768.8 | 17.8 | 17.8 |
| need0 | 0.4850 | 0.0167 | 96 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 2829.5 | 17.3 | 17.3 |
| need1 | 0.5308 | 0.0167 | 96 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 2895.0 | 17.0 | 17.0 |
| replan | 0.9800 | 0.0192 | 96 | 0 | 0 | 251904 | 491520 | 0 | 159825.2 | 118166.7 | 60914.8 | 0.0 | 3700.1 | 17.8 | 17.8 |
| oracle (ceiling) | 0.9933 | 0.0183 | 0 | 491520 | 0 | 0 | 491520 | 0 | 0.0 | 92927.9 | 0.0 | 0.0 | 2168.8 | 17.6 | 17.6 |

`model_cpu_us` (shared 96-pair model fit) is 9551.2 for all non-oracle arms; `peak_rss_kib`
is 97692 in the shared process (not per-arm isolated). `revalue_cpu_us` is the on-change
revaluation only and is excluded from `act_cpu_us`; `initial_revalue_us` is the separate
initial GPI policy build for `sf_i0`. The main `sf_i0` arm pre-solves SF tables as
preparation, so `sf_nodes_max_per_tick=0` in the needs phase. The needs phase still uses the
frozen I0 `PlanCache` whose per-tick cap is not enforced (same limitation as
`screening-i0.md`): `max path nodes/tick` and `combined nodes/tick` are 17.0-17.9, above
`BUDGET=16`; this report does **not** claim the needs-phase integration meets the 16-node
cap. The standalone resumable SF job and the I0 decision-tick hook are checked separately
below.

Calibration (0.2 rule on score only): `sf_i0` vs `fixed` +0.4708 (clears 0.2), vs `need0`
+0.4950 (clears), vs `need1` +0.4492 (clears); vs `weighted_plan` 0.0000 (inconclusive),
vs `replan` 0.0000 (inconclusive), vs `oracle` -0.0133 (inconclusive; oracle 0.9933 < 1).

Per-seed means over 10 worlds for the strong controls and SF:

| arm / seed | score | alive | updates | shared_updates | memory_cells | solve_cpu_us | revalue_cpu_us | initial_revalue_us | act_cpu_us | max SF nodes/tick |
|---|---|---|---|---|---|---|---|---|---|---|
| sf_i0 0 | 0.9800 | 0.0183 | 4096 | 49152 | 53248 | 41720.3 | 11450.9 | 11561.4 | 3580.8 | 0.0 |
| sf_i0 1 | 0.9792 | 0.0192 | 4096 | 49152 | 53248 | 41720.3 | 11229.9 | 11545.0 | 3546.5 | 0.0 |
| sf_i0 2 | 0.9800 | 0.0192 | 4096 | 49152 | 53248 | 41720.3 | 11354.6 | 11618.6 | 3562.9 | 0.0 |
| weighted_plan 0 | 0.9800 | 0.0183 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 3768.8 | 0.0 |
| weighted_plan 1 | 0.9792 | 0.0192 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 3743.7 | 0.0 |
| weighted_plan 2 | 0.9800 | 0.0192 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 3827.4 | 0.0 |
| replan 0 | 0.9800 | 0.0192 | 0 | 0 | 491520 | 118166.7 | 59989.7 | 0.0 | 3834.8 | 0.0 |
| replan 1 | 0.9792 | 0.0200 | 0 | 0 | 491520 | 115531.3 | 61168.9 | 0.0 | 3700.1 | 0.0 |
| replan 2 | 0.9800 | 0.0192 | 0 | 0 | 491520 | 119703.5 | 60914.8 | 0.0 | 3673.0 | 0.0 |

Update after changed rules (medians over 10 worlds; 96 new observations re-observed,
`replays=0`): model updates 47.5, model fit 4683.4 us, transitions/preparation 138670.3 us,
SF refresh solve 42958.7 us / 71765 nodes, on-change revalue 11521.5 us, tables 53248 cells /
650636 bytes, 26465 changed table cells; stale SF score 0.0167, refreshed SF score 0.9792
(score gain +0.9583, clears 0.2).

Feature extension (existing append-only `skill_sf_extend` mechanism; costs per world, median
over 10 worlds; structural old columns/policies exact 10/10 and 50/50 in both arms, plus
old-weight truth-score retention):

| feature kind | new exp | extra exp | model updates / CPU | prepare CPU | old re-solve CPU | extension CPU | cells | bytes | old-weight truth score / oracle (gap) |
|---|---|---|---|---|---|---|---|---|---|
| computable `healthy` (same A MDP) | 0 | 0 | 0 / 0 | 0 | 0 | 55559.2 us | 102400 | 1103381 | 0.6682 / 0.6682 (median 0.0; range -0.0007..0) |
| new feature requiring experience (changed B MDP, `tables_b`) | 96 | 0 | 47.5 / 4683.4 us | 138670.3 us | 42958.7 us | 55925.5 us | 102400 | 1080878.5 | 0.6665 / 0.6665 (median 0.0; range -0.0483..0) |
| old data feature (control) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 128/256 code mismatches vs changed truth; learned 0/256 |

The new-feature arm uses `tables_b` (old columns re-solved under the changed-rule model and
transitions) and extends them under the same `bundle_b`, so the combined table is one B MDP;
old-weight policy identity is 5/5 and the old-weight rollout score is checked against the
true-rule oracle on the changed world (median gap 0, one world -0.048, still <0.2). The
computable arm is scored against the true-rule oracle on the unchanged A world (median gap 0).

Resumable solve/budget checks (per world, `budget=16`): standalone `SuccessorSolveSet` vs
`skill_sf.successors` is `equal_unlimited=true` 10/10 with `max_nodes_per_tick=16 <= 16` in
every world; steps 4266-4885 (median 4569), nodes 68244-78156 (median 73092). The unit test
on I0 decision ticks checks `Thinker` nodes plus SF solve nodes never exceed the shared
`BUDGET` (needs-phase PlanCache is reported separately above, not capped).

Save/resume (`lab.skill_save` on a partially solved SF job + further needs ticks): 10/10
worlds have `hash_match`, `step_match`, `tables_match`, `policy_match`, `needs_match` and
`state_hash_after_match` all true; the mid-solve save is loaded and continued with identical
tables, policies and actions.

## What it shows and what it does not

- **SF as I0 need source is lossless against its strong simple controls, not better.**
  `sf_i0` scores 0.9800, equal to `weighted_plan` (0.9800) and `replan` (0.9800), while
  clearing current I0 `fixed` (+0.4708), `need0` (+0.4950) and `need1` (+0.4492) by >0.2.
  The marked oracle ceiling is 0.9933 (<1, unsaturated but very close); the remaining
  -0.0133 gap is <0.2 and inconclusive. No SF score advantage over the simple weight-aware
  deadline rule is shown.
- **Cost is real and separate (per world/seed mean).** One SF prepare/solve for a world uses
  53248 table cells (~0.61 MB JSON) per world, ~159.8 ms preparation + ~41.7 ms solve +
  ~11.35 ms on-change revalue and a separate ~11.56 ms initial policy build (on-change
  revalue excluded from ~3.56 ms act CPU; not citable); `weighted_plan` stores nothing and
  still matches the score at ~3.77 ms act CPU. `replan` stores 491520 cells/state layers,
  spends ~118.2 ms initial solve and ~60.9 ms on-change revalue, ~3.70 ms act CPU.
- **Update and extension are measured separately.** Changed rules require 96 new
  experiences (47.5 model updates, ~138.7 ms preparation + ~43.0 ms refresh solve) to move
  stale 0.0167 to refreshed 0.9792; a computable `healthy` extension costs 0 new
  experiences and only 49152 new column updates (~55.6 ms extension solve) with old truth
  gap ~0, whereas the new changed-rule feature requires 96 experiences, old-column re-solve
  and a model refit before its column can be extended in the same MDP (old data is wrong on
  128/256 codes; old-weight truth gap median 0, worst -0.048).
- **Deferred solve equals unlimited and respects the standalone budget.** With `budget=16`,
  every world's deferred tables exactly match the unlimited solve and no step exceeds 16
  nodes; a partial solve survives `lab.skill_save` roundtrip and continues identically. The
  main needs-phase arm uses pre-solved tables and frozen I0 `PlanCache` (17.0-17.9 combined
  path nodes/tick, uncapped as in I0); this is not claimed as a shared-budget needs run.
- **Peak RSS / timings.** `peak_rss_kib=97692` is the shared process high-water, not a
  per-arm isolated RSS; timings ran under shared container load and are not citable.
- **Not shown:** general feature discovery (the "new" feature is a changed-rule consequence
  predicate requiring new experiences, not latent discovery), `test`, a new task family,
  model-seed uncertainty, a score advantage of SF over `weighted_plan`, or full uninterrupted
  I0 learning-stream wiring (the main screen runs the I0 needs phase and resident model).

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Mechanically answers all five integration questions: SF matches strong simple controls (0.9800 vs weighted_plan 0.9800, replan 0.9800; oracle ceiling 0.9933 <1; gaps <0.2 inconclusive) while beating fixed/need0/need1 by >0.44; costs are separated; deferred solve equals unlimited at <=16 nodes/tick (standalone; needs PlanCache uncapped and reported); computable extension takes 0 new experiences vs 96 for the new changed-rule feature; save/resume is exact. Shows no SF score gain over weighted_plan or general/feature-discovery capability. |
| 2-3 | No oracle in residents; tracker uses features/scalar reward only; oracle marked privileged; `test` refused; strong controls fixed/weighted_plan/need0/need1/replan/oracle; shared worlds/task/practice/ticks/budget; old vs refreshed update, old vs learned feature mismatch and old-weight truth-score controls. |
| 4-5 | Ceiling 0.9933 unsaturated but near strong controls 0.9800; fixed/need controls 0.485-0.531; no superiority claim on tied cells. Experiences/replays/model updates/table updates/revaluations/cells/bytes/prep/solve/revalue/act CPU and nodes/RSS separated; initial vs on-change revalue split; oracle pays 0 experiences. |
| 6-7 | `val` worlds 0-9, seeds 0-2, hidden weight change and changed-rule update; per-world/per-seed data in JSON; all runs complete; timings not citable and RSS shared-process. |
| 8-9 | Lifelong single-stream needs phase with no resets and explicit cost; limits: not a full I0 task stream, no latent feature discovery, needs PlanCache budget unenforced. Next smallest test is a harder unsaturated needs task where the simple weighted_plan deadline rule fails; otherwise stop SF-I0 score work and keep the resumable/update/save pieces. |

## after merge (#134 + main/#114)

Rerun of the same `val` command/settings (10 worlds, seeds 0-2, practice 96, 120 ticks,
`MAX_LEVEL=3`, `BUDGET=16`, `change_jitter=20`, hidden priority change, `test` refused) after
merging #134 with main (#114 shared budget/prediction verification), in the read-only fast-gate
container on shared load (`--network none`, JSON produced and parsed in-container via a small
script from `lab.skill_sf_i0.evaluate`; raw JSON not persisted; timings not citable). New
deterministic-export hash: `08c9a04443c17a68a756dacb8831986223f6f3578a3e1737d724746d8dfa0592`
(old `e021581fbe01732da485854765da9cd9ea6405ff82b41ae8e1989119aa92011d`). Budget assumption
changed: `skill_i0._needs_phase` now caps source-arm needs planning to the same per-tick budget as
the SF job (`path_nodes + sf_nodes <= BUDGET`), so both `nodes_max_per_tick` and
`combined_nodes_max_per_tick` stay at or below 16 for every arm (old 17.0-17.9 over budget),
and on I0 decision ticks `SFI0Agent._before_search` spends from the remaining `_tick_nodes`
budget shared with #114 prediction verification.

### Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Information value: verify the merge preserves both #114 and #134 semantics and measure any change from the new shared needs cap; cheap rerun of a registered `val` screen. Claim limited to these rates/costs on this N1 needs `val` toy task; no new capability, `test`, full I0 stream or superiority over `weighted_plan`. |
| 2-3 | Same observation-only residents, no oracle in residents; marked privileged `oracle`; `test` refused; same strong controls (fixed, weighted_plan, need0, need1, replan, stale/refreshed update, feature-extension controls). |
| 4-5 | Same worlds/seeds/task/practice/action set/ticks/change tick/budget; experiences, replays, updates, cells, bytes, prep/solve/revalue/act CPU and nodes reported separately; near-ceiling tied arms are inconclusive, differences >= 0.2 needed for a claim. |
| 6-9 | Held out: 10 `val` worlds, seeds 0-2, hidden weight change and changed-rule update; no `test` or new family. Per-seed rows below; timings not citable; next test unchanged (harder unsaturated needs task if score work continues). |

### Results on `val` after merge (medians over seeds 0-2 of per-seed means over 10 worlds)

| arm | score | alive | exp | updates | shared_updates | revalue_cells | memory_cells | state_bytes | prep_cpu_us | solve_cpu_us | revalue_cpu_us | initial_revalue_us | act_cpu_us | nodes max/tick | combined nodes/tick |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sf_i0 | 0.9792 | 0.0183 | 96 | 4096 | 49152 | 8192 | 53248 | 607871 | 181255.8 | 50617.9 | 10207.5 | 11084.3 | 3751.2 | 12.0 | 12.0 |
| fixed | 0.5092 | 0.0675 | 96 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 3426.4 | 12.1 | 12.1 |
| weighted_plan | 0.9792 | 0.0183 | 96 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 3890.8 | 12.0 | 12.0 |
| need0 | 0.4842 | 0.0167 | 96 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 2932.0 | 11.5 | 11.5 |
| need1 | 0.5308 | 0.0167 | 96 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 0.0 | 3184.4 | 11.2 | 11.2 |
| replan | 0.9792 | 0.0192 | 96 | 0 | 0 | 251904 | 491520 | 0 | 181255.8 | 113133.5 | 58834.0 | 0.0 | 3870.0 | 12.0 | 12.0 |
| oracle (ceiling) | 0.9925 | 0.0192 | 0 | 491520 | 0 | 0 | 491520 | 0 | 0.0 | 90380.2 | 0.0 | 0.0 | 2436.6 | 11.8 | 11.8 |

`model_cpu_us` is 4639.5 non-oracle; `peak_rss_kib` 387000 shared-process (not per arm);
`sf_i0` fallback ticks 0, weight changes 1, failures 2.2, refills 59.5, unknown 0.0; fixed
failures 58.9, refills 59.6; need1 unknown 0.1. Calibration: `sf_i0` vs fixed +0.4700, need0
+0.4950, need1 +0.4483 (all clear 0.2); vs weighted_plan 0.0000, replan 0.0000, oracle -0.0133
(all < 0.2, inconclusive; oracle 0.9925 < 1). Versus the stored pre-merge numbers every score
difference is <= 0.00083 (sf_i0/weighted_plan/replan .9800 -> .9792; fixed .5092 unchanged to
rounding; need0 .4850 -> .4842; need1 .5308 unchanged; oracle .9933 -> .9925) and therefore
inconclusive; the qualitative ranking and all gaps > 0.2 are unchanged. The small shift,
including the oracle arm, follows from the new shared-budget needs planning.

Per-seed rows after merge (means over 10 worlds):

| arm / seed | score | alive | updates | shared_updates | memory_cells | solve_cpu_us | revalue_cpu_us | initial_revalue_us | act_cpu_us | nodes max / combined |
|---|---|---|---|---|---|---|---|---|---|---|
| sf_i0 0 | 0.9792 | 0.0192 | 4096 | 49152 | 53248 | 50617.9 | 10305.7 | 10950.6 | 3711.4 | 12.0 / 12.0 |
| sf_i0 1 | 0.9783 | 0.0183 | 4096 | 49152 | 53248 | 50617.9 | 10207.5 | 11116.4 | 3751.2 | 12.0 / 12.0 |
| sf_i0 2 | 0.9792 | 0.0183 | 4096 | 49152 | 53248 | 50617.9 | 10083.8 | 11084.3 | 3766.7 | 11.9 / 11.9 |
| weighted_plan 0 | 0.9792 | 0.0192 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 3890.8 | 12.0 / 12.0 |
| weighted_plan 1 | 0.9783 | 0.0183 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 3911.4 | 12.0 / 12.0 |
| weighted_plan 2 | 0.9792 | 0.0183 | 0 | 0 | 0 | 0.0 | 0.0 | 0.0 | 3889.9 | 11.9 / 11.9 |
| replan 0 | 0.9792 | 0.0200 | 0 | 0 | 491520 | 112938.0 | 55582.1 | 0.0 | 3870.0 | 12.0 / 12.0 |
| replan 1 | 0.9783 | 0.0192 | 0 | 0 | 491520 | 113133.5 | 59642.3 | 0.0 | 3872.2 | 12.0 / 12.0 |
| replan 2 | 0.9792 | 0.0183 | 0 | 0 | 491520 | 114676.0 | 58834.0 | 0.0 | 3835.2 | 11.9 / 11.9 |

Changed-rule update (medians over 10 worlds; 96 new observations, `replays=0`): model updates
47.5, model fit 4717.3 us, transitions/preparation 161180.9 us, refresh solve 41471.9 us /
71765 nodes, on-change revalue 10192.1 us, tables 53248 cells / 650636 bytes, 26465 changed cells,
stale score 0.0167, refreshed 0.9792 (gain +0.9583, clears 0.2; unchanged qualitatively, old
timings 4683.4/138670.3/42958.7/11521.5 not citable).

Feature extension (medians over 10 worlds): computable `healthy` 0 new experiences, old columns
and 5/5 policies exact, 49152 updates, extension CPU 53642.3 us, 102400 cells / 1103381 bytes,
old-weight truth score/oracle 0.6682 / 0.6682 (gap 0.0). Changed B MDP new feature via
`tables_b`: 96 new experiences, 0 extra, 47.5 model updates / 4717.3 us, prepare 161180.9 us,
old re-solve 41471.9 us, extension CPU 53390.7 us, 102400 cells / 1080878.5 bytes, old-weight
truth score/oracle 0.6665 / 0.6665 (gap 0.0), 5/5 old policies exact; old-data control 128/256
code mismatches, learned 0/256.

Resumable solve/budget (10 worlds, `budget=16`): `equal_unlimited` and `nodes_le_budget` true
10/10, `max_nodes_per_tick=16`, steps 4266-4885 (median 4569), nodes 68244-78156 (median 73092).
Save/resume: all six flags (`hash_match`, `step_match`, `tables_match`, `policy_match`,
`needs_match`, `state_hash_after_match`) true 10/10. `test` still refused in both CLIs.

### Research validity (after)

0-1: supports only that merging #114 with #134 keeps the SF-I0 mechanisms intact under the new
shared per-tick needs/SF budget, with matched `val` rates/costs and <= 16 combined nodes/tick;
does not show a new capability, `test`, general feature discovery, the full I0 task stream, or SF
superiority over `weighted_plan`/`replan` (tied, inconclusive). 2-3: no oracle in residents, only
marked privileged `oracle` is 0.9925 < 1; **3-5**: strong controls remain matched/same stream,
budget and change tick; all score shifts <= 0.00083 (< 0.2, inconclusive), near-ceiling ties are
not ranked, costs separated per arm (experiences/replays/updates/cells/bytes/prep/solve/revalue/
act CPU/nodes/RSS). 6-8: `val` worlds 0-9, seeds 0-2, per-seed rows above, no timeouts, timings
not citable, RSS shared-process; save/resume exact. 9: next test unchanged: a harder unsaturated
needs task where the simple `weighted_plan` deadline rule fails, keeping the same shared budget
and accounting; otherwise stop SF-I0 score work and keep resumable/update/save pieces.

## SF follow-up (sf2): hard coupled needs, one budget, consistency and scaling

### Design (registered before this round's run)

Question: on a needs task where the existing simple need-aware control fails, does the existing
SF/GPI machinery gain >= 0.2 over it; can model preparation, SF table solving, GPI and
knowledge-change updates share one per-tick node budget without blocking decisions; are unfinished
SF computations invalidated on knowledge change; and how do full tables and one simple local
representation scale? This differs from `lab/skill_needs.py` (N1 fixed/greedy/plan), `lab/skill_sf.py`
(exact SF on N1), `lab/skill_sf_dynamic.py` (weight change only), `lab/skill_sf_i0.py` (pre-solved
tables, separate prep/update checks) and `lab/skill_sf_extend.py`/`skill_sf_transfer.py` (feature
extension/transfer): here the embedded task contains coupled needs, all SF work is one resumable
budgeted job and knowledge changes invalidate partial work.

Literature actually read this round (abstracts fetched 2026-12-15):
- Barreto et al., *Successor Features for Transfer in Reinforcement Learning*,
  https://arxiv.org/abs/1606.05312: "successor features, a value function representation that
  decouples the dynamics of the environment from the rewards" and "generalized policy improvement
  ... that considers a set of policies rather than a single one"; transfer assumes "the reward
  function changes between tasks but the environment's dynamics remain the same".
- Barreto et al., *Transfer in Deep Reinforcement Learning Using Successor Features and Generalised
  Policy Improvement*, https://arxiv.org/abs/1901.10964: SF/GPI relaxes linear feature rewards to
  "any set of tasks that only differ in the reward function". No other external source was read
  this round; no claim depends on unread papers.

One simplest mechanism: reuse `SuccessorSolveSet`, `PlanCache`, `FeatureModelAgent` and the same
GPI need choice. `lab/skill_sf.py` now splits existing preparation/GPI loops into resumable jobs
(`TransitionJob`, `StateTableJob`, `BaseActionJob`, `GPISolve`) and existing functions delegate to
them, so there is one implementation. `BudgetSFJob` in `lab/skill_sf_i0.py` chains prep -> solve
-> GPI under one node budget per tick and charges an update unit on restart; `SFI0Agent.observe`
detects a knowledge change (exact contradiction/context change) and restarts the unfinished job
from the current model. `TruncatedLocalPolicy` is the single local approximation: on-demand
horizon-8 discounted GPI over the same bases, storing no SF table (only a per-visited-state action
cache). Coupled task generator (`coupled_needs_task`) picks a seeded start and two refillable bits
where the shorter refill path also flips the other need 0->1 while the longer path does not; fallback
is the ordinary `needs_task`. Controls: existing `weighted_plan` (need-aware), `fixed`, from-scratch
`replan`, marked privileged true-rule `oracle` ceiling, base task where no coupled pair is found,
full tables vs local truncated policy, and the existing SF (full) as strong control for local.
Criteria fixed before the run: hard-task SF advantage requires `sf_i0 - weighted_plan >= 0.2` on
the mean score over seeded coupled worlds; differences < 0.2 are inconclusive; budget checks require every tick total prep+solve+GPI+update <= `BUDGET` and
exact table/policy equality; consistency requires partial-before, invalidated, multi-tick,
budget_ok and fresh-model equality all true; scaling reports tables cells/bytes/solve nodes/CPU
and full/local/weighted_plan/oracle scores per `max_level` (same 0.2 rule for quality gaps).
Same `val` worlds/seeds 0-2, practice 96, ticks 120, `MAX_LEVEL=3`, hidden model seed 0,
`HARD_WEIGHTS=(0,1,1)`, `BUDGET=16`, `test` refused; timings on shared containers not citable.

Review correction (r2, 2026-12-16): `oracle < 1` alone does **not** detect saturation. A cell is
ceiling-saturated when the best non-oracle control is within < 0.2 of the true-rule oracle
(`oracle - best_control < 0.2`); it is a floor when `oracle <= 0.2`. Calibration now reports
`ceiling_saturated`, `ceiling_separates_controls` and `floor` per cell; a superiority or negative
capacity claim requires `oracle - best_control >= 0.2` on a task; a saturated/floor cell is
inconclusive, not evidence. Also fixed `BudgetSFJob` update accounting so all pending restart
update nodes are charged (`min(pending, budget)` per step, timed), and re-ran the affected `val`
check on 2026-12-16 (update nodes/cpu in the Q4 table below).

#### Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: settles whether SF/GPI beats the existing need-aware rule on coupled needs, whether one truthful per-tick budget including preparation/update is attainable, whether knowledge changes invalidate partial SF work, and how full vs one local representation scale. Small 10-world `val` pilot; cheap and separates failure modes. |
| 1 | Claim limited to this toy needs world, selected coupled tasks, one learned model seed, fixed weights and 0.2 rule. Does not show general intelligence, feature discovery, `test`, full I0 lifelong stream, or scaling in item bits (BITS fixed 8). |
| 2 | Shortcuts/leakage: residents see observations, levels, actions and scalar reward; oracle only as marked `privileged=true` ceiling; task selection uses true rules only as evaluator task definition like `needs_task`; no oracle, change tick, hidden world state or scripted recipe in a resident; `test` refused in API and CLI. |
| 3 | Strong controls: existing `weighted_plan` (need-aware), `fixed`, from-scratch `replan`, marked `oracle`; base-task fallback when no coupling; full SF table vs local truncated SF; budget equality against unlimited solve; fresh-model equality after invalidation. |
| 4 | Discriminating difficulty (corrected in r2 note above): saturation is best control within < 0.2 of oracle; `oracle < 1` alone is insufficient; a saturated tie is inconclusive, not a negative capacity claim or SF success. Per-tick work cap is exact; local quality gap reported only when non-saturated. |
| 5 | Fair comparison: same worlds/task, practice 96, frozen model seed 0, action set, ticks and budget; experiences, replays, model updates, prep/solve/GPI/update nodes and CPU, table cells/bytes, local calls/work/cache and per-seed rows reported separately. |
| 6 | Generalization: held out `val` worlds 0-9, seeds 0-2, unseen coupled tasks and changed-rule observations; no `test` or new world family. Scaling axis is `max_level` 1-4 on the same worlds; bits stay 8. |
| 7 | Outcomes/uncertainty: per-world/per-seed rows and medians over seeds; all seeds finish; timings under shared container not citable; RSS shared-process. |
| 8 | Lifelong cost: resumable job with no reset across ticks and invalidation on new knowledge; full accounting of prep/solve/GPI/update; limits: toy needs phase, no full I0 task stream, local horizon fixed at 8. |
| 9 | Next smallest test: pre-register a non-saturated task family (oracle - best control >= 0.2), including coupled tasks; then test SF vs `weighted_plan`; keep budgeted/invalidation pieces regardless. |

### Results on `val` (2026-12-15 run, r2 rerun 2026-12-16 for update accounting; commit `local`, dirty `yes`, python:3.13.18-slim, not citable)

Command/settings and extraction script: [sf-i0-2-val-manifest.txt](../results/skill/sf-i0-2-val-manifest.txt)
(10 worlds, seeds 0-2, practice 96, 120 ticks, `max_level=3`, `BUDGET=16`, weights `(0,1,1)`,
scaling levels 1-4, `test` refused; timings measured in the shared container, not citable).
The run was produced inside the fast-gate container by the extraction script in the manifest
(JSON-derived printout; no raw JSON artifact persisted, as with the earlier `val` run).

**Question 1 — hard coupled tasks.** The registered coupled-task search selected **0/10**
worlds (all budget/main rows carry `task=hard_fallback`): no seeded start/bits pair in these
`val` worlds satisfied the strict shorter-path-refills-both and longer-path-does-not condition,
so every world used the ordinary `needs_task` fallback. On that fallback task (median over
seeds 0-2 of per-seed means over 10 worlds, `replays=0`, 96 practice experiences; calibration:
`ceiling_saturated=true`, `ceiling_separates_controls=false`, `floor=false`):

| arm | score | gap vs sf_i0 | interpretation |
|---|---|---|---|
| sf_i0 | 0.5083 | 0.0 | marked control (existing SF), equal to ceiling |
| replan | 0.5083 | 0.0 | equal to ceiling; inconclusive (< 0.2) |
| oracle (ceiling) | 0.5083 | 0.0 | privileged; **ceiling-saturated** (oracle - best control = 0.0 < 0.2) |
| weighted_plan (need-aware) | 0.5058 | +0.0025 | within < 0.2 of ceiling; inconclusive |
| fixed | 0.5058 | +0.0025 | within < 0.2 of ceiling; inconclusive |

Question 1 is **inconclusive because the task is saturated at the oracle ceiling**: every
learned arm is within < 0.2 of the true-rule ceiling (0.5083), and the ceiling is 0.5083 < 1 only
because no policy can reach the absolute score 1; `oracle < 1` does not mean unsaturated. No
negative or capacity conclusion about SF vs `weighted_plan` can be drawn, and the coupled-task
generator found no coupled task on `val` (0/10). A non-saturated task (where
`oracle - best_control >= 0.2`) must be pre-registered before claiming an advantage or a
negative result. Costs remain separated: SF stores 53248 table cells / 607871 bytes,
`weighted_plan`/`fixed` store 0; main SF prep/solve costs are in the budget row below and
per-arm CPU/nodes/memory fields in the JSON.

**Questions 2-3 — one budget and non-blocking decisions.** `BudgetSFJob` runs preparation,
SF table solve and GPI under one per-tick node budget; `sf_budget` needs source always answers
a need choice each tick (fallback `weighted_plan` until ready) from the leftover tick budget.

| check | value |
|---|---|
| budgeted job completion (per world, median over seeds; seeds repeat deterministically) | ticks 5593, total nodes 89479.4 = prep 12296.2 + solve 73087.2 + GPI 4096 + update 0 |
| max nodes in any tick / budget | 16 / 16; `budget_ok` 30/30, `equal_tables` 30/30, `equal_policy` 30/30 |
| job CPU breakdown (us, r2 run, not citable) | prep 214248.8, solve 59425.4, GPI 34080.9, update 0.0 |
| job memory | 53248 cells, 607871 bytes |
| `sf_budget` needs run | score 0.5058, alive 0.0633, failures 59.4, refills 59.7, experiences 96, replays 0, updates 0, fallback_ticks 120, prep_nodes 1879.8, solve/GPI/update nodes 0 (still preparing), max tick 16/16, nodes max 12, combined max 16, act CPU 151658.8 us |
| per-seed (all seeds) | seed 0/1/2 budget job identical (deterministic job; no seed-dependent input); needs score 0.5058 each, combined max 16 each |

Non-blocking is shown by: every needs tick returned and applied a decision within `BUDGET`
(combined path+SF max 16, fallback ticks 120 while the job is still in preparation), and the
standalone budgeted job completed exactly the unlimited tables/policies over 5593 ticks.
(Existing I0 `Thinker.decide` retains its documented `None` wait action when a search is
unfinished; the needs source never blocks.)

**Question 4 — consistency after knowledge change.** Re-observing the same 96 practice pairs
under `changed_world` after starting a partial budgeted job invalidated and restarted it from
the current model, over multiple ticks:

| check | value |
|---|---|
| rows (worlds x seeds) | 30 |
| partial_before / invalidated / multi_tick | 30/30 / 30/30 / 30/30 |
| budget_ok / equal_tables / equal_policy | 30/30 / 30/30 / 30/30 |
| invalidations per run median | 47.5 (one restart per changed stored result) |
| update nodes per run median | 47.5 (one update node per restart, all charged under budget) |
| update CPU per run median (us, not citable) | 210.7 |
| ticks to completion after refresh median | 5486 |
| experiences / replays / updates | 96 / 0 / 4096-state table rebuild; discarded partial work charged to update/prep and timed |

All runs finish; the refreshed tables and GPI policy equal a fresh model solve/policy exactly,
and no tick exceeded the budget. Per-world/per-seed raw rows are emitted by the manifest
extraction script (the consistency summary has `all_true=true`).

**Question 5 — scaling and one local representation.** Full exact SF tables grow with
`max_level` (states `256*(L+1)^2`, cells `13*states`, JSON bytes); the single local
representation `TruncatedLocalPolicy` (horizon 8, on-demand GPI, no stored SF table, only a
small visited-state action cache) is compared on the same base task, worlds and seeds:

| max_level | states | table cells | state bytes | solve nodes | prep CPU us | solve CPU us | full score | local score | weighted_plan | oracle | local work | local cache cells | full CPU us | local CPU us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1024 | 13312 | 57385 | 19586 | 316572.6 | 17533.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 211.2 | 3.3 | 829.3 | 1126.3 |
| 2 | 2304 | 29952 | 292568.4 | 41793.6 | 311823.3 | 37564.7 | 0.2558 | 0.2558 | 0.2538 | 0.2558 | 275.2 | 4.3 | 836.9 | 1214.2 |
| 3 | 4096 | 53248 | 607871 | 73087.2 | 325296.3 | 66082.2 | 0.5088 | 0.5088 | 0.5067 | 0.5088 | 390.4 | 6.1 | 849.4 | 1359.9 |
| 4 | 6400 | 83200 | 1031172 | 113480.4 | 341958.6 | 103383.0 | 0.7558 | 0.7558 | 0.7554 | 0.7563 | 633.6 | 9.9 | 857.7 | 1646.7 |

(medians over seeds 0-2 of per-world means, 10 worlds; per-seed rows are in the JSON and are
identical across seeds here because the compared policies are deterministic once the frozen
model is fixed; timings not citable). Calibration per level: `ceiling_saturated=true` and
`ceiling_separates_controls=false` at every level; **L=1 is a floor** (`floor=true`, oracle and
all arms 0.0000) and L=2-4 are saturated at the oracle ceiling (best control within 0.0004 of
oracle). Therefore **no quality conclusion** is possible for full vs local vs weighted_plan at
any level; a non-saturated task is needed. Costs and memory are still measured: full
cells/bytes/solve nodes/CPU grow steadily with state count (cells ~13x states, bytes ~16x
states from L=1 to L=4), while the local policy stores no SF table (only 3.3-9.9 cached action
cells for ~120 visited ticks) and pays more per-action CPU at higher levels (1126 -> 1647 us
vs full 829 -> 858 us, not citable); its score equality with full is at the saturated ceiling
and is not evidence of equal quality.

### Research validity (after)

| # | Answer |
|---|---|
| 0-1 | Mechanism questions 2-4 answered positively: one-budget job matches unlimited tables/policy 30/30 within 16 nodes/tick (update accounting fixed: 47.5 update nodes and 210.7 us update CPU per consistency run); needs decision returns action every tick within budget (fallback while preparing); partial jobs invalidated and refreshed exactly 30/30 multi-tick. Q1 is **inconclusive/ceiling-saturated**: coupled generator found 0/10 val worlds and fallback task has oracle 0.5083 with best control equal to oracle (`ceiling_saturated=true`, `ceiling_separates_controls=false`); no negative/capacity conclusion about SF vs weighted_plan is drawn. Q5 quality is also ceiling-saturated (and L=1 floor), so no full-vs-local quality conclusion; only cost/memory scaling is shown. |
| 2-3 | No oracle in residents; oracle marked privileged true-rule ceiling; `test` refused; coupled selection uses true rules only as task definition, fallback base task; strong controls fixed, weighted_plan, replan, full SF and local SF; same worlds/seed/practice/ticks/budget. |
| 4-5 | Q1 and Q5 cells are saturated at the true-rule oracle (L=1 also floor), so all <0.2 score ties are inconclusive, not evidence for SF or local-vs-full; calibration reports `ceiling_saturated`, `ceiling_separates_controls`, `floor` (an `oracle < 1` check alone is insufficient). Budget cap exact 16; costs separated per arm and per phase; per-seed rows in JSON and summary. |
| 6-8 | `val` worlds 0-9, seeds 0-2, changed-rule observations, no `test`/new family; scaling only in max_level (BITS fixed 8); timings not citable, RSS shared-process; lifelong cost is one stream with no reset and invalidation; update restarts charged and timed. |
| 9 | Next smallest test: pre-register a non-saturated task (where oracle separates from the best control by >= 0.2) and rebuild/fix the coupled-task generator (or explicitly construct a coupled world) because 0/10 were found; keep one-budget/invalidation/local representation as working pieces; do not run score tuning on `test`. |
