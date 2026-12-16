# SF compare: full SF vs local SF vs strong simple planner (`val`, not citable)

NEW `val` experiment on the existing non-saturated hidden need-weight switch needs family
from the `lcsf` section of [`screening-latent-cause.md`](screening-latent-cause.md)
(`#163` base). Existing results, commands, thresholds and manifests are unchanged.
`test` is refused before any setup or output (API and CLI). Raw JSON stays outside git
at `lab/runs/sf-compare-val.json` (normal run); command, settings, commit/dirty flag,
seeds and per-world rows are in the
[manifest](../results/skill/sf-compare-val-manifest.txt).

## Design (registered before the run)

### Question and difference from existing experiments

Question: on the existing hidden 4-tick need-weight switch family where the strong simple
controls (`weighted_plan`, `replan`) stay below the marked true-rule optimum by >= 0.2, does
full successor-feature (SF) policy use beat local SF (`TruncatedLocalPolicy`, horizon 8, no
stored SF table) or the strong simple planners by the practical threshold 0.2; what share
of decisions actually comes from an SF policy versus fallback in the budgeted full-SF arm
(fallback is NOT SF); what are tick success against the marked optimum, whole-structure
memory bytes, CPU mean/p95/max and per-tick budget; and does the result keep SF as an
experimental mechanism or remove it from the default resident configuration? It differs
from:

- `lab/skill_latent_life.py` `evaluate_lcsf` / the `lcsf` section of
  [`screening-latent-cause.md`](screening-latent-cause.md): that pilot used 4 worlds x 2
  seeds, reported quality/memory/usage with parallel shared timings, and had no registered
  keep/remove decision, no tick success/optimum fields, no CPU p95, no per-world spread
  and bootstrap intervals for the comparison.
- `lab/skill_sf_i0.py` `evaluate_sf2` / [`screening-sf-i0.md`](screening-sf-i0.md): the
  sf2 coupled-task search found 0/10 coupled worlds and fell back to a ceiling-saturated
  task, so it could not compare full/local SF with strong simple controls.
- `lab/skill_sf.py`, [`screening-successor-features.md`](screening-successor-features.md),
  [`screening-sf-dynamic.md`](screening-sf-dynamic.md) and
  [`screening-sf-integration.md`](screening-sf-integration.md): earlier N1 SF transfer,
  dynamic weights and integration pilots, not this decisive full/local/strong-planner
  comparison with fallback accounting and a default-configuration decision.
- `lab/skill_sf_literature.py` and [`screening-sf-diagnostics.md`](screening-sf-diagnostics.md):
  learned-feature diagnostics; SF feature discovery stays deferred and untouched.

The task family is reused exactly from the lcsf section: N1 needs task with hidden need
weights alternating `W_BEFORE=(0,1,0)` and `W_AFTER=(0,0,1)` every `period=4` ticks over
240 ticks, `max_level=2`, 96 clean practice observations, frozen `FeatureModelAgent` seed 0
shared by all learned arms, hidden schedule never given to a learner. The lcsf pilot saw
marked `oracle` 0.5 versus best simple control 0.2542 (gap 0.2458 >= 0.2, not floor, not
ceiling-saturated), so this family is non-saturated and suitable.

### Literature actually read this round

- Barreto et al., *Successor Features for Transfer in Reinforcement Learning*,
  https://arxiv.org/abs/1606.05312 (abs fetched 2026-12-16; NIPS 2017): the abstract
  states the framework covers tasks where "the reward function changes between tasks but
  the environment's dynamics remain the same" and rests on successor features, "a value
  function representation that decouples the dynamics of the environment from the rewards",
  and generalized policy improvement, "a generalization of dynamic programming's policy
  improvement operation that considers a set of policies rather than a single one"; it
  "provides performance guarantees for the transferred policy even before any learning has
  taken place." This motivates reusing one SF solve across weight changes and comparing
  against simple controls.
- Barreto et al., *Transfer in Deep Reinforcement Learning Using Successor Features and
  Generalised Policy Improvement*, https://arxiv.org/abs/1901.10964 (abs fetched
  2026-12-16; ICML 2018): the abstract relaxes the linear-combination constraint and
  extends "the theoretical guarantees supporting the framework ... to any set of tasks
  that only differ in the reward function", and shows reward functions can serve as
  features for future tasks. No other external source was fetched this round; no claim
  depends on unread papers. The local truncated horizon and the simple planners are our
  existing main controls, not new literature mechanisms.

### One simplest mechanism and controls

No new learning, planning or SF mechanism is added. The experiment reuses existing
`lab/skill_latent_life.py` (`_LCSFSource`, `_fit_lcsf_model`, `_diagnostic_solve_full`,
`_lcsf_layers`, `_LCSFSource`'s `TruncatedLocalPolicy` local arm), `lab/skill_sf.py`
(`TruncatedLocalPolicy`, `gpi_policy`, `value_layers`, `weighted_plan_target`),
`lab/skill_sf_i0.py` (`_model_bundle`, `BudgetSFJob`/`_SFManager`) and the shared frozen
`FeatureModelAgent`; components share the same 96 practice observations, fitted model and
consequence bundle/next-state features within a world instead of rebuilding separate
algorithms, while compared arms are isolated runs on the same data. New code is limited
to measurement/statistics and a new `sf-compare` suite/function plus tests.

Arms (all existing, same worlds/seeds/task/schedule/ticks/budget):
- `full_sf`: pre-solved exact SF tables and GPI need policy (existing SF reference; SF
  policy used on every tick, fallback 0).
- `local_sf`: existing `TruncatedLocalPolicy` horizon 8, on-demand local GPI, no stored SF
  table (local SF policy used on every tick, fallback 0).
- `lcsf`: existing budgeted latent-context cache manager stepping `BudgetSFJob` within the
  per-tick node budget; this arm measures real exact-SF ticks versus cheap weight-aware
  fallback ticks, and fallback ticks are not attributed to SF.
- `weighted_plan`: existing strong simple weight-aware deadline planner; `replan`: existing
  strong simple from-scratch finite-horizon scalar DP re-solved on detected weight change.
- `oracle`: marked privileged true-rule scheduled finite-horizon DP ceiling
  (`privileged=true`, evaluation only, never a resident).

Settings and criteria are fixed before the run and not changed after results:
- `val` worlds 0-9, seeds 0-1 (20 rows per arm; per-world/per-seed rows in JSON), practice
  96, ticks 240, `max_level=2`, per-tick node budget 512, period 4, cache/weight caps 4/4,
  `replays=0`, `test` refused. Seeds repeat deterministic policies; the main uncertainty
  axis is the 10 `val` worlds.
- Quality: in this one-hot-weight family the per-tick weighted reward is 0 or 1, so
  `success_rate` is the mean tick reward (equal to `score`), `success_ticks` its count,
  `alive`/`failures`/`refills` are reported; the marked true-rule `oracle` score per world
  is the optimum, with `optimality_gap = oracle - arm` and `optimality_ratio = arm/oracle`.
  Practical rule: differences < 0.2 are inconclusive; a claim needs >= 0.2 on the summary
  median of per-seed means, and the paired per-world difference with bootstrap 95% CI is
  reported separately so practical-threshold failure is not confused with statistical
  uncertainty. Only 10 worlds/2 seeds are run; no significance claim beyond their spread.
- Usage: report `sf_used_ticks`, `fallback_ticks`, `simple_planner_ticks`, `oracle_ticks`
  and `unaccounted_ticks == 0`; `full_sf`/`local_sf` must use SF/local policy on all 240
  ticks with 0 fallback; `lcsf` exact SF ticks plus fallback ticks must equal 240, fallback
  ticks are not SF; `weighted_plan`/`replan` decisions are simple-planner ticks, not SF.
- Costs: report experiences, replays, model updates, weight changes, memory cells and
  whole-structure `memory_bytes` (pickle protocol 4, existing definition), one-time
  model/prepare/solve/policy/revalue CPU, per-tick `cpu_us_mean`/`cpu_us_p95`/`cpu_us_max`
  and total `act_cpu_us`, plus `budget`, `budget_nodes_max` and `budget_ok`
  (`budget_nodes_max <= budget` on every row). Timings measured under shared or parallel
  load are marked non-citable; independent worlds may be run in parallel to get quality
  and memory, and any timing conclusions from a shared host remain non-citable.

Decisions the results will change (written before running):
1. **Full SF default decision.** If `full_sf` beats the best strong simple control
   (`max(weighted_plan, replan)`) by >= 0.2 in score with exact SF on 240/240 ticks and
   without a wide/contradicting CI, keep full SF as a candidate component for default
   resident integration with its stated memory/CPU cost. Otherwise (loss, tie within 0.2,
   or full SF not >= 0.2 above best simple control), do NOT require full SF in the default
   resident configuration and record explicitly: full SF remains an experimental
   mechanism, not required from the basic resident.
2. **Local SF decision.** If `full_sf` has no >= 0.2 benefit over the best simple control,
   no SF variant is required regardless of local memory. Otherwise/local as an independent
   candidate: if `local_sf` is within < 0.2 of `full_sf` quality and its `memory_bytes` is
   <= 0.5 of `full_sf` (and local is not >= 0.2 below the best simple control), keep local
   SF as the lighter SF candidate; if local loses >= 0.2 to `full_sf` or to the best simple
   control, do not keep local SF.
3. **Budgeted arm/fallback decision.** Any arm with `budget_ok=false`, wrong
   `unaccounted_ticks`, or a budgeted `lcsf` gain that is fallback-dominated (exact SF use
   small and fallback ticks carrying the score) does not support SF: fallback is not SF
   and its score is not attributed to SF.
4. **Negative/inconclusive outcome.** A negative or inconclusive result is acceptable and
   is reported as such (write explicitly the full-SF experimental-mechanism statement when
   the default decision is negative); never tune on `test`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: one decisive, pre-registered `val` comparison of full SF vs local SF vs strong simple planners on the existing non-saturated lcsf family, with 10 worlds x 2 seeds, explicit SF-policy vs fallback tick accounting, tick success/optimum, memory bytes, CPU mean/p95/max, budget checks, per-world spread/bootstrap CIs, and an explicit keep-experimental vs remove-from-default decision. Cheap relative to another mechanism series and resolves the owner's full-SF priority question; no new mechanism is built. |
| 1 | Claim limited to this 8-bit N1 `val` hidden 4-tick weight-switch family (worlds 0-9, seeds 0-1, 240 ticks, level 2, budget 512, frozen model seed 0, 0.2 rule). Does not show general intelligence, `test`, architecture selection beyond keeping/removing these candidate mechanisms from the default config, feature discovery, or a lifelong full-I0 task stream. |
| 2 | Shortcuts/leakage: learners see only items/levels/actions and scalar reward; no phase/schedule/change-tick/rule/oracle label reaches any learner; `oracle` is marked privileged true-rule scheduled DP (evaluation only); `test` refused in API and CLI before output; shared frozen model uses only practice observations; no curiosity reward. |
| 3 | Strong controls: existing `weighted_plan` need-aware deadline planner, from-scratch `replan` DP, pre-solved `full_sf`, existing `local_sf` truncated horizon-8 policy, budgeted `lcsf`, and marked `oracle`; all share worlds, practice observations, task, weights schedule, ticks and budget. Components reuse existing main algorithms and shared consequence bundle rather than parallel implementations. |
| 4 | Discriminating difficulty: family is non-saturated by the lcsf pilot (marked oracle 0.5, best simple control 0.2542, gap 0.2458 >= 0.2, oracle not floor/not 1); any difference < 0.2 is inconclusive, so tied arms are not ranked; saturation/floor flags are recomputed per cell and reported. Practical-threshold gaps are reported separately from statistical uncertainty (per-world spread and bootstrap 95% CI over 10 worlds). |
| 5 | Fair comparison: same 96 clean practice observations, frozen model seed 0, task, action set, ticks, hidden schedule and per-tick budget; experiences, replays=0, model updates, weight changes, SF/local/fallback/planner oracle ticks, cells/bytes, one-time model/prep/solve/policy/revalue CPU, per-tick CPU mean/p95/max and nodes/budget are separate; oracle pays 0 experiences and is marked. Timings under shared load are not citable. |
| 6 | Generalization: held out `val` worlds 0-9, seeds 0-1 (rollout seeds; deterministic policies repeat), and the hidden weight schedule changes within each run; no `test`, no new task family or feature discovery. Seeds are not model seeds (one deterministic frozen model per world). |
| 7 | Outcomes/uncertainty: raw per-world/per-seed rows and per-seed summary in JSON; per-world spread (mean/min/max across seeds) and deterministic bootstrap 95% CI over worlds for each arm and key paired differences; all runs complete; differences < 0.2 inconclusive; practical threshold vs statistical uncertainty separated; timings not citable if shared. |
| 8 | Lifelong cost: one continuous needs-phase stream per run with no resets; full vs local memory in bytes, per-tick CPU distribution and node budget, exact-SF vs fallback ticks and one-time preparation/solve cost reported; limits: toy needs phase, no full I0 task stream, single deterministic model seed, no model-seed uncertainty, weights schedule fixed. |
| 9 | Next smallest test: if full SF shows no >= 0.2 benefit and local SF is within 0.2 of full with lower bytes, keep local SF only as a lighter optional/experimental candidate and stop adding full-SF variants; next test would be local SF/fallback under a resident integration or a predictive weight-change learner only if a new question is registered. If full SF clears >= 0.2 over simple controls with a consistent CI, next smallest test is the same comparison in one shared uninterrupted resident life with measured memory/CPU budgets. Do not run `test`. |

## Results on `val` (from the JSON-derived printout)

Run 2026-12-16 inside the read-only fast-gate container, `val` only, image
`python:3.13.18-slim` (Python 3.13.18), base commit `2ceae59` with the uncommitted
task changes (`dirty: yes`; screening, not final citable proof). Settings exactly as
registered: worlds 0-9, seeds 0-1, practice 96, ticks 240, `max_level=2`, budget 512,
period 4, cache/weight caps 4/4, 120 rows, `replays=0`, `test` refused. Raw JSON is not
archived (read-only gate container); command, extraction script, per-seed rows and
per-world deterministic rows are in the
[manifest](../results/skill/sf-compare-val-manifest.txt). The two extraction re-runs
produced identical scores/usage/state and only timing jitter. Timings ran with two
parallel world workers on a shared container and are **not citable**.

### Quality, usage and budget (median over seeds 0-1 of per-seed means over 10 worlds)

In this one-hot-weight family `score` equals `success_rate` (mean tick reward); the marked
privileged true-rule `oracle` is the constrained optimum. All learned arms (`weighted_plan`,
`replan`, `full_sf`, `local_sf`, `lcsf`) have the same quality on this family: score
0.2545833 (success_ticks 61.1/240), alive 0.0041667, failures 120.5-119.9, refills 119.8-119.9;
`oracle` is 0.5 (120/240 success ticks). Differences among learned arms are exactly 0.0 on every
world/seed (practical gap 0.0 < 0.2; paired-world CI [0, 0]) and the gap to `oracle` is
-0.2454167 (CI [-0.24583, -0.24458], excludes 0; optimality ratio 0.5092), i.e. all learned
arms miss the practical optimum by > 0.2.

| arm | score = success_rate | success_ticks | alive | failures | refills | exp | repl | model_updates | weight_changes | sf_used_ticks | fallback_ticks | simple_planner_ticks | oracle_ticks | unaccounted | budget_max | budget_ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weighted_plan | 0.2545833 | 61.1 | 0.0041667 | 120.5 | 119.8 | 96 | 0 | 96 | 59 | 0 | 0 | 240 | 0 | 0 | 0 | all |
| replan | 0.2545833 | 61.1 | 0.0041667 | 119.9 | 119.9 | 96 | 0 | 96 | 59 | 0 | 0 | 240 | 0 | 0 | 0 | all |
| full_sf | 0.2545833 | 61.1 | 0.0041667 | 120.5 | 119.8 | 96 | 0 | 96 | 59 | 240.0 | 0.0 | 0 | 0 | 0 | 0 | all |
| local_sf | 0.2545833 | 61.1 | 0.0041667 | 120.5 | 119.8 | 96 | 0 | 96 | 59 | 240.0 | 0.0 | 0 | 0 | 0 | 0 | all |
| lcsf (budgeted) | 0.2545833 | 61.1 | 0.0041667 | 120.5 | 119.8 | 96 | 0 | 96 | 59 | 25.6 | 214.4 | 0 | 0 | 0 | <=512 (max 512) | all |
| oracle (marked ceiling) | 0.5 | 120.0 | 0.0041667 | 119.9 | 119.9 | 0 | 0 | 0 | 59 | 0 | 0 | 0 | 240 | 0 | 0 | all |

Usage accounting is exact on all 120 rows (`policy_ticks_accounted=true`,
`unaccounted_ticks=0`): `full_sf` and `local_sf` use their SF/local policy on 240/240 ticks
with 0 fallback; `lcsf` uses exact SF on only 25.6/240 ticks (10.67%) and the weight-aware
fallback on 214.4/240 (89.33%) — per world exact SF ticks are 0 except world 3 (124/116) and
world 9 (132/108) — and its fallback-dominated 0.2545833 is **not** attributed to SF;
`weighted_plan`/`replan` are simple-planner ticks and `oracle` is the marked ceiling, not SF.
All learned rows experience 96 practice observations, 0 replays, 96 model updates and 59
tracked weight changes; `oracle` has 0 experiences and 0 model updates, `privileged` only for
`oracle`; every per-tick node audit is within `budget=512` and `budget_ok=true` on all 120 rows.

### Memory, one-time cost and per-tick CPU (medians over seeds of means over 10 worlds)

Memory is whole-structure serialized bytes (pickle protocol 4, existing definition); CPU
values are microseconds; `act_cpu_us` is total per-run decision CPU over 240 ticks, while
`cpu_us_mean/p95/max` are per-tick; `model_cpu_us` is the shared 96-pair model fit (the
`oracle` row shares that harness bookkeeping value but is privileged and does not learn).
All timings are shared/parallel-container values and **not citable**.

| arm | memory_bytes | memory_cells | table_cells | local_cells | local_calls | local_work | solve_nodes | cpu_mean_us | cpu_p95_us | cpu_max_us | act_cpu_us | model_cpu_us | prep_cpu_us | solve_cpu_us | policy_cpu_us | revalue_cpu_us | initial_policy_cpu_us | oracle_build_cpu_us |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weighted_plan | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 30.27199 | 24.0764 | 846.29145 | 7265.27695 | 6722.1109 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| replan | 63938.2 | 552960.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 15196.56927 | 97074.3131 | 121987.15 | 3647176.6247 | 6722.1109 | 181387.4964 | 0.0 | 0.0 | 3761600.04815 | 122219.50495 | 0.0 |
| full_sf | 343015.1 | 29952.0 | 29952.0 | 0.0 | 0.0 | 0.0 | 41793.6 | 4258.10211 | 18137.6803 | 20162.70885 | 1021944.50695 | 6722.1109 | 181387.4964 | 26842.5973 | 0.0 | 1014610.1647 | 17315.695 | 0.0 |
| local_sf | 55081.3 | 4.2 | 0.0 | 4.2 | 240.0 | 15155.2 | 0.0 | 71.80468 | 68.34005 | 887.06095 | 17233.12395 | 6722.1109 | 181387.4964 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| lcsf (budgeted) | 367313.7 | 6912.0 | 5990.4 | 0.0 | 0.0 | 0.0 | 109433.5 | 2815.62945 | 5938.1601 | 28356.2848 | 675751.06725 | 6722.1109 | 0.0 | 656818.99315 | 3299.2371 | 0.0 | 0.0 | 0.0 |
| oracle (marked ceil.) | 611535.1 | 552960.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 26.09429 | 18.9014 | 829.11115 | 6262.62845 | 6722.1109 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 771959.769 |

`full_sf` stores 343,015.1 bytes (29,952 cells, 1 consequence build, 60 policy builds) and
pays 181,387.5 us shared prep, 26,842.6 us table solve (41,793.6 solve nodes), 17,315.7 us
initial GPI and 1,014,610.2 us on-change GPI revaluation; `local_sf` stores 55,081.3 bytes
(4.2 cached action cells, 240 calls, 15,155.2 simulated steps; 0 table, 0 table solve;
ratio 0.16058 = 83.94% fewer bytes than full) and its 240 decisions cost 17,233.1 us total
(71.8 us/tick mean, 68.3 us p95, 887.1 us max); `weighted_plan` stores 0 bytes and costs
7,265.3 us total (30.3 us/tick mean) while tying the SF arms. `lcsf` whole-manager state is
367,313.7 bytes (6,912 cells, 1 cache entry, 0.4 cached policy weights) and its budgeted job
costs 656,819.0 us solve plus 3,299.2 us policy CPU with per-tick combined nodes capped at
512. `replan` stores 63,938.2 bytes (552,960 state layers) and costs 3,647,176.6 us act CPU
(15,196.6 us/tick mean, 97,074.3 us p95, 121,987.2 us max) because of repeated DP re-solves.
`oracle` stores 611,535.1 bytes (552,960 layers) and pays 771,959.8 us true-rule layer build,
marked privileged.

### Per-seed rows and uncertainty (separate from the 0.2 practical threshold)

Per-seed mean over 10 worlds (seeds 0 and 1; deterministic policies repeat in score/usage/
memory except timing and tiny `lcsf` serialized-state offsets):

| arm | seed | score | success_ticks | memory_bytes | memory_cells | sf_used_ticks | fallback_ticks | cpu_mean_us | cpu_p95_us | cpu_max_us | act_cpu_us |
|---|---|---|---|---|---|---|---|---|---|---|
| weighted_plan | 0 | 0.2545833 | 61.1 | 0.0 | 0.0 | 0.0 | 0.0 | 30.33286 | 23.4009 | 857.1413 | 7279.886 |
| weighted_plan | 1 | 0.2545833 | 61.1 | 0.0 | 0.0 | 0.0 | 0.0 | 30.21112 | 24.7519 | 835.4416 | 7250.6679 |
| replan | 0 | 0.2545833 | 61.1 | 63938.2 | 552960.0 | 0.0 | 0.0 | 15188.46849 | 97016.8168 | 121677.2243 | 3645232.4369 |
| replan | 1 | 0.2545833 | 61.1 | 63938.2 | 552960.0 | 0.0 | 0.0 | 15204.67005 | 97131.8094 | 122297.0757 | 3649120.8125 |
| full_sf | 0 | 0.2545833 | 61.1 | 343015.1 | 29952.0 | 240.0 | 0.0 | 4190.39703 | 17151.4464 | 18818.7941 | 1005695.287 |
| full_sf | 1 | 0.2545833 | 61.1 | 343015.1 | 29952.0 | 240.0 | 0.0 | 4325.8072 | 19123.9142 | 21506.6236 | 1038193.7269 |
| local_sf | 0 | 0.2545833 | 61.1 | 55081.3 | 4.2 | 240.0 | 0.0 | 71.62261 | 67.5476 | 886.8352 | 17189.427 |
| local_sf | 1 | 0.2545833 | 61.1 | 55081.3 | 4.2 | 240.0 | 0.0 | 71.98675 | 69.1325 | 887.2867 | 17276.8209 |
| lcsf | 0 | 0.2545833 | 61.1 | 367313.7 | 6912.0 | 25.6 | 214.4 | 2807.53257 | 5908.5668 | 28450.9203 | 673807.8176 |
| lcsf | 1 | 0.2545833 | 61.1 | 367292.7 | 6912.0 | 25.6 | 214.4 | 2823.72632 | 5967.7534 | 28261.6493 | 677694.3169 |
| oracle (marked) | 0 | 0.5 | 120.0 | 611535.1 | 552960.0 | 0.0 | 0.0 | 26.08707 | 18.9714 | 828.3616 | 6260.8956 |
| oracle (marked) | 1 | 0.5 | 120.0 | 611535.1 | 552960.0 | 0.0 | 0.0 | 26.10151 | 18.8314 | 829.8607 | 6264.3613 |

Per-world spread and intervals (bootstrap over 10 `val` worlds, 1000 draws, paired for
differences): every learned arm has world-mean min 0.25, median 0.2541667, max 0.2583333,
std 0.0023652, 95% CI [0.2533333, 0.2558333]; marked `oracle` has min 0.4958333, median 0.5,
max 0.5041667, std 0.0027778, 95% CI [0.4983333, 0.5016667]. Paired differences among all
learned arms are 0.0 (CI [0,0]) on all 10 worlds; learned minus `oracle` is -0.2454167
(95% CI [-0.2458333, -0.2445833], excludes zero). Distinguishing the two questions: the
practical 0.2 threshold fails both for SF vs best simple planner (gap 0.0 < 0.2) and for
every learned arm vs optimum (gap 0.2454 > 0.2); statistically the learned-vs-simple
difference is exactly 0 in this sample (no observed uncertainty on these 10 worlds), while
the gap to the optimum is also outside sampling uncertainty but says nothing about a wider
world/model family (one frozen model seed per world; seeds are not model seeds). Per-world
values (r3 JSON re-extraction): worlds 0,1,2,3,5,7 have learned score 0.2541667 and oracle
0.5 (120 success ticks); world 4 learned 0.25 and oracle 0.4958333 (119 ticks); world 9 learned
0.2541667 and oracle 0.4958333 (119 ticks); worlds 6,8 learned 0.2583333 and oracle 0.5041667
(121 ticks); `lcsf` exact-SF
ticks are nonzero only on world 3 (124 exact/116 fallback) and world 9 (132/108), all other
worlds 0/240; full/local SF use their policy 240/240 on every world. Per-world deterministic
rows are in the manifest.

### Decision (registered rule applied to the JSON)

1. **Full SF default decision: negative.** `full_sf` is 0.0 above the best strong simple
   control (`weighted_plan` 0.2545833 vs `full_sf` 0.2545833; `replan` equal), far below the
   required >= 0.2, even though its exact SF policy was used on 240/240 ticks and its
   measurement/budget checks passed. **Full SF remains an experimental mechanism, not required
   from the basic resident**; do not require it in the default resident configuration.
2. **Local SF decision.** `local_sf` ties `full_sf` (gap 0.0 < 0.2) and uses 55,081.3 vs
   343,015.1 bytes (ratio 0.1606 <= 0.5, `local_lighter_candidate=true`), but because full SF
   has no >= 0.2 benefit over the simple controls, no SF variant is required by the default
   decision; local SF can remain only as a lighter experimental/optional candidate if a new
   question is registered, and no additional full-SF variant series is built.
3. **Budgeted/fallback arm.** `lcsf` respects the 512-node per-tick budget on all rows and its
   exact-SF + fallback ticks sum to 240, but 89.33% of its ticks are cheap fallback (only
   25.6/240 exact SF ticks) and its score equals `weighted_plan` exactly; that score is not
   attributed to SF.
4. **Negative/inconclusive outcome accepted.** On this non-saturated family (`oracle` 0.5 vs
   best simple control 0.2545833, gap 0.2454167 >= 0.2, not floor, not ceiling-saturated) the
   comparison is consistently negative for full/local SF; small differences < 0.2 are
   inconclusive, and here the observed full/local/simple difference is 0.0. No feature discovery
   was added or touched; never tune on `test`.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The decisive `val` comparison answers the owner question: on the existing non-saturated hidden-switch lcsf family, full SF, local SF and both strong simple planners tie at score/success_rate 0.2545833 (61.1/240 success ticks; alive 0.00417; 96 experiences, 0 replays, 59 weight changes; paired learned-arm differences exactly 0.0, CI [0,0], practical gap 0.0 < 0.2), while marked `oracle` reaches 0.5 (120/240 ticks; gap -0.24542, CI [-0.24583,-0.24458], optimality ratio 0.5092; ceiling separates controls >= 0.2, not saturated, not floor). Decision: full SF remains experimental, not required from the basic resident; local SF is only a lighter optional/experimental candidate (bytes ratio 0.1606) and no further full-SF series is added. Does not show general intelligence, `test`, feature discovery, full I0 stream or a wider task/model family. |
| 2-3 | Observation-only boundary held; no phase/schedule/rule/oracle label in learners; `oracle` marked privileged true-rule scheduled DP uses 0 experiences; `test` refused by API and CLI; strong controls existing weighted_plan, from-scratch replan, pre-solved full_sf, local_sf horizon-8 and budgeted lcsf all share worlds/practice/model/task/ticks/budget; components reuse existing main algorithms and shared consequence bundle; mechanism checks true on all 120 rows. |
| 4-5 | Family non-saturated before and after (`oracle 0.5` vs best simple 0.2545833, gap 0.2454167 >= 0.2; `floor=false`, `ceiling_saturated=false`); learned-arm ties (<0.2) inconclusive, not ranked; practical threshold failure separated from statistical uncertainty via per-world spread and bootstrap 95% CI. Fair same 96 observations, frozen model seed 0, task, action set, ticks, hidden schedule, budget=512; experiences/replays/model updates/weight changes, exact SF/fallback/planner/oracle ticks, cells/bytes, model/prep/solve/policy/revalue/initial/oracle-build CPU, per-tick CPU mean/p95/max and budget reported separately; all 120 rows within budget; oracle pays 0 experiences. |
| 6-7 | Held out `val` worlds 0-9, seeds 0-1 (20 rows/arm; deterministic policies repeat; seeds are not model seeds, one frozen model seed per world), hidden weight schedule changes within runs; no `test`, no new task family or feature discovery. Per-seed rows and per-world score/usage rows are above and in the manifest; per-world spread and 1000-draw paired bootstrap CIs reported; all runs completed, no timeouts; timings from parallel workers on a shared container are not citable; base commit 2ceae59 + dirty worktree recorded. |
| 8-9 | One continuous needs-phase stream per run without resets; whole-structure memory bytes and cells, per-tick CPU mean/p95/max, total act CPU, one-time prep/solve/policy/revalue/initial/oracle-build CPU, exact SF vs fallback tick usage and per-tick node budget reported; limits: toy needs phase, no full I0 task stream, single deterministic model seed/world, 10 `val` worlds, fixed hidden weight schedule. Next smallest test (only if a new question is registered): local SF under one shared uninterrupted resident life with explicit memory/CPU budgets; otherwise stop adding full-SF variants; feature discovery stays deferred; never tune on `test`. |

# r2 follow-up: per-arm budget accounting, explicit unbounded/unmeasured labels, separated cost counters (`val`, not citable)

The results above are kept as historical (`r1`); the r2 re-run of the touching `val`
experiment only replaces the instrumentation and fixes the three review findings, without
changing the registered task family, controls, thresholds or `test` refusal. New run
2026-12-16 in the read-only fast-gate container, `python:3.13.18-slim` (Python 3.13.18),
base commit `16ec155` with the uncommitted r2 changes (`dirty: yes`), same settings (`val`
worlds 0-9, seeds 0-1, practice 96, ticks 240, `max_level=2`, budget 512, period 4), 120
rows, `workers=2`; CPU timings remain shared/parallel-container values and **not citable**.
The new JSON-derived values are appended to the manifest. Quality, usage and fallback are
unchanged from the historical section: all five learned arms score/success_rate `0.2545833`
(61.1/240 ticks, alive `0.0041667`, 96 experiences, 0 replays, 96 model updates, 59 weight
changes), `oracle` `0.5` (120 ticks; gap `-0.2454167`, CI `[-0.24583,-0.24458]`, optimality
ratio `0.5092`), and the calibration flags/decision are identical: **full SF remains an
experimental mechanism, not required from the basic resident**; local SF remains only a
lighter optional/experimental candidate (`memory_bytes` 55,081.3 vs full 343,015.1, ratio
`0.1606`; replan 63,938.2; lcsf 367,320.7; weighted_plan 0; oracle 611,535.1 marked).

## 1. Per-arm budget accounting (corrected)

Per-tick budget 512 now counts, for **every** arm: the common path-planner nodes
(`planner_path_nodes`, 480 path calls per run), `replan`'s finite-horizon DP re-solve nodes on
weight changes, `local_sf`'s local policy work (simulated steps) on the tick, `full_sf`'s GPI
policy-rebuild nodes on weight changes, and the budgeted `lcsf` SF job nodes. The earlier
historical table's `budget_max=0 / budget_ok=all` for pre-solved arms was an accounting bug
(it only recorded the iterative `lcsf` branch); it is not used in the r2 conclusion.

| arm | rows over budget | per-tick work max | per_tick_budget_ok | budget_scope | off_tick_work_bounded | off_tick_unbounded_work | off_tick CPU us / nodes (median) | unmeasured_work |
|---|---|---|---|---|---|---|---|---|
| weighted_plan | 0/20 | 17.9 | true | per_tick_decision_work | false | shared_model_fit_off_tick | 8,347.0 / 0 | shared_model_fit_nodes |
| replan | 20/20 | 542,822.4 | false | per_tick_decision_work | false | shared_model_fit_off_tick, bundle_prep_off_tick, initial_planner_dp_off_tick | 312,304.0 / 552,960 | shared_model_fit_nodes, bundle_prep_nodes |
| full_sf | 20/20 | 2,304.0 | false | per_tick_decision_work | false | shared_model_fit_off_tick, bundle_prep_off_tick, sf_table_solve_off_tick, initial_policy_build_off_tick | 234,601.1 / 44,097.6 | shared_model_fit_nodes, bundle_prep_nodes |
| local_sf | 0/20 | 81.9 | true | per_tick_decision_work | false | shared_model_fit_off_tick, bundle_prep_off_tick, initial_policy_build_off_tick | 190,507.0 / 0 | shared_model_fit_nodes, bundle_prep_nodes |
| lcsf | 0/20 | 512.0 | true | per_tick_decision_work | false | shared_model_fit_off_tick, manager_feed_observations_off_tick | 10,143.2 / 0 | shared_model_fit_nodes |
| oracle (marked ceiling) | 0/20 | 17.9 | true | per_tick_decision_work | false | privileged_true_rule_build_off_tick | 770,017.4 / 0 | privileged_true_rule_build_nodes |

Per-row and summary results now carry explicit labels `budget_scope`,
`per_tick_work_measured=true`, `off_tick_work_bounded=false`, `unbounded_work`,
`unmeasured_work`, `off_tick_unbounded_cpu_us` and `off_tick_unbounded_nodes`; the report
also has a per-arm `budget_accounting` block with the same lists, median off-tick CPU/nodes,
rows over budget and separated-cost medians. `mechanism` records
`budget_accounting_present=true`, `budget_columns_consistent=true`,
`budget_components_le_total=true`, `work_labels_present=true`,
`unbounded_work_declared=true`, `separated_cost_counters_present=true`,
`budget_over_budget_arms=["full_sf","replan"]`, and `budget_ok=false` (not all arms fit).
Thus full SF (2,304 nodes on each of 59 weight-change ticks) and the strong DP planner
(replan: up to 542,822.4 nodes on a change tick, 59/240 ticks over budget) both violate the
512-node per-tick budget under honest accounting; `weighted_plan`, `local_sf`, `lcsf` and the
marked `oracle` stay within 512. Off-tick work (shared model fit, bundle prep, SF table
solve, initial policy/DP build, lcsf feed, oracle build) is measured where possible and
explicitly labelled unbounded by the per-tick budget; node counts that are not individually
measured (model-fit nodes, bundle-prep nodes, oracle-build nodes) are named in
`unmeasured_work`. Residual tick CPU is reported as `other_tick_cpu_us = act_cpu_us -
planner_path_cpu_us` (environment apply/tracker/loop overhead not split further).

## 2. Separated cost counters (planner, SF update, policy rebuild)

All values are medians over seeds 0-1 of per-seed means over worlds 0-9 (CPU microseconds,
not citable). Categories are disjoint: **planner** = timed `PlanCache` path planning for all
arms plus `replan`'s scalar DP initial/on-change re-solves (`planner_dp_cpu_us`,
`planner_dp_nodes_total`, `planner_dp_resolves=60`, 1 initial + 59 weight changes);
**SF update** = SF table/consequence preparation/solve/update (`full_sf` off-tick table
solve; `lcsf` prep/solve/update stages); **policy rebuild** = GPI/local policy construction
(`full_sf` initial+on-change GPI, `local_sf` local policy object creation, `lcsf` GPI job
stage + resumable `GPISolve` steps; `replan`'s DP is kept under planner, not double-counted).
`local_policy_eval_cpu_us` separates `local_sf`'s per-tick on-demand local policy work;
`lcsf` additionally reports `manager_feed_cpu_us` 1,796.2,
`manager_advance_cpu_us` 671,329.8 and `manager_other_cpu_us` 13,767.8.

| arm | planner_cpu_us | planner_nodes_total | planner_path_cpu_us | planner_dp_cpu_us | sf_update_cpu_us | sf_update_nodes_total | sf_update_count | policy_rebuild_cpu_us | policy_rebuild_nodes_total | policy_rebuild_count |
|---|---|---|---|---|---|---|---|---|---|
| weighted_plan | 3,067.95 | 48.4 | 3,067.95 | 0.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 |
| replan | 3,727,538.50 | 16,797,591.3 | 3,251.77 | 3,724,286.73 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 |
| full_sf | 3,178.56 | 48.4 | 3,178.56 | 0.0 | 27,019.93 | 41,793.6 | 1 | 1,019,627.04 | 138,240.0 | 60.0 |
| local_sf | 3,033.31 | 48.4 | 3,033.31 | 0.0 | 0.0 | 0.0 | 0 | 221.46 | 0.0 | 60.0 |
| lcsf | 3,255.67 | 48.4 | 3,255.67 | 0.0 | 221,352.19 | 50,333.9 | 1 | 436,209.75 | 59,099.6 | 0.4 |
| oracle (marked) | 3,045.09 | 49.3 | 3,045.09 | 0.0 | 0.0 | 0.0 | 0 | 0.0 | 0.0 | 0.0 |

`local_sf` adds `local_policy_eval_cpu_us=10,830.75` and per-tick local work max 64
(81.9 combined tick work). `full_sf`'s one-time table solve is off-tick (41,793.6 nodes) and
its 60 GPI policy builds cost 1,019,627.04 us; `lcsf`'s separated SF update and policy
rebuild are both inside its budgeted advance (max 512 nodes/tick), while `replan`'s three
costs are dominated by its planner DP (3,727,538.50 us, 16,797,591.3 nodes). Per-tick CPU
mean/p95/max (new instrumented `act_cpu_us` residual after excluding separated heavy phases,
so it now sums to `planner_path_cpu_us + other_tick_cpu_us`, not comparable to the historical
`r1` `act_cpu_us` numbers): `weighted_plan` 37.59/30.81/899.17 us and total 9,020.91 us;
`replan` 41.76/49.01/881.43 and 10,021.61; `full_sf` 39.63/44.27/854.03 and 9,511.24;
`local_sf` 36.97/32.38/854.16 and 8,872.22; `lcsf` 42.20/43.04/862.23 and 10,128.53;
`oracle` 33.21/26.26/849.38 and 7,970.68. Per-seed new counter rows are in the manifest
appendix; old per-seed rows remain historical.

## Research validity (after r2)

- **What it shows:** the corrected budget now covers every comparison arm: `full_sf` and
  `replan` exceed the 512-node per-tick budget on all 20 rows (up to 2,304 and 542,822.4
  nodes/tick, 59/240 weight-change ticks), while `weighted_plan`, `local_sf`, `lcsf` and the
  marked `oracle` stay within; unbounded off-tick work and unmeasured work quantities are
  explicitly labelled per row/summary/report; planner, SF-update and policy-rebuild costs
  have separate CPU/node/count counters. Quality and the registered decision are unchanged
  (learned arms tie at 0.2545833 vs best simple control 0.2545833, gap 0.0 < 0.2; oracle 0.5,
  gap 0.2454 > 0.2; full SF remains experimental, not required from the basic resident).
- **What it does not show:** no new capability, `test`, feature discovery, or a wider
  world/model family; seeds are deterministic rollout seeds (one frozen model seed per
  world), only 10 `val` worlds; timings are parallel/shared-container and non-citable;
  one-time/unmeasured quantities are labelled rather than folded into a claimed exact total;
  old historical numbers in the earlier section are not rewritten.
