# CAL6 difficulty calibration and val screening (`train` calibration, `val` verification)

New experiment document for the I1 continuation: calibrate harder stage-6 detour task levels
so the fresh control is neither at the 100 % ceiling nor at the floor, then freeze the selected
level and verify it on `val`. Existing protocols, thresholds, commands and results in
[i1-protocol.md](i1-protocol.md), [i1-continuation.md](i1-continuation.md) and
[i1-integration.md](i1-integration.md) are unchanged. Only `train` (calibration) and `val`
(verification) are used; `test` is refused by the API and the CLI. The new independent module is
`lab/i1_calibration.py`; it changes neither `lab/i1_life.py` nor existing learning mechanisms.

## Question and relation to existing experiments

Question: which harder detour task level for I1 stage 6 puts the existing fresh resident's
solved rate inside the preferred 0.3-0.8 range (not saturated at 1.0 and not at the floor),
remains reachable by the marked oracle ceiling, and reproduces the existing stage-6 depth-4
variant as a regression control?

Existing stage-6 (`lab/i1_env.py`: `new_problem_world`/`new_problem_tasks`; `lab/i1_life.py`:
`_stage6`; results in `docs/experiments/i1-integration.md` and `i1-continuation.md`) uses only
the depth-4 detour world (`lab/skill.py`: `detour_world`, `lab/skill_tasks.py`:
`detour_tasks`). In the accepted pilot the fresh control solves 100 % of those stage-6 tasks,
which makes the after-life vs fresh comparison ceiling-inconclusive. Earlier single-mechanism
screening `screening-s2-detour.md` introduced `detour_world(depth=4..8)` but did not calibrate
a stage-6 fresh baseline by split. This task is a calibration and interface question, not a new
learning mechanism.

### Sources actually read (2026-12-16)

- Graves, Bellemare, Menick, Munos, Kavukcuoglu, "Automated Curriculum Learning for Neural
  Networks", [arXiv:1704.03003](https://arxiv.org/abs/1704.03003) abstract (the full paper was
  not read). Quoted: "A measure of the amount that the network learns from each data sample is
  provided as a reward signal to a nonstationary multi-armed bandit algorithm, which then
  determines a stochastic syllabus. We consider a range of signals derived from two distinct
  indicators of learning progress: rate of increase in prediction accuracy, and rate of increase
  in network complexity." This supports treating task difficulty as something to select by a
  measured learning/progress signal rather than by a fixed guess; it is not claimed as a tested
  mechanism here.
- `docs/experiments/research-validity.md` (checklist, local file read): a saturated task cannot
  compare architectures and "not applicable because the baseline is saturated" is inconclusive,
  not negative.
- No other external source was read; other literature is not cited.

## Selected mechanism, interface and controls

One simplest mechanism: keep the existing task and resident code, and select task parameters
(environment depth/blocks) by calibration on `train`. `lab/i1_calibration.py` defines registered
levels built from existing generators:

- `control4` (regression control): family `detour`, depth 4, blocks 1; `task_world` and
  `tasks_for_level` return exactly `i1_env.new_problem_world` and
  `i1_env.new_problem_tasks` (`detour_world(split, index, 4)` and
  `detour_tasks(split, index, 4, count)`).
- `detour5`, `detour6`, `detour7`, `detour8`: family `detour`, existing `detour_world` depth
  5..8. For these harder levels, existing outside-practice `detour_tasks` are kept first and, if
  a world has fewer than `NEW_TASKS`, the list is filled from all verified forced-chain pattern
  states of the new detour world (`_pattern_tasks`, using existing `detour_roles`, `detour_ops`,
  `shortest_path`, `chain_bounds`, `all_shortest_paths_detour`). The old-world practice filter is
  deliberately unchanged for `control4`; this expansion is a documented difference of the new
  levels (the new detour world's rules are unseen to both resident and fresh).
- `two_block8`: family `composition`, depth 8, blocks 2; existing `composition_world` and
  `composition_tasks(split, index, 8, count)` (two forced detour gadgets).

Simple integration interface: `task_world(level, split, index)` and
`tasks_for_level(level, split, index, count=NEW_TASKS)` return the environment and stage-6
`Task` list for a level and split (`train`/`val`; `test` refused). `calibrate` runs only on
`train`, `verify` only on `val`, and `screen` runs calibration on `train`, freezes the selected
level, then runs verification on `val` including `control4`.

Controls and budgets: fresh is `i1_life.Resident("resident", world, seed, DEFAULT_COMPONENTS)`
(existing default `TrackedContext`/`I0Agent` transition, the current solution as strong
control) given `NEW_LEARN=64` self-chosen observations via existing `_self_acquire`/
`SelfAcquirer` and evaluated frozen on `NEW_TASKS` tasks by existing `_frozen_rate` with the
existing `TASK_ACTIONS`/`TASK_TICKS`/node budgets (same as stage-6 fresh). `scratch` is the same
fresh transition with zero new experiences (floor control; existing stage-6 `scratch`). The
oracle is the marked evaluation-only ceiling `I0Agent(TrueRules(env), seed)`; it is not an agent
and is excluded from resident claims. `control4` is the regression control (existing world and
tasks must repeat the existing stage-6 fresh 1.0 pilot). `test` is refused by every function and
the CLI.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: gives a calibrated, usable harder stage-6 detour level (or records that none is in 0.3-0.8) so the next stage-6 after-life vs fresh test is not at a 100 % ceiling; small `train` calibration plus `val` screening, worth low compute; not an architecture decision. |
| 1 | Claim: only this controlled 8-bit detour/composition family with the existing default fresh resident and equal 64 self-chosen experiences on `train`/`val`; fresh is not an oracle, oracle is a marked ceiling, no `test`, no general-intelligence or model-selection claim. |
| 2 | Shortcuts/leakage: fresh sees only transition observations, task start/goal and task outcome; no hidden rules, level label, previous life memory or oracle reach it; only the marked oracle uses `TrueRules`; tasks are deterministic seeded and verified by existing forced-chain/detour checks; `test` refused by API and CLI; calibration worlds/seeds never look at `val` and verification never re-tunes. `scratch` and oracle expose trivial solving and unreachable tasks. |
| 3 | Controls: `control4` exact existing world/tasks regression control, strong current default fresh baseline, zero-experience `scratch` floor, marked `TrueRules` oracle ceiling; mechanism tests assert exact control equality, deterministic prefix/count/depth and valid forced chains, actual learning counters, oracle solving, and `test` refusal. |
| 4 | Discriminating difficulty: existing depth 4 fresh is saturated at 100 %; harder levels are tested for a genuine intermediate rate, not floor/ceiling; a level is eligible only when every world has `NEW_TASKS` tasks, all tasks are oracle-reachable and the pooled fresh rate is in 0.3-0.8; differences < 0.2 are inconclusive, and per-world ranges/descriptive intervals are reported. |
| 5 | Fair comparison: same worlds, seeds, task count, 64-experience budget, action/tick/node limits and default components for all levels; calibration `train` and verification `val` are separate; experiences, own/delivered, updates, predictions, replays, CPU and model memory/state bytes are reported apart; shared-host timings are not citable. |
| 6 | Generalization: train worlds/seeds for calibration and separate val worlds for screening; `test` never used; `control4` keeps existing outside-practice tasks, while harder detour levels expand to all verified pattern states (documented limitation) and all levels use new seeded world rules. |
| 7 | Outcomes/uncertainty: per-world/seed raw rows in JSON and rendered tables, pooled rate plus per-seed and per-world min..max ranges and a descriptive Wilson 95 % interval over tasks (world-correlated, not a statistical test); 8 train and 5 val worlds are small and flagged; practical threshold 0.2 is kept apart from statistical uncertainty; negative/inconclusive results are valid. |
| 8 | Lifelong/cost: calibration measures one fresh transition resident per world/seed after 64 own experiences (no episode reset inside the acquisition stream), counters and model state bytes separate; no oracle/privileged component inside the resident; oracle is evaluation-only and marked. |
| 9 | Next smallest test: if a complete level passes on `train`, freeze it and verify on `val`; only then integrate that single level into the existing stage-6 after-life vs fresh comparison. If none passes or val is outside range/uncertain, keep the negative result and inspect task/world variance instead of running a broad matrix. |

## Registered decisions before running (what changes the verdict)

Criteria are fixed here before the final calibration/verification run and will not be changed
after seeing its results:

- **Calibration criterion (train only)**: a level is *complete* when every evaluated train
  world returns `NEW_TASKS=4` tasks; among complete levels, one is in range when its pooled
  fresh solved rate over all train worlds, seeds (0,1,2) and tasks is in [0.30, 0.80]. If one
  or more are in range, `calibrated=true` and select the one whose rate is closest to 0.50 (tie
  by registered level order); otherwise `calibrated=false` and select the complete level closest
  to 0.50 as `best`. Incomplete levels are reported but never selected.
- **Freeze and val verification**: freeze the selected level from train; do not change it after
  seeing `val`. Verification confirms calibration only if the frozen level's pooled fresh rate
  on `val` (5 worlds x seeds 0,1,2) is also in [0.30, 0.80] and every task is oracle-reachable
  with oracle solved rate 1.0. A mismatch outside the range is a recorded negative transfer
  result, not a reason to re-tune on `val`.
- **Oracle reachability**: marked `oracle` is a ceiling, never an agent; if oracle solved rate
  is below 1.0 on any task, reachability/ceiling is interrupted and reported (not hidden). A
  task level with oracle < 1.0 cannot be called calibrated.
- **Floor/ceiling and regression**: `scratch` is a floor control; if scratch is not below fresh
  or fresh is at 1.0, that level is saturated/inconclusive for a learning comparison. `control4`
  must match existing `new_problem_world`/`new_problem_tasks` exactly and reproduce the existing
  stage-6 fresh 1.0 result; a mismatch is a regression failure.
- **Uncertainty vs practical threshold**: differences < 0.2 are inconclusive; per-world ranges
  and the descriptive interval are reported separately from the 0.2 practical threshold. A
  passing rate near 0.3 or 0.8 with wide world spread is marked uncertain, not a precise
  calibration.
- **Safety/validity**: only `train` calibration and `val` verification; `test` refused; no
  oracle/privileged knowledge inside the resident; existing results/thresholds unchanged;
  shared/parallel-host timings are not citable.

## Results on `train` (calibration) and `val` (verification)

Tables below are rendered from the run JSON by `lab.i1_calibration.render_report`; command,
image, commit/dirty and settings are in
[i1-calibration-manifest.txt](../results/i1-calibration-manifest.txt). The JSON stays in
git-ignored `lab/runs/` and is not committed. Run: `train` worlds 0-7 x seeds 0,1,2 and `val`
worlds 0-4 x seeds 0,1,2, `NEW_LEARN=64`, `NEW_TASKS=4`, default fresh components
`("context", "voi")`. All values are deterministic from the JSON; CPU is from a shared host and
is **not citable**. `oracle` is the marked evaluation-only `TrueRules` ceiling and `scratch` is
the zero-experience floor control.

### Train calibration (all levels, fresh vs marked oracle)

| level | family | depth | blocks | runs | tasks | fresh | min..max | oracle | scratch | reachable | complete | in_range | selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control4 | detour | 4 | 1 | 24 | 96 | 1.000 (0.962..1.000) | 1.000..1.000 | 1.000 | 0.010 | yes | yes | no | no |
| detour5 | detour | 5 | 1 | 24 | 96 | 0.958 (0.898..0.984) | 0.000..1.000 | 1.000 | 0.000 | yes | yes | no | no |
| detour6 | detour | 6 | 1 | 24 | 96 | 0.667 (0.568..0.753) | 0.000..1.000 | 1.000 | 0.000 | yes | yes | yes | yes |
| detour7 | detour | 7 | 1 | 24 | 96 | 0.333 (0.247..0.432) | 0.000..1.000 | 1.000 | 0.000 | yes | yes | yes | no |
| detour8 | detour | 8 | 1 | 24 | 48 | 0.083 (0.033..0.196) | 0.000..1.000 | 1.000 | 0.000 | yes | no | no | no |
| two_block8 | composition | 8 | 2 | 24 | 96 | 0.208 (0.139..0.300) | 0.000..1.000 | 1.000 | 0.000 | yes | yes | no | no |

| level | seed | runs | tasks | solved | fresh | min | max |
|---|---|---|---|---|---|---|---|
| control4 | 0 | 8 | 32 | 32 | 1.000 | 1.000 | 1.000 |
| control4 | 1 | 8 | 32 | 32 | 1.000 | 1.000 | 1.000 |
| control4 | 2 | 8 | 32 | 32 | 1.000 | 1.000 | 1.000 |
| detour5 | 0 | 8 | 32 | 32 | 1.000 | 1.000 | 1.000 |
| detour5 | 1 | 8 | 32 | 28 | 0.875 | 0.000 | 1.000 |
| detour5 | 2 | 8 | 32 | 32 | 1.000 | 1.000 | 1.000 |
| detour6 | 0 | 8 | 32 | 28 | 0.875 | 0.000 | 1.000 |
| detour6 | 1 | 8 | 32 | 24 | 0.750 | 0.000 | 1.000 |
| detour6 | 2 | 8 | 32 | 12 | 0.375 | 0.000 | 1.000 |
| detour7 | 0 | 8 | 32 | 12 | 0.375 | 0.000 | 1.000 |
| detour7 | 1 | 8 | 32 | 8 | 0.250 | 0.000 | 1.000 |
| detour7 | 2 | 8 | 32 | 12 | 0.375 | 0.000 | 1.000 |
| detour8 | 0 | 8 | 16 | 2 | 0.125 | 0.000 | 1.000 |
| detour8 | 1 | 8 | 16 | 2 | 0.125 | 0.000 | 1.000 |
| detour8 | 2 | 8 | 16 | 0 | 0.000 | 0.000 | 0.000 |
| two_block8 | 0 | 8 | 32 | 4 | 0.125 | 0.000 | 1.000 |
| two_block8 | 1 | 8 | 32 | 16 | 0.500 | 0.000 | 1.000 |
| two_block8 | 2 | 8 | 32 | 0 | 0.000 | 0.000 | 0.000 |

Calibration result from the JSON: `calibrated=true`, `passing=["detour6", "detour7"]`,
`selected="detour6"` (pooled fresh rate 0.667), `best=null`. Both passing levels are exactly
0.167 from 0.50, so the registered order tie-break selects `detour6`. `detour8` is incomplete
(2 pattern states per world, 48 tasks); `two_block8` is complete but at 0.208, just below the
0.30 floor boundary.

### Val verification (frozen level and regression control)

| level | seed | runs | tasks | solved | fresh | min | max | oracle | scratch |
|---|---|---|---|---|---|---|---|---|---|
| control4 | 0 | 5 | 20 | 20 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| control4 | 1 | 5 | 20 | 20 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| control4 | 2 | 5 | 20 | 20 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| detour6 | 0 | 5 | 20 | 12 | 0.600 | 0.000 | 1.000 | 1.000 | 0.000 |
| detour6 | 1 | 5 | 20 | 8 | 0.400 | 0.000 | 1.000 | 1.000 | 0.000 |
| detour6 | 2 | 5 | 20 | 8 | 0.400 | 0.000 | 1.000 | 1.000 | 0.000 |

| level | seed | world | tasks | solved | fresh | oracle | scratch | exp | own | del | upd | pred | rep | cpu_us | state_bytes | contexts | obs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control4 | 0 | 0 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 60 | 0 | 0 | 14411.2 | 15281 | 1 | 60 |
| control4 | 0 | 1 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 34 | 0 | 0 | 14417.9 | 14234 | 1 | 34 |
| control4 | 0 | 2 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 49 | 0 | 0 | 15070.4 | 14908 | 1 | 49 |
| control4 | 0 | 3 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 54 | 0 | 0 | 14448.1 | 15076 | 1 | 54 |
| control4 | 0 | 4 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 49 | 0 | 0 | 14513.7 | 14874 | 1 | 49 |
| control4 | 1 | 0 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 59 | 0 | 0 | 14518.7 | 15404 | 1 | 59 |
| control4 | 1 | 1 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 52 | 0 | 0 | 14479.4 | 15165 | 1 | 52 |
| control4 | 1 | 2 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 41 | 0 | 0 | 14423.4 | 14670 | 1 | 41 |
| control4 | 1 | 3 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 58 | 0 | 0 | 15287.8 | 15367 | 1 | 58 |
| control4 | 1 | 4 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 38 | 0 | 0 | 14191.7 | 14525 | 1 | 38 |
| control4 | 2 | 0 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 60 | 0 | 0 | 14949.7 | 15437 | 1 | 60 |
| control4 | 2 | 1 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 59 | 0 | 0 | 14493.0 | 15434 | 1 | 59 |
| control4 | 2 | 2 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 52 | 0 | 0 | 14511.3 | 15141 | 1 | 52 |
| control4 | 2 | 3 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 59 | 0 | 0 | 14499.1 | 15434 | 1 | 59 |
| control4 | 2 | 4 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 60 | 0 | 0 | 15077.2 | 15454 | 1 | 60 |
| detour6 | 0 | 0 | 4 | 0 | 0.000 | 1.000 | 0.000 | 64 | 64 | 0 | 64 | 0 | 0 | 67156.7 | 15786 | 1 | 64 |
| detour6 | 0 | 1 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 62 | 0 | 0 | 18826.5 | 15440 | 1 | 62 |
| detour6 | 0 | 2 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 64 | 0 | 0 | 18860.0 | 15548 | 1 | 64 |
| detour6 | 0 | 3 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 60 | 0 | 0 | 18450.7 | 15417 | 1 | 60 |
| detour6 | 0 | 4 | 4 | 0 | 0.000 | 1.000 | 0.000 | 64 | 64 | 0 | 62 | 0 | 0 | 38542.6 | 15440 | 1 | 62 |
| detour6 | 1 | 0 | 4 | 0 | 0.000 | 1.000 | 0.000 | 64 | 64 | 0 | 62 | 0 | 0 | 53041.1 | 15872 | 1 | 62 |
| detour6 | 1 | 1 | 4 | 0 | 0.000 | 1.000 | 0.000 | 64 | 64 | 0 | 60 | 0 | 0 | 36177.8 | 15509 | 1 | 60 |
| detour6 | 1 | 2 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 61 | 0 | 0 | 18459.6 | 15580 | 1 | 61 |
| detour6 | 1 | 3 | 4 | 0 | 0.000 | 1.000 | 0.000 | 64 | 64 | 0 | 39 | 0 | 0 | 29521.2 | 14545 | 1 | 39 |
| detour6 | 1 | 4 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 60 | 0 | 0 | 17839.5 | 15509 | 1 | 60 |
| detour6 | 2 | 0 | 4 | 0 | 0.000 | 1.000 | 0.000 | 64 | 64 | 0 | 63 | 0 | 0 | 27308.0 | 15837 | 1 | 63 |
| detour6 | 2 | 1 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 61 | 0 | 0 | 18665.7 | 15593 | 1 | 61 |
| detour6 | 2 | 2 | 4 | 4 | 1.000 | 1.000 | 0.000 | 64 | 64 | 0 | 63 | 0 | 0 | 18517.0 | 15718 | 1 | 63 |
| detour6 | 2 | 3 | 4 | 0 | 0.000 | 1.000 | 0.000 | 64 | 64 | 0 | 58 | 0 | 0 | 36552.1 | 15533 | 1 | 58 |
| detour6 | 2 | 4 | 4 | 0 | 0.000 | 1.000 | 0.000 | 64 | 64 | 0 | 61 | 0 | 0 | 27672.1 | 15576 | 1 | 61 |

### What the run shows and does not show

- **Calibration succeeded under the registered criterion.** On train, complete levels
  `detour6` (pooled fresh 0.667, Wilson 0.568..0.753) and `detour7` (0.333, 0.247..0.432) are
  in 0.3-0.8; `detour6` is selected by the registered closest-to-0.50/tie-order rule. Every
  level has oracle 1.000 and all produced tasks reachable; `control4` reproduces the existing
  stage-6 depth-4 fresh 1.000 result and exact generator. `scratch` is floor on all levels
  (0.000, except 0.010 = one task of 96 on train `control4`), so the fresh gap is not from a
  privileged solution or task uninhabitability.
- **Val verification confirms the frozen level on the registered screen.** On val `detour6`
  solves 28/60 tasks = 0.467 (descriptive Wilson 0.346..0.591; per-seed 0.600/0.400/0.400;
  per-world range 0.000..1.000), oracle 1.000 and scratch 0.000 everywhere. `control4` val is
  60/60 = 1.000 fresh, 1.000 oracle and 0.000 scratch (regression control repeated). The
  train-to-val difference for `detour6` is -0.200 (both in range, but at the practical 0.2
  boundary), so the calibration is confirmed as a screening result only, not a precise rate.
- **Uncertainty vs practical threshold.** Fresh outcomes are all-or-nothing per world: in
  every row it solves 0/4 or 4/4 tasks because all four tasks share one learned model and four
  tasks are correlated within a world. The pooled rate with 96 train tasks and 60 val tasks has
  a wide descriptive interval and per-world 0..1 spread; this is statistical/sample uncertainty
  of a small 8/5-world pilot, distinct from the practical 0.2 threshold. Passing near boundaries
  is flagged, not over-interpreted.
- **Costs and counters.** Every val row has 64 own experiences, 0 delivered, 0 replays, one
  context, and `pred` 0 (frozen evaluation runs on a snapshot and does not add to the
  acquisition agent's prediction counter). Updates span 34..64 over all val rows (control4
  34..60; detour6 39..64; exact per-world/seed values are in the table above). Model state
  bytes are 14.2-15.9 KB,
  CPU is ~14-15 ms per control4 row vs ~18-67 ms per detour6 row on the shared host; these
  timings are not citable. `detour8` is not usable as a 4-task level (only 2 pattern states per
  world), and `two_block8` is complete but below the 0.30 floor concentration.
- **Limits.** Only 8 train and 5 val worlds, 3 seeds, one fresh acquisition seed/component
  default (`context`+`voi`), and no full after-life resident run here; the next integration
  comparison must run one frozen level (`detour6`) against the existing stage-6 life harness.
  Harder detour levels fill tasks from all verified pattern states including old-practice
  states, unlike `control4`; the new detour world rules are unseen, but this is a documented
  task-sampling difference. `test` was never used and is refused.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: a train-selected, val-screened harder stage-6 detour level (`detour6`, depth 6, 4 tasks/world) gives frozen fresh 0.467 on val (train 0.667), with marked oracle 1.000 and scratch floor 0.000, instead of the old depth-4 1.000 ceiling. Scope is this controlled 8-bit family on `train`/`val`; no `test`, no general-intelligence or architecture claim. |
| 2-3 | Leakage/controls: fresh sees observations and task start/goal only, no rules/level/life memory; only marked `oracle` uses `TrueRules`; `control4` exactly equals existing world/tasks and repeats 1.000 fresh, `scratch` is floor, mechanism tests check forced chains, counts, learning counters, oracle marking, selection rule and `test` refusal. Harder-level pattern expansion (including old-practice states) is documented as a task-sampling difference. |
| 4-5 | Difficulty/fairness: depth 4 is saturated at 1.000, levels span 0.083-1.000; complete levels in 0.3-0.8 are selected (`detour6` 0.667, `detour7` 0.333), val frozen `detour6` is 0.467 in range; same worlds/seeds/tasks/64-experience/node budgets/default components; experiences/own/delivered/updates/replays/CPU/state bytes separate; shared-host CPU not citable; differences < 0.2 are inconclusive and train-val -0.200 is at the boundary. |
| 6-8 | Generalization/uncertainty/lifelong: train calibration and separate val worlds, `test` refused; per-seed and per-world val rows, per-world ranges and descriptive Wilson intervals reported (all-or-nothing per world, small 8/5-world pilot flagged); one fresh transition resident per world/seed with 64 self-chosen observations; no oracle/privileged component in the resident. |
| 9 | Next smallest test: integrate only the frozen `detour6` tasks through the existing stage-6 after-life vs fresh harness and compare after-life against fresh on the same val slice; do not tune `detour6` on val or run a broad matrix. If the after-life comparison is near ceiling/floor or differences < 0.2, record it as inconclusive/negative and inspect per-world task/world variance. |
