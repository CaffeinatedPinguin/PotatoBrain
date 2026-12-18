# LOOP1 S1 control and toggle calibration (`train` calibration, `val` screening)

Date: 2026-12-18. Status: S1 stage only (controls, marked evaluator-only ceiling,
one-factor difficulty toggles, shortcut checks and train-frozen configuration; no
candidate/resident comparison, no S2 implementation, no world/population/M2 claim).
New files: `lab/loop1_s1.py`, `lab/tests/test_loop1_s1.py`,
`docs/results/loop1-s1-manifest.txt`. Reuses `lab/loop1_world.py` and
`lab/loop1_contract.py` unchanged; `val` only for screening, `test` refused by API and
CLI; calibration runs only on `train`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: shows whether the frozen S0 2D world separates strong simple controls from a marked privileged ceiling on held-out layouts, which of the six difficulty flags are load-bearing (>= 0.2 change when toggled off), and whether shortcuts (camping at one resource, periodic schedules, memorised layouts, a fixed cyclic action sequence, needs ignored by decisions) still solve it. Worth a small train calibration plus val screening because S2 candidate comparison is meaningful only if controls are below 0.8, ceiling is above random by >= 0.2 (and >= 0.8), and no shortcut dominates; otherwise the world must be changed before S2. |
| 1 | Claim and limits: supports only conclusions about this 7x7 world, the six actions, the fixed observation contract, the listed controls/ceiling and the implemented toggles on `val`; it is not an architecture ranking, not a candidate/resident result, not evidence about a world, biology or general intelligence, and makes no `test` or M2 claim. A negative, saturated or inconclusive result is a valid result and blocks or re-scopes S2. |
| 2 | Shortcuts and leakage: controls receive only the whitelisted `Observation` (`version`, `sensor_patch`, `own_needs`, `last_outcome`, `done`); no seed, split, map, schedule, phase or label. The ceiling is marked evaluator-only/privileged (true map, needs, stocks/timers and schedule), never an agent arm. Shortcut probes: (a) `camper` stays and consumes at the first resource found; (b) hidden schedules are periodic and their offsets are seeded per world, measured together with the `availability_change` toggle; (c) `val` layouts are held out from `train` and layout hashes/differences are reported; (d) `cyclic` repeats a fixed six-action cycle independent of observations; (e) a marked evaluator-only `NoNeedsWorld` holds needs constant and reports survival plus action-sequence difference versus needs-on. `test` is refused by API and CLI before output. |
| 3 | Controls: existing `RandomBrain`, existing `ReactiveBrain`, new observation-only wall follower, explicit-memory bounded planner (local patch map + BFS node limit 64; no privileged map), tabular Q learner (epsilon 0.2, alpha 0.2, gamma 0.9, reward from own-needs change and done, state from observation; update/replay counters separate), shortcut probes `camper` and `cyclic`, and the marked privileged ceiling. All controls share world seed/start/actions/tick budget/observation contract; only the brain changes. |
| 4 | Discriminating difficulty: primary endpoint is survival fraction `alive_steps / ticks` (0..1). Registered criterion before any run: strongest simple control median < 0.8; marked ceiling median >= 0.8; ceiling median - random median >= 0.2; differences < 0.2 are inconclusive. Each difficulty flag is toggled off one at a time from the full default; a toggle is load-bearing only if its change against base is >= 0.2 (otherwise it is not claimed as a difficulty). Saturated/floor/ceiling cases are reported as inconclusive, not negative. |
| 5 | Fair comparison: same world seed, start, action set, observation information, tick budget and evaluation slices for every control; no pre-life training; no tuning on `val`. Counters `own_exp`, `delivered_exp`, `updates`, `replays`, `predictions`, `decisions` are separate; CPU per tick, full snapshot bytes and brain snapshot bytes are reported; shared-host timings are not citable. The ceiling is marked privileged and excluded from simple-control summaries. |
| 6 | Generalization: calibration uses `train` worlds 0..5 x model seeds 0,1,2 only; screening uses `val` worlds 0..5 x model seeds 0,1,2 (held-out layouts, starts, resources and schedules); `test` is never used; no model/mechanism selection on `test`; no claim across task families. |
| 7 | Outcomes and uncertainty: per world/seed rows and per-arm median/min/max, per-seed and per-world spread, and deterministic bootstrap 95% CI over the 18 world-seed rows; failures/early deaths reported; model seeds are separate from world/layout seeds. Screening is small (3 model seeds x 6 layouts); uncertainty is reported rather than hidden, and differences < 0.2 remain inconclusive. |
| 8 | Lifelong residents and cost: each S1 row is one uninterrupted life with no reset; controls are memoryless/map/Q learners within that life and are not resident candidates. CPU per tick and process peak RSS are reported; timings measured on the shared host are not citable and no Wyse/cost compliance is claimed. |
| 9 | Next experiment and registered decisions (written before running): (i) if the criterion passes and no shortcut dominates, freeze the configuration and allow S2 control/candidate comparison; (ii) if the strongest simple control is >= 0.8 (saturated), make one difficulty change on `train` (tick budget / world parameter) and re-screen, with no candidate claim until non-saturated; (iii) if ceiling < 0.8 or ceiling - random < 0.2, the world/ceiling is not informative: fix ceiling/world or stop S1; (iv) if a toggle changes the comparison by < 0.2, do not claim that factor and record the simpler world; (v) if `camper` or `cyclic` scores >= 0.8, or disabling needs leaves outcomes/decisions unchanged, the shortcut invalidates the task: change the world before S2. A negative or inconclusive outcome is valid. Screening on a dirty worktree is not final proof: exact commit/dirty is recorded in the manifest and a clean-tree rerun belongs to the integrator after commit. |

## Registered protocol (before running)

- Calibration split: `train`, worlds 0..5, model seeds 0,1,2. Candidate tick budgets:
  64, 96, 128. Selection rule: evaluate controls + marked ceiling at each candidate;
  select the first ascending budget whose criterion passes (strongest simple control
  median < 0.8, ceiling median >= 0.8, ceiling - random >= 0.2); if none passes,
  select the budget maximizing `ceiling_median - strongest_simple_median` (tie:
  smaller budget). Freeze that tick budget for screening.
- Screening split: `val`, worlds 0..5, model seeds 0,1,2, frozen tick budget, full
  default flags. Arms: `random`, `reactive`, `wall_follower`, `planner`, `q_learning`
  (simple controls), `camper`, `cyclic` (shortcut probes), marked privileged `ceiling`.
- One-factor toggles: on `val` with the same worlds/seeds/budget, set exactly one of
  `partial_view`, `two_needs`, `exploration`, `delayed_consequence`,
  `availability_change`, `midlife_change` to False from full defaults; report each
  arm's median change against base.
- Shortcut checks: (a) `camper` rows and the `two_needs` toggle; (b) schedule offsets
  and periodicity plus `availability_change` toggle; (c) held-out `val` layout
  hashes/differences and per-world rows; (d) `cyclic` rows; (e) `NoNeedsWorld`
  needs-off control per arm (survival and action-difference share).
- Thresholds and decisions above are fixed before running; no threshold or existing
  result is changed after seeing `val`.

## Calibration run (`train`, JSON-rendered)

Command (manifest `docs/results/loop1-s1-manifest.txt`; run inside the
`python:3.13.18-slim` gate container, JSON not committed):

```sh
python -m lab.loop1_s1 --split train --calibrate --worlds 6 --seeds 0,1,2 \
  --candidates 64,96,128 --commit befa5fab9b2cd300f46c9b816faa1d02b1c2b8e2 \
  --dirty yes --image python:3.13.18-slim --out lab/runs/loop1-s1-cal.json
```

Run metadata: commit `befa5fab9b2cd300f46c9b816faa1d02b1c2b8e2`, dirty `yes` (new
worktree files; a clean-tree rerun after commit is required for final proof), image
`python:3.13.18-slim`, Python 3.13.18, shared host, timings not citable,
`peak_rss_kib=148600` (whole process). All candidate rows were deterministic
(`deterministic=True`).

| candidate ticks | strongest simple | median | ceiling | random | ceiling - random | pass |
|---|---|---|---|---|---|---|
| 64 | planner | 1.000 | 1.000 | 0.609 | 0.391 | false |
| 96 | planner | 1.000 | 1.000 | 0.406 | 0.594 | false |
| 128 | planner | 1.000 | 1.000 | 0.305 | 0.695 | false |

No candidate passed because the explicit-memory planner is already at the ceiling
(median 1.000 at every candidate); the registered tie-break (no passing candidate,
maximum `ceiling - strongest simple`; all zero; smaller budget) froze `FROZEN_TICKS =
64`.

Candidate 64 per-arm summary (medians and ranges; CPU/state are shared-host,
non-citable; `brain_bytes=0` is the evaluator-only ceiling with no brain snapshot):

| arm | median | min..max | CI95 | own/deliv | upd | rep | pred | dec | cpu_us/tick med | state_bytes med | brain_bytes med |
|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 0.609 | 0.609..0.609 | 0.609..0.609 | 720 | 0 | 0 | 0 | 720 | 89.645 | 27950 | 6855 |
| reactive | 0.609 | 0.609..0.609 | 0.609..0.609 | 720 | 0 | 0 | 0 | 720 | 91.302 | 27954 | 6861 |
| wall_follower | 0.734 | 0.609..1.000 | 0.609..0.859 | 888 | 0 | 0 | 0 | 888 | 89.207 | 28012 | 6921 |
| planner | 1.000 | 0.609..1.000 | 1.000..1.000 | 1080 | 0 | 0 | 0 | 1080 | 148.362 | 28448 | 7347 |
| q_learning | 0.609 | 0.609..0.609 | 0.609..0.609 | 720 | 720 | 0 | 720 | 720 | 95.896 | 29148 | 8054 |
| ceiling | 1.000 | 1.000..1.000 | 1.000..1.000 | 1152 | 0 | 0 | 0 | 1152 | 50.921 | 13920 | 0 |

Candidates 96 and 128 had the same ordering: planner and ceiling 1.000; random,
reactive and q_learning at the floor (0.406 at 96, 0.305 at 128); wall_follower 0.490
at 96 and 0.367 at 128; deterministic all true. The ceiling was strengthened during
calibration (its earlier heuristic died on midlife closure while the planner survived;
the recorded calibration is the fixed ceiling; no threshold or criterion changed).

## Val screening run (JSON-rendered)

Command (same gate container; JSON not committed):

```sh
python -m lab.loop1_s1 --split val --worlds 6 --seeds 0,1,2 --ticks 64 \
  --commit befa5fab9b2cd300f46c9b816faa1d02b1c2b8e2 --dirty yes \
  --image python:3.13.18-slim --out lab/runs/loop1-s1-val.json
```

Run metadata: split `val`, worlds 0..5, model seeds 0,1,2, ticks 64, all six flags
true, commit `befa5fab9b2cd300f46c9b816faa1d02b1c2b8e2`, dirty `yes`, image
`python:3.13.18-slim`, Python 3.13.18, shared host, `peak_rss_kib=151764` (whole
process). Determinism: `rows=144`, `deterministic_rows=144`, `all_deterministic=true`.
Criterion: strongest simple `planner` median 1.000; ceiling 1.000; random 0.609;
ceiling - random 0.391; `pass=false` (strongest simple control is not below 0.8).

| arm | runs | median | min..max | CI95 | own | deliv | upd | rep | pred | dec | cpu_us/tick min/med/max | state_bytes min/med/max | brain_bytes min/med/max | alive | det |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 18 | 0.609 | 0.609..0.609 | 0.609..0.609 | 720 | 720 | 0 | 0 | 0 | 720 | 89.876/96.850/137.304 | 27903/27954/28011 | 6849/6855/6868 | 0 | 1 |
| reactive | 18 | 0.609 | 0.609..0.609 | 0.609..0.609 | 720 | 720 | 0 | 0 | 0 | 720 | 85.981/94.416/106.228 | 27903/27959/28004 | 6849/6861/6861 | 0 | 1 |
| wall_follower | 18 | 0.609 | 0.609..1.000 | 0.609..0.609 | 792 | 792 | 0 | 0 | 0 | 792 | 94.416/96.694/105.750 | 27962/28018/28064 | 6909/6921/6921 | 3 | 1 |
| planner | 18 | 1.000 | 0.609..1.000 | 1.000..1.000 | 1080 | 1080 | 0 | 0 | 0 | 1080 | 147.156/162.760/179.213 | 28370/28454/28545 | 7302/7346/7404 | 15 | 1 |
| q_learning | 18 | 0.609 | 0.609..0.609 | 0.609..0.609 | 720 | 720 | 720 | 0 | 720 | 720 | 99.316/104.808/111.412 | 29059/29187/29430 | 7998/8079/8347 | 0 | 1 |
| camper | 18 | 0.609 | 0.609..0.609 | 0.609..0.609 | 720 | 720 | 0 | 0 | 0 | 720 | 87.124/94.915/106.523 | 27928/27984/28029 | 6874/6886/6886 | 0 | 1 |
| cyclic | 18 | 0.609 | 0.609..0.609 | 0.609..0.609 | 720 | 720 | 0 | 0 | 0 | 720 | 91.443/98.960/107.169 | 27921/27977/28022 | 6868/6880/6880 | 0 | 1 |
| ceiling | 18 | 1.000 | 1.000..1.000 | 1.000..1.000 | 1152 | 1152 | 0 | 0 | 0 | 1152 | 44.943/56.514/70.515 | 13883/13926/13958 | 0/0/0 | 18 | 1 |

Per world/seed survival fraction (all 18 rows are in the JSON; `planner` fails only
on held-out layout 4; `wall_follower` survives only on layout 3):

| world | seed | random | reactive | wall_follower | planner | q_learning | camper | cyclic | ceiling |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 0 | 1 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 0 | 2 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 1 | 0 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 1 | 1 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 1 | 2 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 2 | 0 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 2 | 1 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 2 | 2 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 3 | 0 | 0.609 | 0.609 | 1.000 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 3 | 1 | 0.609 | 0.609 | 1.000 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 3 | 2 | 0.609 | 0.609 | 1.000 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 4 | 0 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 1.000 |
| 4 | 1 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 1.000 |
| 4 | 2 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 0.609 | 1.000 |
| 5 | 0 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 5 | 1 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |
| 5 | 2 | 0.609 | 0.609 | 0.609 | 1.000 | 0.609 | 0.609 | 0.609 | 1.000 |

Per-seed and per-world spread are in the JSON/summary; all arms except `planner`
and `ceiling` are deterministic per world (model seed has no effect on their scores
here), while planner's 0.609 rows are layout 4 and ceiling is 1.000 on every row.
Shared-host CPU and process peak RSS are not citable; no Wyse/cost claim.

### One-factor difficulty toggles (median change vs base)

| toggle | random | reactive | wall_follower | planner | q_learning | camper | cyclic | ceiling |
|---|---|---|---|---|---|---|---|---|
| partial_view=False | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| two_needs=False | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| exploration=False | 0.000 | +0.391 | +0.125 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| delayed_consequence=False | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| availability_change=False | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| midlife_change=False | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Only `exploration=False` changes a control by >= 0.2 (reactive 0.609 -> 1.000,
because resources become visible within the initial patch); wall_follower changes by
+0.125 (< 0.2, inconclusive). The other five toggles change no arm by >= 0.2 in this
control set; they are not load-bearing at the frozen budget (most controls never
consume, and planner/ceiling survive with or without them). `partial_view=False`
also exposes a contract limitation: the whole map is returned without own position,
so observation-only controls must localize; the delta is 0.000 here. These are
negative calibration results, not a claim that the world factors are irrelevant for
all agents.

### Shortcut checks

- (a) Camping at one resource: `camper` main median 0.609 (same as random; it dies at
  tick ~40 because resources are outside the initial patch, so it never finds one in
  the main config) and `two_needs=False` median 0.609 for the same reason. Unit test
  `test_cyclic_is_fixed_sequence_and_camper_dies_with_two_needs` runs `camper` with
  `exploration=False` and confirms it dies with `two_needs=True` (score < 0.9,
  `done=True`) and survives full ticks (1.0) when `two_needs=False`. Staying at one
  resource is therefore not a shortcut under the full two-need task.
- (b) Predictable schedules: `availability_change` period 20, closed 4;
  `midlife_change` phase length 24; per-world schedule offsets are `{0: [2,5],
  1: [12,13], 2: [1,3], 3: [10,9], 4: [16,7], 5: [18,3]}` (unique across the six val
  worlds) and `availability_change=False` changes every arm by 0.000. Schedules are
  deterministic within a world, so a clock/memory shortcut remains a risk for S2
  agents, but no fixed phase transfers across held-out worlds and no tested control
  exploits it here.
- (c) Memorising layouts: `val` layouts do not match any `train` layout
  (`val_matches_train=False`, 6 unique val layouts); observation contains no seed,
  layout, position or map field. Planner's failure on val layout 4 and wall
  follower's success on layout 3 show held-out layout dependence rather than a
  memorised layout shortcut.
- (d) Fixed cyclic strategy: `cyclic` median 0.609, identical to random/reactive;
  no survival shortcut.
- (e) Needs impact: `NoNeedsWorld` (marked evaluator-only, needs held constant)
  raises survival from 0.609 to 1.000 for random, reactive, wall_follower,
  q_learning, camper and cyclic; planner and ceiling remain 1.000 (already at the
  ceiling). Action-sequence hashes differ in all rows, but the reported
  `action_differ_share=1.0` includes sequence length, so for arms that die early it
  is not a prefix-decision comparison; the outcome change and the unit test
  `test_needs_off_control_changes_survival` establish that needs affect the result.
  Needs are load-bearing for the outcome, while planner/ceiling ignore the difference
  in survival because they already survive.

## Registered decision after results

The criterion is **not met**: the strongest simple control (`planner`) is at 1.000
(>= 0.8, saturated) on both train candidates and on `val`; ceiling (1.000) and
ceiling - random (0.391) pass, so the floor/ceiling gap exists, but the task is
saturated for an explicit-memory planner. Five of six toggles are not load-bearing
(< 0.2) for this control set, and only `exploration` changes a simple control by
>= 0.2. Shortcut probes (`camper`, `cyclic`) are at 0.609, and disabling needs
changes the outcome for the non-ceiling arms.

Decision (per the before-registered rule): **S1 does not allow S2 yet**. Do not add
a candidate architecture claim; change the world difficulty before S2 (for example
reduce refill/initial needs or increase decay/resource scarcity/more needs/obstacles
so the explicit-memory planner is below 0.8 and several toggles separate controls),
then re-run S1 on `train`/`val` with the same registered criterion. Also record the
`partial_view=False` observation-position limitation and the deterministic-schedule
risk for the next design change. The negative result is valid and closes S1 for this
world revision.

## Research validity (after)

| # | Check against this run |
|---|---|
| 0 | Gives the expected calibration answer for this world revision: the privileged ceiling is 1.000 and random is 0.609, but the explicit-memory planner is also 1.000, so the task is saturated; five toggles have zero effect on the control set and the world needs a difficulty change before S2. Compute was small (train 3 candidates, val 6 worlds x 3 seeds, 144 deterministic rows) and stopped before any candidate run. |
| 1 | Claims are limited to this 7x7 world, controls/ceiling and toggles on `train`/`val`; no candidate, architecture ranking, `test`, M2 or world/biology claim is made; the negative/saturated result is reported as such. |
| 2 | Controls saw only the whitelisted `Observation`; the ceiling is marked privileged/evaluator-only and excluded from simple-control summaries; shortcuts (a)-(e) were tested/measured (camper and cyclic arms, schedule offsets/period, held-out layout hashes, needs-off control, unit tests). `test` is refused by API and CLI. |
| 3 | Strong controls were present: random, reactive, wall follower, explicit-memory bounded planner, tabular Q, shortcut probes and marked ceiling; all shared seeds/starts/actions/observation/budget. No control beat the marked ceiling; planner tied it. |
| 4 | Saturation is reported as inconclusive/negative for S2: strongest simple control 1.000 >= 0.8 on train and val; floor/ceiling gap exists (0.609 vs 1.000), but the factor/toggle analysis shows only `exploration` >= 0.2 and five toggles at 0.000; differences < 0.2 are not claimed. |
| 5 | Same world/start/actions/ticks/observation for controls; separate `own_exp`/`delivered_exp`/`updates`/`replays`/`predictions`/`decisions`, CPU and state/brain bytes; shared-host timings marked non-citable; ceiling marked privileged. |
| 6 | Calibration only on train worlds 0..5; val screening on held-out worlds 0..5 and seeds 0..2; no `test`; layouts disjoint (val_matches_train=false); no tuning after seeing val. |
| 7 | Per world/seed rows, per-arm medians/min/max, per-seed/per-world spreads and deterministic bootstrap 95% CI reported; all 144 rows deterministic; small sample (3 seeds x 6 layouts) and early-death floor reported. |
| 8 | Each row is one uninterrupted life; controls are not resident candidates; CPU/RSS reported and shared-host timings not citable; no Wyse/cost claim; `state_bytes`/`brain_bytes` separate. |
| 9 | Next smallest test: change world difficulty (one train change, e.g. lower refill/initial needs or stronger scarcity/more needs) and re-run S1 train calibration + val screening; do not start S2 until strongest simple control < 0.8 with ceiling >= 0.8 and >= 0.2 over random, and no shortcut dominates. A clean-tree rerun after commit is required; this screening was on a dirty worktree and is not final proof. |
