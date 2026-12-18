# LOOP1: first closed-loop cognitive mini-environment (design only)

Date: 2026-12-18. Status: **design and analysis only**, no implementation and no new
experiment run. Scope: design of a small 2D mini-environment with partial observability,
competing needs, self-directed exploration, changing resource availability and immediate and
delayed consequences, to decide whether the resident is ready for an M2-0 proposal. Existing
results, thresholds, commands and manifests are unchanged. `val` only; `test` is refused by
the existing APIs/CLIs and must be refused by any new one. The owner decides whether to start
implementation; nothing here starts M2 or a world.

All numbers quoted below come from existing JSON-derived manifests in this repository (the
manifests themselves state they were rendered from run JSON); no new numbers are invented.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: separates whether a single resident can close the loop in a structurally new task family (2D partial view, physiology, self-exploration, changing availability, delayed consequences), and which missing mechanism causes failure. Existing I1 families are 8-bit transition/VOI gadgets; their stage-6 after-life result is 0.25 vs fresh 1.000 (I1d, `docs/experiments/i1-integration.md:152-174`, `docs/experiments/i1-integration.md:400-407`). A small design plus at most a staged pilot answers a new question (does the resident hold a continuous life in a different observation/action/physiology contract?) and can stop before any expensive matrix. |
| 1 | Claim and limits: supports only conclusions about this 2D family on `val` and the implemented contract; not general intelligence, not a world/biology claim, not an architecture ranking on a saturated toy, and no `test` claim. A negative or inconclusive result is a valid result and closes the question. |
| 2 | Shortcuts and leakage: the resident sees only a fixed local sensor patch, its own physiological state and the public outcome of its last action; never the map, seed, split, hidden resource schedule, change label, stage label, true need parameters, evaluator metrics or another run's seeds. Positions, starts, layouts and availability are seeded and held out; balanced needs/resources prevent "always consume the visible one"; interventions (single-toggle variants, hidden-truth perturbation with the same public observations, observation-schema checks) expose shortcuts. Detailed boundary in "Leakage and shortcut protection". |
| 3 | Controls: random; reactive greedy; wall/edge-following explorer; explicit-memory map + shortest-path planner; tabular Q/count-based learner; memoryless or frozen-copy ablation of the candidate; matched fresh same-architecture resident for retention/plasticity; and a marked evaluator-only ceiling oracle. Controls are baselines, not candidate strategies; all get the same observations, actions, seeds, experience/tick budgets and cost accounting. |
| 4 | Discriminating difficulty: difficulty is raised with large parameter jumps on `train`/`val` only; levels where the strongest simple control is already at the 0.8 target, or every compared arm is at floor/ceiling, are saturated and inconclusive. Each environment toggle is switched independently from the full task so a failure is attributed to a named factor instead of the whole world. Differences below 0.2 are inconclusive. |
| 5 | Fair comparison: same world seed, start, action set, observation information, tick/experience budget and evaluation slices for every arm; only the brain or one named mechanism/flag changes. Report separately pre-life training (none by default), real experiences (`own_exp`), delivered observations (`delivered_exp`), memory replays, weight/table updates, predictions, CPU, memory/state bytes and wall time. |
| 6 | Generalization: held out are new world seeds, new parameter values and at least one new task configuration (different layout/availability schedule or a composition of learned consequences); no tuning on `test`; no claim across task families unless a registered family holds out a qualitatively new layout/rule. |
| 7 | Outcomes and uncertainty: per world-seed rows, per-seed medians and min..max ranges, learning/adaptation curves, failures/timeouts and `n/a` recovery when a threshold is not reached; model seeds are separate from world/episode seeds. Screening is 3 seeds on `val`; a registered final comparison uses at least 10 seeds on `test` only after approval and never in this design round. |
| 8 | Lifelong residents and cost: one uninterrupted resident/body/brain through the whole life without reset; adaptation, retention and further-learning probes are evaluated on copies or read-only checkpoints; brain swap separates brain from body/world; cost measured per tick and per update on a quiet reference and later on the owner's Wyse 5070 (30-40 % average target, 50 % hard ceiling). |
| 9 | Next experiment: after owner approval, S0 integrity harness (`test` refusal, determinism, leakage, world/brain swap), then S1 control/toggle calibration, then the minimal closed-loop candidate versus the strongest simple control (S2). Stop if S1 cannot separate controls from ceiling or if S2 is inconclusive after one difficulty change; do not expand to a matrix. |

## 1. Inventory and reuse of existing code

| Area | What exists (file:line) | What was measured (existing JSON-derived evidence) | Missing for the closed loop |
|---|---|---|---|
| I0 single stream, planning and invalidation | `lab/skill_i0.py:89` `I0Agent`, `lab/skill_i0.py:147` `decide`, `lab/skill_i0.py:234` `observe`, `lab/skill_i0.py:497` `evaluate`; `lab/skill_i0.py:84` marked `TrueRules` ceiling; 8-bit world `lab/skill.py:18-53` | `docs/experiments/screening-i0.md:107-112`: A after B median 0.250 context vs 0.500 overwrite; detour fresh/after 1.000/1.000 context, 1.000/0.000 overwrite; needs alive 0.508 equals ceiling 0.508 (fixed rotation cap, `docs/experiments/screening-i0.md:187-192`); CPU mean 148.0/153.2 us, max 3.0/3.4 ms (not citable under load, `docs/experiments/screening-i0.md:163-176`). I0-R: context old-access 0.25 while still-true prediction retention 0.885->0.857 and privileged old-context 0.75/0.885, `docs/experiments/screening-i0r.md:21-26`. | World is an 8-bit item/op transition, not a 2D partially observed world; phase schedule is supplied by the runner; no own physiology, no spatial exploration, no immediate/delayed action consequences; needs are two bits of the same item and use a fixed-rotation/plan policy; no resource availability changes. |
| I1 / I1d / I1e closed-life stages | `lab/i1_env.py:43` `I1World`, `:54` `world`, `:60` knowledge stream, `:70` A tasks, `:97` `CompositeTask`, `:130` `CompositeSession`, `:188` `InteractionTask`, `:246` `InteractionSession`; `lab/i1_life.py:594` `Resident`, `:667` `_stage1`, `:758` `_stage2`, `:897` `_stage3`, `:1209`/`:1238` stage 4, `:1346` `_stage5`, `:1632` `_stage6`, `:2635` `_i1d_resident`, `:2674` `_i1e_resident`, `:2814` `_sf_stage`, `:2917` `_learn_skills_stage`, `:3263` `evaluate_i1d`, `:3344` `evaluate_i1e`; self acquisition `:197` `SelfAcquirer`, `:254` `GapVoiAcquirer` | I1c (3 worlds x seeds 0-2): stage-6 after-life median 0.250 vs fresh 1.000; changed-rule accuracy below 0.8 on some seeds; old active retention drops (`docs/experiments/i1-continuation.md:194-245`). I1d (5 worlds x 3 seeds x variants): stage-6 after-life 0.250 all seeds vs fresh 1.000; marked correct-model diagnostic stage-6 1.000; stage-5 changed 0.600-0.625 resident vs 1.000 diagnostic; interaction-C discovery 0.250-0.500 resident vs 0.875 ceiling; failure labels mostly `wrong_hypothesis` plus `no_plan`/budget (`docs/experiments/i1-integration.md:400-458`). I1e default `minimal` = `LatentModel` + `I0Agent` + `GapVoiAcquirer` + `LearnedVoiAgent`; spread 0.25 vs fresh 1.0 is ceiling-inconclusive, per-world fresh detour range includes 0.0..1.0; 3 worlds, small sample (`docs/experiments/i1e-val-manifest.txt:4,26-29`). | Life is a sequence of 8-bit transition/VOI tasks with hidden rules and probe objects, not a spatial organism with local perception, physiology, travel and resource availability; stage boundaries are runner-defined; hidden resource/availability state does not exist; no independent environment-difficulty flags; no brain/body/world separation. |
| Needs and physiology | `lab/skill_needs.py:25` levels/ticks, `:49` `needs_task`, `:74` `refill_plan`, `:85` `PlanCache`, `:153` `select_need`, `:175` `run`, `:227` `evaluate` | Two decaying needs refilled by leaving and re-reaching a bit; I0 needs alive 0.508 for both resident and ceiling = fixed-rotation ceiling effect (`docs/experiments/screening-i0.md:107-112,187-192`); N1 compares fixed/greedy/plan/oracle/random (`docs/results/skill/n1-needs-val-manifest.txt:14-17`). | Needs are attributes of the same 8-bit state, decay is deterministic and refill is bit-set, no spatial travel/consumption trade-off, no competing resource types with availability/recharge, no immediate vs delayed consequence, no failure/terminal physiology or coupled cost. |
| Memory, contexts and latent causes | `lab/skill_latent.py:46` `Cause`, `:63` `LatentCauseAgent`, `:117` `observe`, `:181` `ReplayUniformAgent`; `lab/skill_context.py:58` `ContextAgent`; `lab/skill_latent_life.py:143` `LatentModel`, `:422` `_SFManager`, `:886` `_SFCompareManager`; `lab/i1_nt3.py:189` `_run_protocol`, `:280` `_prior_life`, `:320` `_run_world`; `lab/skill_belief.py:39` `BeliefAgent`, `:98` `TrackedContext` | NT3 (10 worlds x 3 seeds): on `change`, `A_minimal` final detour success mostly 0.0-0.5 vs `B_fresh` 1.000; on `steady` retention mostly 0.75-1.0; `E_early_context` improves some change rows but loses retention/old context (`docs/experiments/i1-nt3.md:283-344,380-412`). MEM2 64x: minimal reaches 4-context cap with 45/44 evictions, pair table not reached (max 309 vs 2048); task deltas within +/-0.2; restore hashes match; current grows linearly (`docs/experiments/mem-growth2.md:476-511`). | Memory is a table of 8-bit `(item, op)->result` pairs plus context log; no spatial map/visited-cell memory, no memory of resource availability/schedule or own-action consequences over time; fixed capacity/eviction is tied to latent-cause pairs; replay is zero in the default resident; retrieval and retention below ceiling remain unresolved. |
| Planning and thinking | `lab/skill_thinking.py:50` `Searcher`, `:92` `verify`, `:139` `step`, `:172` `Thinker`, `:226` `decide`; option/needs planning `lab/skill_needs.py:74-82`, `lab/skill_options.py:227`, `lab/skill_options.py:1337` `selective_update`; `lab/skill_sf_i0.py:246` `BudgetSFJob` | Resumable BFS over predicted transitions with a shared per-tick node budget (16 in I0/I1), invalidation on changed predictions; I0 max nodes/tick <=16; I1d/I1e shared node budget and option/SF accounting measured (`docs/experiments/screening-i0.md:114-130`; `docs/experiments/i1-integration.md:446-453,575-607`). | Planner assumes an exact/discrete transition table over 8-bit items and a known goal item; no planning over partial 2D beliefs, travel/action cost, competing needs, resource availability or delayed consequences; no role for risk/time/availability under observation limits. |
| Save/resume and continuity | `lab/skill_save.py:27` format/version, `:64` `Resident`, `:97` `_pack`, `:139` `_unpack`, `:215` `state_hash`, `:260` `save`, `:278` `load_with_source`, `:294` `load`; whitelist `lab/skill_save.py:71-79` | SAVE-1: 10000/10000 identical ticks after mid-plan resume with atomic fallback and schema migration (`docs/experiments/screening-save1.md`). I1d continuity `yes` on 105/105 lives, state ~65-73 KB integrated vs ~39-41 KB current, shared-host CPU not citable (`docs/experiments/i1-integration.md:451-453`). I1d perf reference state ~0.66-1.27 MB, save/restore ~7-19 ms, RSS ~42-46 MiB (`docs/results/perf-life-merge-manifest.txt:36-44`). | `Resident` bundles agent and `World` in one object (`lab/skill_save.py:64-68`); no separate world/body/brain snapshots, so brain swap without rebuilding world is not supported; whitelist is coupled to I0/I1 classes; no spatial world/physiology schema; memory growth without uniform stabilization (`docs/experiments/mem-growth2.md:437-511`). |
| Reusable primitives and existing partial-view / grid code | `lab/env.py:15` `SPLITS`, `:18` `derive_seed`; `lab/grid.py:26` `maze`, `:53` `move`, `:69` `plan`; `lab/e3a.py:67` 17-cell cone view; `lab/agents.py:15` random/reactive/scripted controls; `lab/perf_life.py` cost protocol; observation contract `docs/architecture/observation-contract.md` | E3a/E4 are fixed-episode tasks with reset, one goal and no persistent physiology; E3a partial view is 17 cone cells; controls measured in M1 (`docs/results/lab-007-grid-controls.md`). Cost protocol P1-P6 proposed and reference-only, not Wyse (`docs/experiments/perf-life.md:37-73`). | E3a cone/view can inform sensor geometry but not life/needs/availability/delayed consequences; grid primitives can be reused only if deterministic and versioned; existing cost/observation/save *patterns* should be reused, not duplicated mechanisms. |

Existing tests and refusal invariants are part of the baseline: split refusal is implemented in
the experiment APIs/CLIs (for example `lab/i1_env.py:35-40`, `lab/i1_life.py:3267-3268`,
`lab/i1_life.py:3348-3349`, `lab/skill_i0.py` CLI tests in `lab/tests/test_skill_i0.py:422-435`).
No existing test, result, threshold or manifest is changed by this design. No new experiment is
registered or run in this design round, so no new manifest command or JSON result is added; when
the owner approves an implementation pilot, it must be added as a new section/document with its
own manifest command before any run. New code tests (when implementation starts, not now) must
test mechanism behaviour (determinism, counter separation, state/brain swap, leakage) and `test`
refusal through both API and CLI, not only field presence; this round adds no test file because
the allowed scope is design/analysis only.

## 2. Organism: required properties mapped to the design

| Requirement | Design response | How it is observed/checked |
|---|---|---|
| Limited perception | Fixed egocentric local sensor patch (radius 2, configurable level; outside/occluded cells are explicitly unknown), no whole-map view by default. | Sensor schema test; same public observation under different hidden maps; hidden-truth perturbation does not change observation outside the patch. |
| Own physiological state | Body maintains two competing homeostatic variables (need A/B) decaying per tick; consuming the matching resource refills only that need; zero level is terminal failure or large penalty (declare one rule before running). | Need levels are in the public observation; decay/refill/failure trace and survival curve per seed; dynamics learned or calibrated, never injected into the brain as hidden truth. |
| Autonomous action choice | Brain selects one discrete action per tick from the public action set (move N/E/S/W, stay, consume/interact); no scripted subgoals, no planner hints, no phase labels. | Action trace `view=resident`; ablation/control comparison; no privileged fields in observation schema. |
| Consequences change future observations | Movement changes the local view and position; consuming changes need state and local resource count; a resource depletes and recharges after a delay and availability can change; need decay continues while acting. | Transition records `(obs, action, next_obs, outcome, done)`; immediate/delayed consequence toggle; planner/control differences on the delayed variant. |
| Continuous memory | One persistent brain/body state from life start to end; no reset between phases or stages; evaluation probes read copies, not the resident. | State/action hash continuity after save/restore; fresh comparison is a separate identical-architecture resident; counters accumulate over the whole life. |
| Online learning | Every real transition can update the brain online; experience, replay, update, prediction and decision counters are separate; no offline training by default (any pre-life training is reported separately and registered before run). | Per-seed counters, learning curves; `delivered_exp=0` for self-acquired consequences; replays/updates reported separately. |
| Variable conditions | World seed randomizes layout/start/resource placement and hidden availability schedule; mid-life availability/rule change can be enabled without a signal; changed conditions can return (A -> B -> A). | Held-out seeds/parameter values; change vs steady control; false-change/retention/recovery measures; balanced conditions. |
| No hand-coded strategies | Candidate brain has no wall-following, map, resource priority list or scripted exploration; simple scripted/greedy/map baselines are separate controls; oracle is evaluator-only. | Code/interface audit: brain receives observation only and contains no world access; observation-schema and leakage tests; controls labelled separately. |
| No knowledge reset between life stages | Life phases are runner/evaluator labels only; one brain persists; checkpoint evaluation is copy/read-only; brain swap replaces only brain, not world/body history. | Continuity test across A -> B -> A and long life; matched fresh twin; state hash before/after probe unchanged. |

## 3. Mini-environment proposal (structurally different from 8-bit transitions)

### 3.1 Minimal world

Small deterministic 2D grid (default 7 x 7 open/walled cells; one cell per tile), one resident
body per world, fixed tick order:

- **Actions**: `move_N`, `move_E`, `move_S`, `move_W` (blocked moves produce a public failure
  outcome, no position change), `stay`, `consume` (acts on the current cell if it has a
  resource; otherwise public failure). No hidden action; no macro-actions.
- **Perception**: fixed-size egocentric local sensor patch (default 5 x 5 = radius 2, clipped
  at borders); each cell encodes `unknown/free/wall/resource-A/resource-B` only for cells in
  the patch; plus own need levels `(A, B)`, last action outcome and `done`. The patch does not
  reveal global coordinates, seed, map, schedule or resource capacity. The patch is deliberately
  small enough that exploration and memory matter.
- **Physiology and needs**: two needs with per-tick decay; resource A refills need A, resource B
  refills need B; over/under-consumption trades off travel time and future availability.
  Competing need decay schedules are observable through own state; terminal condition and
  scoring are fixed before a run.
- **Resource availability and delayed consequences**: resource tiles have a finite stock and a
  recharge delay; taking a resource yields an immediate need change and reduces the local stock,
  while the future availability/regeneration is the delayed consequence. A hidden schedule can
  close/reopen resources (availability change). Consuming at a bad time can leave the body short
  later; staying or moving has travel/decay cost. The delayed variant is not solvable by a
  memoryless greedy rule, which is the discriminating test.
- **Life and evaluation**: one life on a world seed; public observations only; evaluator tracks
  own truth separately. Life-stage changes (availability change A -> B -> A, new layout) are
  runner-side events, never labelled in the observation. No `test` run; `train` only for
  calibration if ever needed; all screening/evaluation on `val`; fresh twins and completed
  checkpoints are separate runs/copies with matched observation streams (`docs/architecture/observation-contract.md`).

### 3.2 Independently toggleable difficulties and controls

Each flag is a separate configuration field with a fixed default in the full task; the
diagnostic suite changes **one flag at a time** from full difficulty (and pairs each with the
same world seed/start/budget):

| Toggle | Off / simple value | On / full value | What a failure isolates | Decision if the toggle is removed (single-factor study) |
|---|---|---|---|---|
| `partial_view` | full grid visible | local patch radius 2 only | perception/memory vs control with map | If removal changes the comparison by < 0.2, do not keep this factor as a claimed difficulty; if >= 0.2, keep it and attribute a failure to perception/memory. |
| `two_needs` | one need only | two competing needs | need choice/planning vs single-goal control | If removal changes the comparison by < 0.2, keep the simpler single-need world and drop need-competition claims; if >= 0.2, keep it and attribute a failure to need choice. |
| `availability_change` | abundant fixed resources | finite stock + recharge delay and hidden schedule change | adaptation to changing availability vs static world | If removal changes the comparison by < 0.2, do not claim adaptation to availability; if >= 0.2, keep it and attribute a failure to adaptation/change. |
| `delayed_consequence` | immediate refill only | delayed recharge/stock scarcity | credit assignment/long-horizon planning vs greedy | If removal changes the comparison by < 0.2, do not claim delayed credit assignment; if >= 0.2, keep it and attribute a failure to delayed consequence handling. |
| `exploration` | resource visible from start | resource outside initial patch/randomized | self-directed exploration vs reactive policy | If removal changes the comparison by < 0.2, do not claim self-directed exploration; if >= 0.2, keep it and attribute a failure to exploration. |
| `midlife_change` | stable life conditions | A -> B -> A availability/rule change without signal | retention and re-learning vs fixed world | If removal changes the comparison by < 0.2, do not claim retention/change; if >= 0.2, keep it and attribute a failure to retention or adaptation. |

Additional control toggles for diagnostics (not all required in the first run):
`memory_off`/`learning_off`/`frozen_copy` brain ablations, `single_need` and `abundant_resources`
for baseline ceilings, and `steady` vs `change` as the false-change control. Every toggle has
the same observation and action contract; no toggle adds hidden fields to the observation.
The full toggle table is a configuration schema, not a large factorial grid; only the flags
needed to attribute a failure are run. Each single-factor comparison is itself a reinstated
decision: a factor whose removal is < 0.2 is not load-bearing and is not kept merely to enlarge
the feature list; a factor whose removal is >= 0.2 is retained and its failure mode is named
in the report.

### 3.3 Minimal organism-environment contract (versioned)

```text
World(spec_version, split, world_index)     # deterministic from (split, world_index) + flags
  initial_observation() -> Observation      # public only
  step(action: int) -> (Observation, done: bool)
  snapshot() / restore(snapshot)            # world + body; explicit, versioned
Body                                        # physiology + sensor apparatus, part of organism
  observation() -> Observation              # sensor patch + own need levels + last outcome
  apply(action) -> outcome                  # world/body transition; no reward leaking
Brain                                       # replaceable, persistent during life
  act(observation) -> int                   # observation only
  observe(observation, action, next_observation, outcome, done)
  snapshot() / restore(snapshot)
  counters: own_exp, delivered_exp, updates, replays, predictions, decisions
Runner/evaluator                            # owns seed, split, truth, checkpoints, metrics
```

- **Observation whitelist**: `version`, `sensor_patch`, `own_needs`, `last_outcome`, `done`.
  No `seed`, `split`, `world_index`, global position, true map, hidden schedule, phase/change
  label, task label, reward shaping, oracle field or other resident. `done` is public.
- **Actions and timing**: one action per tick; a transition is recorded as a real experience
  once; invalid actions are no-ops with a public failure outcome. Tick count is not a phase
  label; if a clock is needed for plotting it is evaluator-only.
- **Brain boundary**: `Brain` receives only `Observation`, `action`, next `Observation`,
  `outcome` and `done`; it never receives the `World`/`Body` object, seed, hidden truth or
  evaluator diagnostics. Its RNG and memory are part of brain state.
- **No reset**: `Runner` starts a fresh brain only at the start of a new independent run
  (or a documented fresh-twin control). Within a life, body and brain persist across all
  toggles/stages; probes operate on copies or read-only measurement hooks.
- **Brain swap without world rebuild**: world, body and brain have separate snapshots.
  `swap_brain(snapshot, brain_factory)` restores the same world+body snapshot, installs a new
  brain with no old brain memory, gives it the body's current public observation and continues.
  The new brain gets no world/body hidden state. A swap test checks that the same world/body
  snapshot + same future action sequence yields the identical world transition hash regardless
  of the brain, and that swapping cannot change already-recorded world state except through
  `step`. This is why `Resident(agent, env)` (`lab/skill_save.py:64-68`) must not be copied as
  one opaque object; the new schema keeps `world+body` separate from `brain`, versioned, with a
  separate hash for each and an explicit migration/refusal if versions differ.
- **Interpretation of `test` refusal**: any `evaluate(...)` API and CLI of the new world must
  refuse `split="test"` before writing output, with tests for both API and CLI, mirroring
  `lab/i1_env.py:35-40` and `lab/tests/test_skill_i0.py:422-435`.

### 3.4 Leakage and shortcut protection

- **Field/schema isolation**: the runner constructs `Observation` from an explicit whitelist;
  hidden world/body truth lives in an evaluator-only object. Unit tests assert the exact
  observation keys/values and that seeds, split names, schedules, true maps, change phases,
  evaluator labels and oracle components are absent. A brain receiving an observation has no
  Python reference to `World`, `Body` truth, runner or diagnostic objects.
- **Same-public-behaviour test**: two worlds with different hidden maps/schedules but identical
  public observations along a chosen short trace must produce the same brain decisions (same
  brain seed); changing hidden truth outside the current patch must not change the observation.
  This catches accidental truth leaks and privileged hooks.
- **Shortcut interventions**: start positions/resource placement randomized per seed; layouts
  and schedules held out across seeds; balanced need/resource availability; no fixed clock
  phase or fixed successful action pattern; `availability_change` and `delayed_consequence`
  toggles make a constant "consume visible resource" policy fail below the 0.8 target.
- **Evaluator separation**: metrics, checkpoints, oracle and diagnostic truth are computed
  only in evaluator code; `view=resident` and `view=evaluator` traces are separate as in
  `docs/architecture/observation-contract.md`; copied checkpoints cannot update the original;
  oracle/ceiling classes are marked and excluded from agent variants. No fresh-control or
  diagnostic object shares mutable state with the resident.
- **No test leakage**: all screening is `val`; calibration values are chosen on `train` only if
  needed; no model/mechanism selection on `test`; the final registered test block, when any,
  is separate and untouched until registered.

### 3.5 Control architectures and marked ceiling

All controls share the world spec, seeds, starts, actions, observation information and budgets;
the only difference is the brain/mechanism.

1. **Random** uniform legal action baseline (floor).
2. **Reactive/greedy** memoryless: move toward a visible matching resource/need, consume when
   on it; no map, no learning.
3. **Wall/edge-following explorer** with a simple local rule; exposes environment traps without
   memory of availability.
4. **Explicit-memory strong control**: records visited cells/resources in an explicit map,
   chooses a need (e.g. lowest level) and plans a shortest path with BFS/limited search; gets
   the same partial sensor only; no privileged map; this is a strong simple baseline.
5. **Tabular Q / count-based online learner** with the same experience budget, for credit
   assignment and exploration comparison.
6. **Candidate ablation**: same resident with `memory_off` / `learning_off` / frozen context,
   and matched fresh same-architecture twin (same classes, config, budgets, no prior life)
   for retention/plasticity comparisons.
7. **Marked evaluator-only ceiling**: true map/availability/need dynamics with the same action
   and tick limits; never an agent, only an upper reference; it may solve tasks with fully
   observed truth and is reported separately. If the ceiling is not above the floor by at
   least 0.2, the task is not informative.

No control is a scripted strategy inside the candidate brain; controls are separate
architectures and are labelled as such.

### 3.6 Measurable criteria (registered before each run; existing thresholds unchanged)

The following are **proposed for owner acceptance/registration before the first LOOP1 pilot**;
they do not modify any existing threshold or result. For every run, the primary endpoint and
all secondary endpoints are written before data collection; differences < 0.2 are
inconclusive; ceiling/floor effects are reported as inconclusive, not negative.

- **Normalized task score**: `(candidate - random) / (best_with_same_history - random)` with
  the practical target `>= 0.8`; `best_with_same_history` is an evaluator-only reference that
  sees the same observations/actions plus unlimited memory, never hidden truth; the marked
  ceiling is reported separately. A candidate is supported only if it is also `>= 0.2` above
  the strongest simple control on the primary endpoint and not at floor/ceiling.
- **Cost/experience targets** (reuse `docs/specs/practical-limits.md:39-56`): one fact 1-2
  experiments, simple action consequence <= 4, simple rule change <= 8 experiments to return,
  multi-step skill <= 100 attempts; retention loss of still-current knowledge <= 0.1; replays
  <= 32 per real experience; default resident mean CPU <= 0.4 ms/tick; further-learning ratio
  proposed <= 1.25x fresh after long life.
- **Environment discrimination**: for each toggle, the strongest simple control must be below
  0.8 (not saturated) and the marked ceiling above it by >= 0.2; random must be clearly below
  the ceiling; otherwise adjust difficulty once on `train`/`val` or record stop.

### 3.7 Measurements: adaptation, retention, plasticity, cost, continuity

Reported per world-seed row (not only a median): world seed, model/brain seed, lifecycle
length, experiences, delivered observations, replays, updates, predictions, decisions,
task/need score, and CPU/memory fields. All claims use `val` screening (3 seeds) or a
registered final block (>= 10 seeds, `test` only if registered and owner-approved).

- **Adaptation**: normalized score and experiences to criterion (0.8) after start; after a
  change (availability/rule) changed accuracy, recovery experiences, change-detection delay,
  false changes in the `steady` control; curves per checkpoint.
- **Retention**: still-current old-world score before and after new learning/change (A -> B ->
  A), loss = before - after; checkpoints at 0, 1 000, 10 000, 100 000 ticks where feasible;
  separate time, new-experience count and interference factors; report old-context/active-context
  retention separately where relevant.
- **Plasticity**: experiences to learn a new task after long life vs a matched fresh
  same-architecture twin with the same observation stream; ratio and absolute difference;
  memory/eviction/state growth and interference; capacity saturation flagged.
- **Cost and continuity**: CPU mean/p95/p99/max per tick and per update (process CPU; periodic
  and setup/save separated), RSS per resident/peak, state bytes and save/restore bytes/time,
  throughput (ticks/s) and population scaling only if needed; identical state+action hash after
  save/restore mid-life; no reset across stages; world/body/brain snapshots separated; brain
  swap hash check. Shared-host timings are marked non-citable; only quiet-host/Wyse measurements
  are citable.
- **Separate counters**: real experiences (`own_exp`), delivered observations
  (`delivered_exp`), memory replays, model weight/table updates, predictions and decisions are
  never merged. Pre-life/inborn training cost, if any, is reported separately in updates,
  episodes and CPU-minutes (default none).

### 3.8 Cost limits (Dell Wyse 5070 target)

From `docs/specs/requirements.md:13`: whole target simulation averages **30-40 % CPU**,
maximum **50 %**, 24/7. Existing practical CPU target is **<= 0.4 ms CPU per tick per resident**
on the reference host (`docs/specs/practical-limits.md:60-62`). Proposed derivative thresholds
for a future Wyse run (from `docs/experiments/perf-life.md:44-51`, reference only, not changed
here): P1 mean <= 0.40 ms/tick/resident; P2 p99 <= 2.00 ms, no stall > 50 ms; P3 peak RSS
<= 64 MiB/resident (population 16); P4 process RSS <= 512 MiB for 16; P5 state <= 16 MiB at
10 000 ticks; P6 16 residents >= 400 ticks/s total and <= 1.5x per-tick CPU vs population 1.
The current reference is **above** the per-tick target: I1d resident ~643 us/tick, state
~0.66-1.27 MB, RSS ~43-46 MiB per row in `docs/results/perf-life-merge-manifest.txt:36-44`;
I0 ~633 us/tick in `docs/results/perf-life-merge-manifest.txt:30-35`. These are shared-host,
non-citable, not Wyse; no adequacy conclusion is drawn. Any LOOP1 implementation must report
the same per-seed cost fields and must not claim Wyse compliance from a development host.

### 3.9 Architecture rejection conditions

An architecture/candidate is **not recommended** for M2 when any of the following holds
(record the result with its category):

1. **Validity/integrity**: leakage/shortcut test fails, privileged/oracle data reaches the
   brain, `test` is accepted, a registered threshold/result is changed, or save/restore/brain
   swap changes world state outside `step`/breaks continuity.
2. **Cost**: fails the owner's Wyse CPU/RAM/state target (30-40 % average, 50 % maximum) or
   exceeds the practical budgets without a written prior question; shared-host numbers never
   count as proof either way.
3. **Capability**: fails the normalized 0.8 target, fails to beat the strongest simple control
   by >= 0.2 on the primary endpoint, or remains < 0.2 different from it (inconclusive, not
   support) after the one allowed difficulty adjustment; floor/ceiling saturation blocks any
   architecture conclusion.
4. **Retention/plasticity**: loss of still-current knowledge > 0.1, simple rule recovery > 8
   experiments, or further-learning experience ratio > 1.25x matched fresh without a
   registered justification; memory eviction causing target degradation > 0.2.
5. **Reliance on hand-coded strategy**: passes only because of scripted exploration/target
   priorities or evaluator knowledge, or requires a privileged map/schedule/goal.
6. **Continuity**: cannot survive a continuous life across save/restore, brain swap and
   A -> B -> A without hidden resets or state growth outside budget.

Rejection is of the tested architecture at the tested scope, not a universal claim; negative
and inconclusive results stay in the registry.

## 4. Minimal implementation scope to decide M2 readiness

**Do not implement until the owner accepts this scope.** The smallest useful programme is a
harness + one small world + one candidate reuse wrapper + controls; no full world, population,
reproduction, GUI, new dependency or parallel duplicate algorithm.

### 4.1 Existing vs new components

| Component | Reuse existing | New code required |
|---|---|---|
| Split/seed/determinism | `lab/env.py:15-28` (`SPLITS`, `derive_seed`) and existing refusal pattern | Versioned world spec/flags and world-state hash; deterministic per `(split, world_index, flags)` |
| 2D geometry/sensor | `grid` primitives (`lab/grid.py:26-69`) and E3a cone/view ideas (`lab/e3a.py:67`) only if they fit | Small grid, local patch/occlusion, wall/blocked outcome, initial placement |
| Body/physiology/needs | Reuse *concepts* and reported measures of `lab/skill_needs.py:25-204`, not its 8-bit state | Two-need decay/refill/terminal body, resource stock/recharge, availability schedule, toggles |
| Brain candidate | Reuse the I1e default (`LatentModel` + `I0Agent` + `GapVoiAcquirer` + `LearnedVoiAgent`) as the first candidate only through a thin observation/action adapter; reuse save pattern and counters | Adapter for spatial observation/action, brain/body/world snapshot separation; no fork of latent/planning algorithms. If an existing 8-bit component needs a large rewrite, defer it instead of duplicating |
| Runner/controls/evaluator | `lab/perf_life.py` measurement style, observation-contract split `view=resident/evaluator`, `lab/agents.py` control patterns | Runner lifecycle/checkpoints/fresh twin, simple controls, marked ceiling, metrics, manifest, CLI refusing `test`, leakage tests |
| Save/resume | `lab/skill_save.py` checksum/atomic/version/refusal pattern; existing SAVE-1 continuity tests | Separate world/body/brain schema and hashes, migration refusal, brain-swap test; do not change existing save format/results |

### 4.2 Stages, order, dependencies and decisions

Each stage has a decision changed by positive and negative outcomes.

| Stage | Dependency | Minimal work | Decision (positive / negative) |
|---|---|---|---|
| **S0 Integrity harness** | none | World/body/brain contract, whitelist observation, deterministic world hash, separate snapshots, `test` refusal API+CLI, leakage tests, brain-swap hash test, save/restore continuity test; reuse `derive_seed`/existing refusal tests. No capability claim. | **Positive:** all tests pass and no privileged field reaches the brain -> S1 may calibrate. **Negative:** stop; fix harness; no resident comparison or M2 claim allowed. |
| **S1 Toggle/control calibration** | S0 | Run only controls (random, reactive, wall-follower, explicit-map planner, tabular Q) and marked ceiling on `train`/`val` with one-factor toggles; large difficulty jumps; record which settings separate controls and are below ceiling/floor. No candidate tuning. | **Positive:** at least one frozen setting has strongest simple control < 0.8, ceiling >= 0.8 by >= 0.2 over random, and one-toggle variants give distinct failure patterns -> freeze setting for S2. **Negative:** after one difficulty change, record stop/re-scope, no candidate architecture conclusion. |
| **S2 Closed-loop minimal candidate** | S1 frozen setting; S0 harness | One candidate (existing I1e `minimal` via adapter, or no candidate if adapter is unjustified) versus strongest simple control(s) and random + marked ceiling, same seeds/streams/budgets; per-seed scores, experiences/updates/replays/CPU/state; full-task plus one-toggle diagnostic run for any failure. | **Positive:** candidate reaches normalized >= 0.8 and >= 0.2 over strongest simple control on primary endpoint with valid cost -> S3. **Negative/inconclusive:** use single-toggle/ablation (memory/learning off, fresh twin) to name the failing mechanism; if inconclusive after one difficulty change, stop and record negative/unresolved; do not add broad mechanisms. |
| **S3 Life: adaptation, retention, plasticity** | S2 positive | A -> B -> A availability/rule change and steady control; checkpoints at 0, 1 000, 10 000, 100 000 ticks; matched fresh same-architecture twin; save/restore mid-life and brain-swap continuity; all measures separate per seed. | **Positive:** retention loss <= 0.1, simple change recovery <= 8 experiments, further learning <= 1.25x fresh, no leak/continuity failure -> evidence that the closed loop works; bring to owner for M2-readiness review. **Negative:** report which of retention/plasticity/adaptation fails; do not recommend M2, keep negative record and stop or target only that mechanism with owner approval. |
| **S4 Cost, brain swap and M2 evidence package** | S2/S3 (continuity tests can start in S0) | Quiet-host cost/P1-P6-style per-seed table, brain-swap with world/body snapshot, save/restore at long life, manifest (command, image, commit/dirty, seeds, config, JSON hash); owner clean Wyse run when available. | **Positive:** all integrity/swap/cost checks pass and owner accepts the evidence -> M2-0 readiness is a decision for the owner, not automatic. **Negative:** integrity or Wyse budget fails -> block M2 proposal and fix/reject architecture; development-host timings are not proof for Wyse. |

### 4.3 Risks and limits of this scope

- Existing latent/planning code assumes 8-bit `Item`/`OPS` and known goal items
  (`lab/skill.py:18-53`, `lab/skill_thinking.py:50-205`); a thin adapter may be small or may
  expose a real interface gap. Do not fork the algorithms; if the adapter becomes a rewrite,
  stop and return to owner with the measured gap instead of building a parallel mechanism.
- The mini-environment could collapse to a trivial visible-resource policy or a hidden fixed
  schedule; S1 one-toggle controls and the delayed/availability variants are the guard. If
  controls saturate, do not test a resident on it.
- Small samples (3 seeds/3 worlds) give only screening evidence; final claims need >= 10
  seeds registered before run and `test` untouched. Per-seed rows, failures and costs are
  mandatory; no median-only reporting.
- Evaluation probes/checkpoints could mutate resident memory; use copies and state hashes, and
  verify matched observation streams as in I1e/I1d.
- Memory/CPU growth in long life is unresolved (MEM2 round 2 mixed stabilization, contexts at
  cap 4, `docs/experiments/mem-growth2.md:437-511`); report persistently and do not infer Wyse
  fit from the development host.
- None of the proposed numbers is a new registered threshold; all are proposals for the owner
  to register before the first run, and this document does not authorize implementation or
  M2-0.

## Research validity (after, design round)

| # | Check against this design round |
|---|---|
| 0 | No new empirical run was executed in LOOP1; the new knowledge is the design/inventory and explicit decision structure for a structurally different 2D closed-loop family. It is worth compute only if the owner accepts a staged pilot; S0/S1 are designed to stop cheaply if controls or ceilings are uninformative. |
| 1 | Claims are limited to the proposed contract/family and `val`; no architecture ranking, no `test` claim, no claim that existing I1 failures generalize; M2-0 is not accepted and implementation is not started. |
| 2 | Leakage boundary and tests are specified: observation whitelist, no seed/split/map/schedule/label/truth/oracle fields, same-public-behaviour test, separate evaluator view, `test` refusal API+CLI, oracle only as marked ceiling; no new data or leaky component was added. |
| 3 | Controls include random, reactive, wall-follower, explicit-map planner, tabular Q, ablations and matched fresh twin, plus marked ceiling; all share observations/actions/seeds/budgets. |
| 4 | Discriminating difficulty is defined by one-factor toggles and S1 calibration with 0.2 threshold and explicit ceiling/floor inconclusive rule; no saturated task is used for a claim. |
| 5 | Fair comparison and separate accounting (experiences, delivered, replays, updates, predictions, CPU, memory/state) are specified and existing numbers are quoted only from their JSON-derived manifests; shared-host timings are marked non-citable. |
| 6 | Held-out seeds, parameter values, layouts/schedules and a new configuration are required; `test` is never touched in design or screening. |
| 7 | Required future reporting is per-seed rows, curves, failures, `n/a` recovery and min..max; this round has no new per-seed results because no run was allowed; existing cited numbers include per-seed/range evidence and their sample limits. |
| 8 | Lifelong design has one uninterrupted resident/body/brain across stages, separate brain/body/world snapshots for swap, long-life checkpoints and continuity; cost protocol and Wyse 30-40/50 % target plus P1-P6 proposals are stated, with existing reference above the 0.4 ms/tick target and explicitly not Wyse. |
| 9 | Next smallest test: owner decides whether to accept the design and authorize S0; then S1 calibration on controls before any resident comparison. If S0/S1 fails or S2 is inconclusive after one difficulty change, record stop; no broad matrix. |
