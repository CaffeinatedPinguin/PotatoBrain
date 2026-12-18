# NT4 E_early_context on the frozen CAL7 partial family (`val`, not citable)

New experiment document for the I1 continuation. Existing protocols, thresholds,
commands and results in [i1-protocol.md](i1-protocol.md),
[i1-continuation.md](i1-continuation.md), [i1-integration.md](i1-integration.md),
[i1-calibration.md](i1-calibration.md), [i1-transfer-diagnosis.md](i1-transfer-diagnosis.md),
[i1-nt2.md](i1-nt2.md), [i1-nt3.md](i1-nt3.md), [i1-nt2b.md](i1-nt2b.md),
[i1-calibration-partial.md](i1-calibration-partial.md) and the retention/memory
experiments are unchanged. Only `val` is used for the reported experiment; `train`
is used only to select the main evaluation budget by a rule fixed below. `test` is
refused by the API and the CLI.

## Phase 1: design registered before any run

### Question and difference from existing experiments

Question: on the frozen CAL7 `partial` family (two independent depth-4 composition
gadgets, four tasks = two per gadget), where fresh is calibrated to be intermediate
rather than normally at floor/ceiling, does the existing `E_early_context`
(`TrackedContext`) mechanism keep the advantage it showed numerically in NT3 over
the minimal resident and over the `overwrite` (`ModelAgent`) control, while retaining
old skill-A knowledge, avoiding false context changes in a no-change control, and
without uncontrolled memory growth? A negative or inconclusive result is a valid
answer.

Relation to existing work (`lab/i1_nt3.py`, `lab/i1_nt2b.py`,
`lab/i1_retention.py`, `lab/i1_calibration_partial.py`):
- NT3 (`docs/experiments/i1-nt3.md`) compared minimal A, fresh B, trust C,
  repeated-update D and early-context E with marked copy diagnostics on the frozen
  cal6 `detour6` level and then the harder `detour7` level. In both, the `change`
  fresh control was a 1.000 ceiling in all 30 world-seeds, so the whole change
  scenario was ceiling/inconclusive for D1/D2/mechanism claims; E's numeric +0.750
  over A was not a replicated adaptation benefit. NT4 is the follow-up on a task
  family with genuine partial outcomes, reusing NT3's runner helpers and model
  classes unchanged.
- NT2b (`lab/i1_nt2b.py`, `docs/experiments/i1-nt2b.md`) already established
  negative transfer and old-conflict/zero-knowledge diagnostics on the frozen CAL7
  `partial` family (64 observations, completed-model/skills variants). It did not
  compare `E_early_context` against `overwrite`, did not run a `steady` no-change
  control, an A -> B -> A return, checkpoint curves 0/16/32/64/128, separate
  self-acquisition assessment or train-selected main evaluation budget.
- RET1 (`lab/i1_retention.py`) measured memory mechanisms on repeated short
  practice-pair streams outside the integrated resident stages; NT4 keeps one
  uninterrupted I1 `Resident` with prior life stages and frozen task families.
- CAL7 (`lab/i1_calibration_partial.py`) calibrated and froze `partial` on train
  (fresh 46/96 = 0.479) and verified on val (31/60 = 0.517) with the default
  resident; NT4 uses that frozen family without re-calibration or val tuning.

### Sources actually read (2026-12-18)

- [Interference theory](https://en.wikipedia.org/wiki/Interference_theory):
  "Proactive interference is the interference of older memories with the retrieval
  of newer memories."; "Retroactive interference, also known as Retroactive
  inhibition, is the interference of newer memories with the retrieval of older
  memories."; "The effect of proactive interference was reduced when the test was
  immediate and when the new target list was different from the previously learned
  lists." This motivates separating old-life vs fresh acquisition on a new target
  world and measuring A -> B -> A return/retention; no biological mechanism is
  claimed to be simulated.
- [Context-dependent memory](https://en.wikipedia.org/wiki/Context-dependent_memory):
  "In psychology, context-dependent memory is the improved recall of specific
  episodes or information when the context present at encoding and retrieval are
  the same."; "changing the context between encoding and retrieval reduced the
  divers' ability to recall learned words."; and on environmental reinstatement,
  revisiting the original context can reactivate old memories. This motivates
  comparing context memory (`TrackedContext`) against immediate overwrite
  (`ModelAgent`) and measuring both a no-change control and an A -> B -> A return;
  no psychological theory is claimed as a tested mechanism here.
- Local [research-validity.md](research-validity.md) checklist read this round.
- No other external source was read this round; other literature is not cited.

### Existing code inspected and reused

- `lab/i1_nt3.py`: `evaluate`/`_run_world` are reused as the protocol source
  (`_generate_stream`, `_prior_life`, `_run_protocol`, `_step_observe`,
  `_measure_at`, `_memory_snapshot`, `_stat`, `_empty_acq`, strata/paired/summary
  helpers and `_meta`); NT4 adds only a thin adapter layer that selects the CAL7
  family, the four requested agent conditions and the train-selected main snapshot.
- `lab/i1_nt2b.py`: `ADAPTER` exposes CAL7 `partial` through the existing
  task-world/tasks interface; `CALIBRATION` records the frozen family metadata.
- `lab/i1_calibration_partial.py`: frozen `partial` world/tasks
  (`task_world`, `tasks_for_level`, `NEW_TASKS=4`, depth 4, two gadgets).
- `lab/i1_life.py`: `_i1e_resident`, `_i1e_fresh_transition`, `_i1e_signature`,
  `_stage1`, `_stage2`, `_stage5`, `GapVoiAcquirer`, `_observe_source`,
  `_raw_predict`, `_model_exact`, `_counts`, `_replays`, `_observation_hash`,
  `_peak_rss_kib`; unchanged.
- Existing model classes: `lab.skill_latent_life.LatentModel` (capacity 4) for
  minimal/fresh, `lab.skill_agents.ModelAgent` for overwrite and
  `lab.skill_belief.TrackedContext` for E_early_context; `I0Agent`/`TrueRules` for
  marked diagnostics and the marked evaluation-only ceiling.

### One simplest mechanism, arms and controls

No new learner, network, skill/SF feature or parallel mechanism is added. Each
agent arm differs only in the existing transition-memory class; planner, VOI,
acquirer, world/tasks, stages and budgets stay the existing minimal ones. Agents
see only `(item, op, result)` observations, planner state and task outcomes; no
rules, world identity, phase/change label, gadget label, reward-as-curiosity or
diagnostic label reaches an agent arm. Oracles/diagnostics run only on deep copies
and are marked.

| Condition | Agent? | Diagnostic? | Privileged? | Oracle? | What it is |
|---|---|---|---|---|---|
| `A_minimal` | yes | no | no | no | existing minimal I1e resident: `LatentModel` (capacity 4) + `I0Agent` + `GapVoiAcquirer` + `LearnedVoiAgent`, stages 1,2,5 then B/return |
| `B_fresh` | yes | no | no | no | same minimal architecture with no prior life, fed the identical B and return observation streams |
| `C_overwrite` | yes | no | no | no | arm A with transition model replaced by existing `ModelAgent` (last result overwrites immediately) |
| `E_early_context` | yes | no | no | no | arm A with transition model replaced by existing `TrackedContext` (immediate context switch/create on an exact contradiction) |
| `diag_remove_old_conflicting` | no | yes | yes | yes | privileged copy of A at the main checkpoint with stored exact entries contradicting the target world removed from `agent.model` |
| `diag_zero_old_knowledge` | no | yes | yes | no | privileged diagnostic copy of A at the main checkpoint with `agent.model` replaced by a fresh minimal model replaying the same main-budget B observations |
| `diag_diagnostic_model` | no | yes | yes | yes | privileged copy of A at the main checkpoint with `agent.model = TrueRules(target)` and the same limited planner |
| `diag_ceiling` | no | yes | yes | yes | marked evaluation-only `I0Agent(TrueRules(target), seed)` ceiling |

The frozen CAL7 `partial` family (`family=partial_gadgets`, depth 4, two gadgets,
two tasks per gadget, `NEW_TASKS=4`) is used as verified on `val` by CAL7; no new
calibration or tuning on val is performed. The strong control is the current
minimal resident A; `overwrite` is the established simple memory rule; `B_fresh`
controls prior-life interference; `steady` is the no-change control; marked copy
diagnostics test old-conflict removal, zeroed prior knowledge and correct-model
planner sufficiency.

### Protocol, streams, budgets and separate measures

- Prior life: stages 1, 2 and 5 of the existing minimal I1e protocol on the old I1
  world (`knowledge_stream` 32, `A_TASKS=4` own tasks, `A_ASSESS=8` held assessment
  tasks, `CHANGE_PROBES=48`, `CHANGE_TASKS=8`, `CHANGE_TARGET=0.8`), one
  uninterrupted `Resident` per arm. The prior life world/task lists/seeds are
  identical; the mechanism is active from the start of life.
- Two scenarios per world-seed:
  - `change`: B target is the frozen CAL7 `partial` world/tasks (new world relative
    to the old A world); return A feeds observations from the old I1 world.
  - `steady`: **no environment change control** with the same stream lengths and
    protocol on the old I1 world; return A is the old world too. It measures false
    context/trust changes, retention and memory growth when nothing changed.
- B adaptation stream: 128 observations per world-seed, checkpoints
  **0/16/32/64/128**. The stream is generated once per world-seed by a neutral
  fresh minimal `GapVoiAcquirer` on the target world starting at the first target
  task's start and then fed in the identical order to A/C/E and B_fresh; its
  ordered SHA-256 must match for every arm and fresh, else `RuntimeError`.
- Return A stream: 64 observations from the old I1 world generated once per
  world-seed by a fresh minimal `GapVoiAcquirer` from a distinct seed/start, fed
  identically to every arm and fresh, with the same SHA-256 check (A -> B -> A).
- Separate self-directed acquisition assessment: on a deep copy of each mechanism
  arm after the prior life, B is replayed with the arm choosing its own 128
  observations through its own existing `GapVoiAcquirer`; its own stream hash is
  recorded, not compared as a matched stream, and it is reported apart (never
  mixed into causal contrasts).
- **Main evaluation budget (fixed before val):** the decision checkpoint is fixed
  on `train` by the pre-registered rule below and recorded in the manifest; the
  full checkpoints 0/16/32/64/128 are still reported, and the main checkpoint is
  not chosen or changed after seeing val results.
- Measures per world-seed: target frozen solved rate at every checkpoint and at
  the main checkpoint; recovery experiences to `NEW_TARGET=0.5`; target
  shortest-path prediction rate/missing/wrong, frozen prediction mismatch/missing
  and planner nodes; old skill-A task rate before B, at main and after return; old
  unchanged/changed probe accuracy; forgetting (old-rate/probe drop); acquisition
  wrong predictions, conflicts, context changes and false prediction changes;
  model counters (`switches`, `creates`, `evictions`, `rejected`, `decays`,
  `changes`); state bytes and memory components (`contexts`, `pairs`, `log`,
  `beliefs`, `pend`); experiences, own/delivered observations, updates,
  predictions, replays, organism vs diagnostic CPU and peak RSS separately; condition
  role metadata. CPU and RSS are shared-host/parallel and not citable.

### Pre-registered main-budget selection on `train`

Rule (implemented as `select_main_checkpoint` before running the val experiment):
on `train`, 8 worlds (`0..7`) x seeds `0,1,2`, `change` scenario only, compute the
fresh `B_fresh` solved rate at checkpoints 16/32/64/128 (24 world-seed rows per
checkpoint). A checkpoint is **non-saturated** when strictly more than half of
world-seed rows have `0 < fresh < 1` and the pooled fresh rate is strictly inside
`(0.2, 0.8)`. Select the non-saturated checkpoint minimizing
`|pooled fresh - 0.5|`, tie-break smaller checkpoint. If none qualifies, select
the checkpoint maximizing the count of `other` rows, then minimizing
`|pooled fresh - 0.5|`, then smaller checkpoint, and record floor/ceiling
dominance explicitly as a result. The chosen checkpoint is the main evaluation
budget used for all claimed comparisons; the full checkpoint curves remain
descriptive.

### Registered criteria and decisions before the run

Criteria are fixed here before any run and are not changed after seeing results:

- **Practical threshold and uncertainty**: a paired solved-rate difference
  `condition - reference` is practically relevant only when its magnitude is
  `>= 0.2`; differences `< 0.2` are inconclusive, not a positive or negative claim.
  We report per-world-seed paired differences, per-seed medians and per-world
  min..max ranges, and descriptive pooled Wilson 95% intervals over tasks
  (world-correlated, not a significance claim). Failure to reach the 0.2 practical
  threshold is kept apart from statistical uncertainty (wide intervals/spreads are
  reported as uncertainty).
- **Fresh-rate strata**: every world-seed is classified by its `B_fresh` solved
  rate at the main checkpoint in that scenario into `floor` (`fresh = 0`), `ceiling`
  (`fresh = 1`) or `other` (`0 < fresh < 1`); paired differences are reported per
  world-seed, overall per scenario, per seed and per stratum with `n`, median and
  min..max range. Floor and ceiling cells are flagged as inconclusive for
  architecture comparison; a `1.0` fresh rate is a saturation ceiling that
  requires a harder control and cannot establish mechanism superiority.
- **D1 (negative transfer on change)**: if the median per-world-seed
  `A_minimal - B_fresh` at the main checkpoint is `<= -0.2` (reported also overall,
  per seed and per stratum), negative transfer is replicated on this frozen level;
  if `> -0.2` (including ties/inconclusive/floor/ceiling) it is inconclusive on
  those worlds, not a mechanism result. If fresh remains in floor/ceiling in the
  majority of world-seeds, that is recorded explicitly as the result.
- **D2 (E_early_context retains its advantage)**: `E_early_context` shows a retained
  adaptation benefit if the median per-world-seed `E_early_context - A_minimal`
  at the main checkpoint is `>= +0.2` (reported overall, per seed and per world);
  `E_early_context - B_fresh >= +0.2` additionally indicates it exceeds the fresh
  control. If the median is `< +0.2` (including negative), no retained benefit is
  demonstrated (negative result). The same paired summaries are reported for
  `C_overwrite - A_minimal` and `C_overwrite - B_fresh`.
- **D3 (retention constraint)**: significant retention loss is declared for an arm
  if at the main checkpoint or after return its old skill-A task rate or old
  unchanged-probe accuracy is `>= 0.2` below its own pre-B value, or its old-task
  retention is `>= 0.2` below baseline A at that checkpoint. A mechanism is
  accepted as self-limiting only if it passes D2 **and** has no significant
  retention loss.
- **D4 (memory-growth and no-change constraint)**: uncontrolled memory growth is
  declared if final (after return) state bytes `> 2x` baseline A final state bytes,
  or any model memory component (`contexts`, pairs, `log`, `beliefs`, `pend`)
  exceeds `2x` baseline A final with an absolute excess above 64 entries (for
  contexts: `> max(4, 2x baseline)`). A mechanism is accepted only with controlled
  growth. The `steady` no-change control must not show false context/cause switches
  or false changes/decays; if it does, that is recorded as a false-change failure
  (counts and medians reported). Forgetting/false changes are reported separately
  from statistical uncertainty.
- **D5 (existing diagnostic controls, marked privileged)**: if
  `diag_remove_old_conflicting - A_minimal >= +0.2` or
  `diag_zero_old_knowledge - A_minimal >= +0.2` or
  `diag_diagnostic_model - A_minimal >= +0.2` at the main checkpoint, the
  corresponding diagnostic copy is associated with recovery in this configuration;
  it is an association only and is never an agent arm. `diag_ceiling=1.0` is the
  marked expected ceiling; a `1.0` result for any non-ceiling condition requires a
  harder control and is not accepted as superiority.
- **D6 (what the result changes)**: if `E_early_context` passes D2 with D3 and D4
  satisfied on a non-saturated main checkpoint and stays stable in `steady`, record
  that the existing mechanism retains its advantage here and propose a follow-up
  with owner approval (no runtime edit or promotion by this task, no new
  mechanism). If an arm improves adaptation but fails D3 or D4, reject it on that
  tradeoff. If no arm passes D2, record a negative result, keep the minimal default,
  add no mechanism, and run only the smallest next discriminating test (for example
  a written targeted old-conflict/context question). If floor/ceiling saturation
  dominates the main checkpoint, record that explicitly as a result and stop broad
  tuning rather than claiming an architecture effect; if D1 fails, report the
  inconclusive replication.
- **Stream and safety checks**: identical B/return stream hashes across A/C/E and
  B_fresh; task/seed/world equality; any hash or budget mismatch raises
  `RuntimeError` and is a failure, not a result. `test` refused; no oracle inside
  agent arms; diagnostics only on deep copies and marked privileged; existing
  results, thresholds and commands are untouched; CPU under parallel load is not
  citable.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: NT3's `change` comparison was ceiling/inconclusive on detour6 and detour7, so whether the existing early-context mechanism actually helps adaptation on a non-saturated, partially credited family is still open; this low-compute frozen-CAL7 val pilot decides whether E's advantage holds or is rejected/inconclusive, with a train-selected main budget rather than cherry-picking a checkpoint. |
| 1 | Claim and limits: only the frozen CAL7 `partial` family on `val`, old I1 skill-A world, existing minimal resident, existing `LatentModel`/`ModelAgent`/`TrackedContext` arms and marked diagnostic copies/ceiling, 128 B + 64 return observations, 4 partial tasks and 8 old skill-A assessment tasks per world-seed; no `test`, no general intelligence, no new algorithm, no biological claim, no mechanism promotion in this task. |
| 2 | Shortcuts/leakage: agents see only `(item, op, result)` observations, planner state and task outputs; no rules, level/family/gadget/phase/change label, hidden facts, reward-as-curiosity or diagnostic label reaches an agent arm. Matched B/return streams are generated independently and checked by ordered SHA-256 across arms and fresh; diagnostics use truth only on marked copies/ceiling; `test` is refused by API and CLI; the main budget rule uses train fresh data only. |
| 3 | Controls: same-world/task/seed/stream fresh B; baseline minimal A as the current strong solution; existing `overwrite` as a simple memory-rule control; existing `E_early_context` treatment; no-change `steady` control for false changes/retention/memory; marked privileged copy ablations and correct-model/ceiling; self-acquisition reported separately on copies; hash/budget checks raise on mismatch. |
| 4 | Discriminating difficulty: CAL7 `partial` was calibrated on train and verified on val with intermediate fresh rates near 0.5 rather than all-or-nothing detour6; nevertheless the fresh rate at each checkpoint is measured and every world-seed is classified floor/ceiling/other, the main checkpoint is selected on train by the registered non-saturation rule, and if floor/ceiling still dominates it is reported explicitly as a result rather than hidden. Differences `< 0.2` are inconclusive and floor/ceiling rows are not causal proof. |
| 5 | Fair comparison: same worlds, seeds, frozen task slices, prior life, observation order for matched comparisons, action/tick/node budgets and components except the named existing memory class; experiences, own/delivered, updates, predictions, replays, organism vs diagnostic CPU, state bytes/RSS and memory components are reported apart; shared-host CPU/RSS are non-citable. |
| 6 | Generalization: only `val` world-seed instances of the frozen CAL7 `partial` family plus old held-out skill-A tasks/probes; train is used only for the pre-registered budget selection; no tuning on val, no `test`, not a new task-family generalization claim. |
| 7 | Outcomes/uncertainty: per-world-seed rows, per-seed medians and per-world min..max ranges, pooled descriptive Wilson intervals over tasks, checkpoint curves 0/16/32/64/128, floor/ceiling/other strata, failures/saturation flagged; failure to meet the 0.2 practical threshold is kept apart from statistical uncertainty; no CI/p-value claim. |
| 8 | Lifelong/cost: one uninterrupted `Resident` per arm carries stages 1,2,5 then B and return A; all diagnostics are deep copies; self-directed acquisition is assessed separately on copies; experiences/replays/updates/CPU/RSS/state/memory growth and diagnostic CPU reported separately; no skills/SF added. |
| 9 | Next smallest test: decided by D1-D6 - if E passes D2 with D3/D4 satisfied on non-saturated val, only a follow-up proposal with owner approval (no promotion here); a D3/D4 tradeoff rejects the mechanism; no D2 pass records a negative result with no new mechanism; if floor/ceiling dominates, record it explicitly and stop broad tuning instead of retuning on val; `test` stays unused. |

## Phase 2: train budget selection (recorded before the val run)

Run in `python:3.13.18-slim` inside the gate container through a temporary NT4
probe, base commit `17285df` with `dirty: yes` (the worker harness forbids
committing; see manifest), `workers=2`, command
`python -m lab.i1_nt4 --mode train-budget --split train --worlds 8 --seeds 0,1,2
--jobs 2 --commit 17285df --dirty yes --image python:3.13.18-slim --out
lab/runs/i1-nt4-train-budget.json`. Only `train` was used; `test` was never
touched. The pre-registered rule selected **main checkpoint 64** (`non_saturated=True`):
checkpoint 64 has 13/24 `other` rows and pooled fresh 0.562, the only checkpoint
qualifying as non-saturated (`other > 12` and pooled in `(0.2, 0.8)`); 16 and 32
are floor-dominated and 128 is ceiling-dominated. The full checkpoint curves
0/16/32/64/128 remain descriptive; all claimed comparisons below use the fixed
main checkpoint 64 selected here before running `val`.

Fresh `B_fresh` rates on train `change` per world-seed:
| world | seed | 16 | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.000 | 0.500 | 1.000 | 1.000 |
| 0 | 1 | 0.000 | 0.000 | 0.500 | 1.000 |
| 0 | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| 1 | 0 | 0.500 | 0.500 | 1.000 | 1.000 |
| 1 | 1 | 0.000 | 0.000 | 0.500 | 1.000 |
| 1 | 2 | 0.000 | 0.000 | 0.000 | 1.000 |
| 2 | 0 | 0.000 | 0.000 | 1.000 | 1.000 |
| 2 | 1 | 0.000 | 0.500 | 0.500 | 1.000 |
| 2 | 2 | 0.000 | 0.000 | 1.000 | 1.000 |
| 3 | 0 | 0.000 | 0.500 | 1.000 | 1.000 |
| 3 | 1 | 0.000 | 0.000 | 1.000 | 1.000 |
| 3 | 2 | 0.000 | 0.000 | 0.500 | 1.000 |
| 4 | 0 | 0.000 | 0.000 | 0.000 | 0.500 |
| 4 | 1 | 0.000 | 0.000 | 0.500 | 1.000 |
| 4 | 2 | 0.000 | 0.500 | 0.500 | 1.000 |
| 5 | 0 | 0.000 | 0.000 | 0.500 | 1.000 |
| 5 | 1 | 0.000 | 0.000 | 0.500 | 1.000 |
| 5 | 2 | 0.000 | 0.000 | 0.000 | 0.500 |
| 6 | 0 | 0.000 | 0.000 | 1.000 | 1.000 |
| 6 | 1 | 0.000 | 0.000 | 0.500 | 1.000 |
| 6 | 2 | 0.000 | 0.000 | 0.500 | 1.000 |
| 7 | 0 | 0.000 | 0.000 | 0.500 | 1.000 |
| 7 | 1 | 0.000 | 0.500 | 0.500 | 1.000 |
| 7 | 2 | 0.000 | 0.500 | 1.000 | 1.000 |

Train checkpoint summary (24 world-seed rows per checkpoint):
| chunk | n | other | floor | ceiling | pooled |
| --- | --- | --- | --- | --- | --- |
| 16 | 24 | 1 | 23 | 0 | 0.021 |
| 32 | 24 | 7 | 17 | 0 | 0.146 |
| 64 | 24 | 13 | 4 | 7 | 0.562 |
| 128 | 24 | 2 | 0 | 22 | 0.958 |

## Results on `val` (10 worlds 0..9 x seeds 0,1,2 = 30 world-seeds per scenario)

Run in `python:3.13.18-slim` with the pre-registered main checkpoint 64, base
commit `17285df` (`dirty: yes`; worker harness does not commit), command
`python -m lab.i1_nt4 --split val --worlds 10 --seeds 0,1,2 --jobs 2 --level
partial --main-checkpoint 64 --commit 17285df --dirty yes --image
python:3.13.18-slim --out lab/runs/i1-nt4-val.json`. All 60 world-seed rows pass
the ordered SHA-256 B/return stream checks across A/C/E and B_fresh and the
128+64 observation budget (mismatch would raise `RuntimeError`). `test` was never
used and remains refused. Tables below were rendered from the JSON report by a
small probe script (`nt4.render_report`); raw JSON is git-ignored and not
committed. CPU is shared-host/parallel and not citable; `peak_rss_kib` is
process-level (`36,580` KiB per row) and also not citable. `self_acquisition`
is reported separately on copies and never mixed into causal contrasts.

split=val worlds=10 seeds=[0, 1, 2] level=partial main_checkpoint=64 chunks=[16, 32, 64, 128] scenarios=['change', 'steady'] conditions=['A_minimal', 'B_fresh', 'C_overwrite', 'E_early_context', 'diag_remove_old_conflicting', 'diag_zero_old_knowledge', 'diag_diagnostic_model', 'diag_ceiling']

Condition roles (marked diagnostics/oracles are never agent arms): A_minimal agent=yes diagnostic=no privileged=no oracle=no, B_fresh agent=yes diagnostic=no privileged=no oracle=no, C_overwrite agent=yes diagnostic=no privileged=no oracle=no, E_early_context agent=yes diagnostic=no privileged=no oracle=no, diag_remove_old_conflicting agent=no diagnostic=yes privileged=yes oracle=yes, diag_zero_old_knowledge agent=no diagnostic=yes privileged=yes oracle=no, diag_diagnostic_model agent=no diagnostic=yes privileged=yes oracle=yes, diag_ceiling agent=no diagnostic=yes privileged=yes oracle=yes.

Main evaluation budget: 64 B observations (fixed on train before val).
Condition solved rate at main checkpoint per world-seed.
| scenario | world | seed | stratum | A_minimal | B_fresh | C_overwrite | E_early_context | diag_remove_old_conflicting | diag_zero_old_knowledge | diag_diagnostic_model | diag_ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | 0 | ceiling | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 0 | 0 | other | 0.875 | 0.250 | 0.875 | 0.875 | 1.000 | 0.500 | 1.000 | 1.000 |
| change | 0 | 1 | other | 0.000 | 0.500 | 0.250 | 0.500 | 1.000 | 0.500 | 1.000 | 1.000 |
| steady | 0 | 1 | other | 0.875 | 0.250 | 0.875 | 0.875 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 0 | 2 | ceiling | 0.250 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 0 | 2 | other | 0.875 | 0.250 | 0.875 | 0.875 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 1 | 0 | ceiling | 0.000 | 1.000 | 0.250 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 |
| steady | 1 | 0 | other | 0.875 | 0.750 | 1.000 | 1.000 | 1.000 | 0.625 | 1.000 | 1.000 |
| change | 1 | 1 | other | 0.250 | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 1 | 1 | other | 0.875 | 0.625 | 1.000 | 1.000 | 1.000 | 0.625 | 1.000 | 1.000 |
| change | 1 | 2 | other | 0.000 | 0.500 | 0.000 | 0.500 | 1.000 | 0.500 | 1.000 | 1.000 |
| steady | 1 | 2 | other | 1.000 | 0.875 | 0.875 | 0.625 | 1.000 | 0.750 | 1.000 | 1.000 |
| change | 2 | 0 | other | 0.000 | 0.500 | 0.250 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 2 | 0 | other | 0.875 | 0.250 | 0.625 | 0.625 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 2 | 1 | ceiling | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 2 | 1 | other | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 0.625 | 1.000 | 1.000 |
| change | 2 | 2 | other | 0.000 | 0.500 | 0.250 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 2 | 2 | other | 1.000 | 0.250 | 1.000 | 0.625 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 3 | 0 | ceiling | 0.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 3 | 0 | other | 1.000 | 0.875 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 1.000 |
| change | 3 | 1 | ceiling | 0.750 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 3 | 1 | other | 0.625 | 0.750 | 0.750 | 0.375 | 1.000 | 0.750 | 1.000 | 1.000 |
| change | 3 | 2 | other | 0.000 | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 3 | 2 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 4 | 0 | other | 0.000 | 0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 4 | 0 | other | 1.000 | 0.750 | 0.875 | 0.875 | 1.000 | 0.625 | 1.000 | 1.000 |
| change | 4 | 1 | other | 0.000 | 0.500 | 0.250 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 4 | 1 | other | 0.875 | 0.625 | 0.375 | 0.375 | 1.000 | 0.625 | 1.000 | 1.000 |
| change | 4 | 2 | other | 0.000 | 0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 4 | 2 | other | 0.625 | 0.750 | 0.625 | 0.375 | 1.000 | 0.875 | 1.000 | 1.000 |
| change | 5 | 0 | other | 0.250 | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 5 | 0 | other | 0.500 | 0.750 | 1.000 | 0.625 | 0.750 | 0.750 | 1.000 | 1.000 |
| change | 5 | 1 | other | 0.000 | 0.500 | 0.000 | 0.500 | 1.000 | 0.500 | 1.000 | 1.000 |
| steady | 5 | 1 | ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 5 | 2 | ceiling | 0.000 | 1.000 | 0.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 5 | 2 | other | 0.750 | 0.375 | 1.000 | 0.375 | 1.000 | 0.375 | 1.000 | 1.000 |
| change | 6 | 0 | other | 0.000 | 0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 6 | 0 | other | 1.000 | 0.750 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 |
| change | 6 | 1 | floor | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| steady | 6 | 1 | other | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 6 | 2 | other | 0.000 | 0.500 | 0.250 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 6 | 2 | other | 0.750 | 0.500 | 0.625 | 0.625 | 0.750 | 0.625 | 1.000 | 1.000 |
| change | 7 | 0 | other | 0.250 | 0.500 | 0.250 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 7 | 0 | other | 1.000 | 0.875 | 1.000 | 1.000 | 1.000 | 0.875 | 1.000 | 1.000 |
| change | 7 | 1 | ceiling | 0.000 | 1.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 | 1.000 |
| steady | 7 | 1 | other | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 |
| change | 7 | 2 | floor | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| steady | 7 | 2 | other | 1.000 | 0.375 | 1.000 | 1.000 | 1.000 | 0.375 | 1.000 | 1.000 |
| change | 8 | 0 | other | 0.250 | 0.500 | 0.500 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 8 | 0 | other | 0.750 | 0.750 | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 1.000 |
| change | 8 | 1 | ceiling | 0.500 | 1.000 | 0.500 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 8 | 1 | other | 0.875 | 0.875 | 0.875 | 0.875 | 1.000 | 0.875 | 1.000 | 1.000 |
| change | 8 | 2 | other | 0.000 | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 8 | 2 | other | 0.875 | 0.375 | 1.000 | 1.000 | 1.000 | 0.375 | 1.000 | 1.000 |
| change | 9 | 0 | other | 0.250 | 0.500 | 0.250 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 9 | 0 | ceiling | 0.875 | 1.000 | 0.625 | 0.625 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 9 | 1 | floor | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 |
| steady | 9 | 1 | ceiling | 0.875 | 1.000 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 9 | 2 | other | 0.250 | 0.500 | 0.250 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 |
| steady | 9 | 2 | other | 1.000 | 0.625 | 1.000 | 1.000 | 1.000 | 0.625 | 1.000 | 1.000 |

Paired differences at main checkpoint per world-seed (condition - A_minimal; arm - B_fresh).
| scenario | world | seed | B_fresh-A | C_overwrite-A | E_early_context-A | diag_remove_old_conflicting-A | diag_zero_old_knowledge-A | diag_diagnostic_model-A | diag_ceiling-A | C_overwrite-fresh | E_early_context-fresh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | 0 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | 0.000 |
| steady | 0 | 0 | -0.625 | 0.000 | 0.000 | 0.125 | -0.375 | 0.125 | 0.125 | 0.625 | 0.625 |
| change | 0 | 1 | 0.500 | 0.250 | 0.500 | 1.000 | 0.500 | 1.000 | 1.000 | -0.250 | 0.000 |
| steady | 0 | 1 | -0.625 | 0.000 | 0.000 | 0.125 | -0.625 | 0.125 | 0.125 | 0.625 | 0.625 |
| change | 0 | 2 | 0.750 | 0.250 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -0.500 | 0.000 |
| steady | 0 | 2 | -0.625 | 0.000 | 0.000 | 0.125 | -0.625 | 0.125 | 0.125 | 0.625 | 0.625 |
| change | 1 | 0 | 1.000 | 0.250 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | -0.750 | 0.000 |
| steady | 1 | 0 | -0.125 | 0.125 | 0.125 | 0.125 | -0.250 | 0.125 | 0.125 | 0.250 | 0.250 |
| change | 1 | 1 | 0.250 | -0.250 | 0.250 | 0.250 | 0.250 | 0.750 | 0.750 | -0.500 | 0.000 |
| steady | 1 | 1 | -0.250 | 0.125 | 0.125 | 0.125 | -0.250 | 0.125 | 0.125 | 0.375 | 0.375 |
| change | 1 | 2 | 0.500 | 0.000 | 0.500 | 1.000 | 0.500 | 1.000 | 1.000 | -0.500 | 0.000 |
| steady | 1 | 2 | -0.125 | -0.125 | -0.375 | 0.000 | -0.250 | 0.000 | 0.000 | 0.000 | -0.250 |
| change | 2 | 0 | 0.500 | 0.250 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | -0.250 | 0.000 |
| steady | 2 | 0 | -0.625 | -0.250 | -0.250 | 0.125 | -0.625 | 0.125 | 0.125 | 0.375 | 0.375 |
| change | 2 | 1 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | -1.000 |
| steady | 2 | 1 | -0.500 | 0.000 | 0.000 | 0.000 | -0.375 | 0.000 | 0.000 | 0.500 | 0.500 |
| change | 2 | 2 | 0.500 | 0.250 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 | -0.250 | -0.500 |
| steady | 2 | 2 | -0.750 | 0.000 | -0.375 | 0.000 | -0.750 | 0.000 | 0.000 | 0.750 | 0.375 |
| change | 3 | 0 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | 0.000 |
| steady | 3 | 0 | -0.125 | 0.000 | 0.000 | 0.000 | -0.125 | 0.000 | 0.000 | 0.125 | 0.125 |
| change | 3 | 1 | 0.250 | -0.500 | -0.500 | 0.250 | 0.250 | 0.250 | 0.250 | -0.750 | -0.750 |
| steady | 3 | 1 | 0.125 | 0.125 | -0.250 | 0.375 | 0.125 | 0.375 | 0.375 | 0.000 | -0.375 |
| change | 3 | 2 | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | -0.500 | 0.000 |
| steady | 3 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 4 | 0 | 0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 | -0.500 | -0.500 |
| steady | 4 | 0 | -0.250 | -0.125 | -0.125 | 0.000 | -0.375 | 0.000 | 0.000 | 0.125 | 0.125 |
| change | 4 | 1 | 0.500 | 0.250 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | -0.250 | 0.000 |
| steady | 4 | 1 | -0.250 | -0.500 | -0.500 | 0.125 | -0.250 | 0.125 | 0.125 | -0.250 | -0.250 |
| change | 4 | 2 | 0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 | -0.500 | -0.500 |
| steady | 4 | 2 | 0.125 | 0.000 | -0.250 | 0.375 | 0.250 | 0.375 | 0.375 | -0.125 | -0.375 |
| change | 5 | 0 | 0.250 | -0.250 | 0.250 | 0.250 | 0.250 | 0.750 | 0.750 | -0.500 | 0.000 |
| steady | 5 | 0 | 0.250 | 0.500 | 0.125 | 0.250 | 0.250 | 0.500 | 0.500 | 0.250 | -0.125 |
| change | 5 | 1 | 0.500 | 0.000 | 0.500 | 1.000 | 0.500 | 1.000 | 1.000 | -0.500 | 0.000 |
| steady | 5 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 5 | 2 | 1.000 | 0.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | -0.750 |
| steady | 5 | 2 | -0.375 | 0.250 | -0.375 | 0.250 | -0.375 | 0.250 | 0.250 | 0.625 | 0.000 |
| change | 6 | 0 | 0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 | -0.500 | -0.500 |
| steady | 6 | 0 | -0.250 | 0.000 | 0.000 | 0.000 | -0.250 | 0.000 | 0.000 | 0.250 | 0.250 |
| change | 6 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| steady | 6 | 1 | -0.750 | 0.000 | 0.000 | 0.000 | -0.750 | 0.000 | 0.000 | 0.750 | 0.750 |
| change | 6 | 2 | 0.500 | 0.250 | 0.000 | 0.500 | 0.500 | 1.000 | 1.000 | -0.250 | -0.500 |
| steady | 6 | 2 | -0.250 | -0.125 | -0.125 | 0.000 | -0.125 | 0.250 | 0.250 | 0.125 | 0.125 |
| change | 7 | 0 | 0.250 | 0.000 | 0.250 | 0.250 | 0.250 | 0.750 | 0.750 | -0.250 | 0.000 |
| steady | 7 | 0 | -0.125 | 0.000 | 0.000 | 0.000 | -0.125 | 0.000 | 0.000 | 0.125 | 0.125 |
| change | 7 | 1 | 1.000 | 0.000 | 0.000 | 0.500 | 1.000 | 1.000 | 1.000 | -1.000 | -1.000 |
| steady | 7 | 1 | -0.500 | 0.000 | 0.000 | 0.000 | -0.500 | 0.000 | 0.000 | 0.500 | 0.500 |
| change | 7 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| steady | 7 | 2 | -0.625 | 0.000 | 0.000 | 0.000 | -0.625 | 0.000 | 0.000 | 0.625 | 0.625 |
| change | 8 | 0 | 0.250 | 0.250 | -0.250 | 0.250 | 0.250 | 0.750 | 0.750 | 0.000 | -0.500 |
| steady | 8 | 0 | 0.000 | 0.250 | 0.250 | 0.250 | 0.000 | 0.250 | 0.250 | 0.250 | 0.250 |
| change | 8 | 1 | 0.500 | 0.000 | -0.500 | 0.500 | 0.500 | 0.500 | 0.500 | -0.500 | -1.000 |
| steady | 8 | 1 | 0.000 | 0.000 | 0.000 | 0.125 | 0.000 | 0.125 | 0.125 | 0.000 | 0.000 |
| change | 8 | 2 | 0.500 | 0.000 | 0.500 | 0.500 | 0.500 | 1.000 | 1.000 | -0.500 | 0.000 |
| steady | 8 | 2 | -0.500 | 0.125 | 0.125 | 0.125 | -0.500 | 0.125 | 0.125 | 0.625 | 0.625 |
| change | 9 | 0 | 0.250 | 0.000 | 0.250 | 0.250 | 0.250 | 0.750 | 0.750 | -0.250 | 0.000 |
| steady | 9 | 0 | 0.125 | -0.250 | -0.250 | 0.125 | 0.125 | 0.125 | 0.125 | -0.375 | -0.375 |
| change | 9 | 1 | 0.000 | 0.500 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 0.500 | 0.000 |
| steady | 9 | 1 | 0.125 | 0.000 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | -0.125 | 0.000 |
| change | 9 | 2 | 0.250 | 0.000 | -0.250 | 0.250 | 0.250 | 0.750 | 0.750 | -0.250 | -0.500 |
| steady | 9 | 2 | -0.375 | 0.000 | 0.000 | 0.000 | -0.375 | 0.000 | 0.000 | 0.375 | 0.375 |

Checkpoint curves 0/16/32/64/128, main checkpoint, recovery and separate self-acquisition main value per seed per arm (median over worlds).
| scenario | seed | arm | c0 | c16 | c32 | c64 | c128 | main | recovery | self_main | self_recovery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | A_minimal | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 0.000 | 128 | 0.000 | 128 |
| change | 0 | B_fresh | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 | 0.500 | 64 | 0.500 | 64 |
| change | 0 | C_overwrite | 0.000 | 0.000 | 0.000 | 0.125 | 0.500 | 0.125 | 128 | 0.125 | 128 |
| change | 0 | E_early_context | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 | 0.500 | 64 | 0.000 | 128 |
| change | 1 | A_minimal | 0.000 | 0.000 | 0.000 | 0.000 | 0.125 | 0.000 | 96 | 0.250 | 64 |
| change | 1 | B_fresh | 0.000 | 0.000 | 0.000 | 0.500 | 1.000 | 0.500 | 64 | 0.500 | 64 |
| change | 1 | C_overwrite | 0.000 | 0.000 | 0.000 | 0.125 | 0.250 | 0.125 | 64 | 0.250 | 128 |
| change | 1 | E_early_context | 0.000 | 0.000 | 0.000 | 0.125 | 1.000 | 0.125 | 128 | 0.250 | 96 |
| change | 2 | A_minimal | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 0.000 | 128 | 0.125 | 128 |
| change | 2 | B_fresh | 0.000 | 0.000 | 0.250 | 0.500 | 1.000 | 0.500 | 48 | 0.500 | 48 |
| change | 2 | C_overwrite | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 0.000 | 128 | 0.125 | 64 |
| change | 2 | E_early_context | 0.000 | 0.000 | 0.000 | 0.125 | 1.000 | 0.125 | 128 | 0.250 | 128 |
| steady | 0 | A_minimal | 0.812 | 0.938 | 0.938 | 0.875 | 0.938 | 0.875 | 0 | 1.000 | 0 |
| steady | 0 | B_fresh | 0.000 | 0.125 | 0.250 | 0.750 | 1.000 | 0.750 | 64 | 0.750 | 64 |
| steady | 0 | C_overwrite | 0.625 | 0.812 | 0.875 | 1.000 | 1.000 | 1.000 | 0 | 0.875 | 0 |
| steady | 0 | E_early_context | 0.562 | 0.750 | 0.750 | 0.938 | 0.875 | 0.938 | 0 | 0.875 | 0 |
| steady | 1 | A_minimal | 0.562 | 0.875 | 0.875 | 0.875 | 0.875 | 0.875 | 0 | 0.875 | 0 |
| steady | 1 | B_fresh | 0.000 | 0.062 | 0.312 | 0.625 | 1.000 | 0.625 | 64 | 0.625 | 64 |
| steady | 1 | C_overwrite | 0.750 | 0.875 | 0.875 | 0.938 | 0.938 | 0.938 | 0 | 1.000 | 0 |
| steady | 1 | E_early_context | 0.562 | 0.750 | 0.812 | 1.000 | 1.000 | 1.000 | 0 | 0.938 | 0 |
| steady | 2 | A_minimal | 0.750 | 0.812 | 0.875 | 0.938 | 1.000 | 0.938 | 0 | 0.875 | 0 |
| steady | 2 | B_fresh | 0.000 | 0.062 | 0.312 | 0.438 | 1.000 | 0.438 | 64 | 0.438 | 64 |
| steady | 2 | C_overwrite | 0.625 | 0.750 | 0.875 | 1.000 | 0.938 | 1.000 | 0 | 1.000 | 0 |
| steady | 2 | E_early_context | 0.625 | 0.625 | 0.625 | 0.750 | 1.000 | 0.750 | 0 | 1.000 | 0 |

Retention, acquisition and model changes per seed per arm (median over worlds; old/probe values are medians; positive loss = drop from pre-B).
| scenario | seed | arm | old_pre | old_main | old_ret | probe_loss_main | probe_loss_return | wrong | conf | ctxchg | false | sw_b | sw_ret | creates | rejected | decays |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | A_minimal | 0.812 | 0.188 | 0.438 | 0.282 | 0.178 | 54.500 | 5.500 | 0.000 | 0.000 | 0 | 0 | 0 | 11 | 0 |
| change | 0 | C_overwrite | 0.625 | 0.188 | 0.375 | 0.315 | 0.237 | 41.500 | 5.500 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| change | 0 | E_early_context | 0.562 | 0.000 | 0.438 | 0.597 | 0.159 | 22.000 | 1.000 | 1.000 | 0.000 | 1 | 2 | 0 | 0 | 0 |
| change | 1 | A_minimal | 0.562 | 0.250 | 0.250 | 0.230 | 0.174 | 45.000 | 5.000 | 0.000 | 0.000 | 0 | 0 | 0 | 7 | 0 |
| change | 1 | C_overwrite | 0.750 | 0.125 | 0.375 | 0.264 | 0.205 | 43.000 | 5.500 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| change | 1 | E_early_context | 0.562 | 0.000 | 0.250 | 0.640 | 0.146 | 23.000 | 1.000 | 1.000 | 0.000 | 1 | 1 | 0 | 0 | 0 |
| change | 2 | A_minimal | 0.750 | 0.312 | 0.438 | 0.326 | 0.205 | 45.000 | 5.000 | 0.000 | 0.000 | 0 | 0 | 0 | 7 | 0 |
| change | 2 | C_overwrite | 0.625 | 0.312 | 0.438 | 0.301 | 0.181 | 46.000 | 5.500 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| change | 2 | E_early_context | 0.625 | 0.000 | 0.438 | 0.588 | 0.276 | 32.000 | 1.000 | 1.000 | 0.000 | 1 | 1 | 0 | 0 | 0 |
| steady | 0 | A_minimal | 0.812 | 0.875 | 1.000 | 0.000 | -0.024 | 5.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| steady | 0 | C_overwrite | 0.625 | 1.000 | 1.000 | -0.011 | -0.012 | 5.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| steady | 0 | E_early_context | 0.562 | 0.938 | 1.000 | -0.023 | -0.012 | 7.500 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| steady | 1 | A_minimal | 0.562 | 0.875 | 1.000 | -0.050 | -0.050 | 6.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| steady | 1 | C_overwrite | 0.750 | 0.938 | 1.000 | 0.000 | -0.012 | 4.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| steady | 1 | E_early_context | 0.562 | 1.000 | 1.000 | 0.000 | -0.036 | 8.500 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| steady | 2 | A_minimal | 0.750 | 0.938 | 1.000 | -0.035 | -0.059 | 6.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 1 | 0 |
| steady | 2 | C_overwrite | 0.625 | 1.000 | 1.000 | -0.035 | -0.036 | 3.500 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |
| steady | 2 | E_early_context | 0.625 | 0.750 | 1.000 | -0.012 | -0.038 | 15.500 | 1.000 | 1.000 | 0.000 | 0 | 1 | 0 | 0 | 0 |

Pooled condition rates at main checkpoint with descriptive Wilson 95% intervals (world-correlated, not a significance test).
| scenario | condition | solved | tasks | rate | wilson95 | world_median | world_min..max | agent | diagnostic | privileged | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | A_minimal | 12 | 120 | 0.100 | 0.058..0.167 | 0.000 | 0.000..0.750 | yes | no | no | no |
| change | B_fresh | 72 | 120 | 0.600 | 0.511..0.683 | 0.500 | 0.000..1.000 | yes | no | no | no |
| change | C_overwrite | 18 | 120 | 0.150 | 0.097..0.225 | 0.000 | 0.000..0.500 | yes | no | no | no |
| change | E_early_context | 40 | 120 | 0.333 | 0.255..0.422 | 0.375 | 0.000..1.000 | yes | no | no | no |
| change | diag_remove_old_conflicting | 74 | 120 | 0.617 | 0.527..0.699 | 0.500 | 0.000..1.000 | no | yes | yes | yes |
| change | diag_zero_old_knowledge | 72 | 120 | 0.600 | 0.511..0.683 | 0.500 | 0.000..1.000 | no | yes | yes | no |
| change | diag_diagnostic_model | 120 | 120 | 1.000 | 0.969..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | yes |
| change | diag_ceiling | 120 | 120 | 1.000 | 0.969..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | yes |
| steady | A_minimal | 213 | 240 | 0.887 | 0.841..0.922 | 0.875 | 0.500..1.000 | yes | no | no | no |
| steady | B_fresh | 150 | 240 | 0.625 | 0.562..0.684 | 0.688 | 0.250..1.000 | yes | no | no | no |
| steady | C_overwrite | 214 | 240 | 0.892 | 0.846..0.925 | 1.000 | 0.375..1.000 | yes | no | no | no |
| steady | E_early_context | 197 | 240 | 0.821 | 0.767..0.864 | 0.938 | 0.375..1.000 | yes | no | no | no |
| steady | diag_remove_old_conflicting | 236 | 240 | 0.983 | 0.958..0.994 | 1.000 | 0.750..1.000 | no | yes | yes | yes |
| steady | diag_zero_old_knowledge | 152 | 240 | 0.633 | 0.571..0.692 | 0.625 | 0.250..1.000 | no | yes | yes | no |
| steady | diag_diagnostic_model | 240 | 240 | 1.000 | 0.984..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | yes |
| steady | diag_ceiling | 240 | 240 | 1.000 | 0.984..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | yes |

Overall paired effects per scenario over all world-seeds at main checkpoint (median and min..max; differences < 0.2 inconclusive).
| scenario | pair | solved_median | solved_range | retention_median | retention_range |
| --- | --- | --- | --- | --- | --- |
| change | B_fresh_minus_A | 0.500 | 0.000..1.000 | -0.250 | -1.000..0.000 |
| change | C_overwrite_minus_A | 0.000 | -0.500..0.500 | 0.000 | -0.375..0.375 |
| change | E_early_context_minus_A | 0.250 | -0.500..1.000 | -0.250 | -1.000..0.000 |
| change | diag_remove_old_conflicting_minus_A | 0.500 | 0.000..1.000 | -0.250 | -1.000..0.000 |
| change | diag_zero_old_knowledge_minus_A | 0.500 | 0.000..1.000 | -0.250 | -1.000..0.000 |
| change | diag_diagnostic_model_minus_A | 1.000 | 0.250..1.000 | -0.250 | -1.000..0.000 |
| change | diag_ceiling_minus_A | 1.000 | 0.250..1.000 | -0.250 | -1.000..0.000 |
| change | C_overwrite_minus_fresh | -0.500 | -1.000..0.500 | - | - |
| change | E_early_context_minus_fresh | 0.000 | -1.000..0.000 | - | - |
| steady | B_fresh_minus_A | -0.250 | -0.750..0.250 | -0.250 | -0.750..0.250 |
| steady | C_overwrite_minus_A | 0.000 | -0.500..0.500 | 0.000 | -0.500..0.500 |
| steady | E_early_context_minus_A | 0.000 | -0.500..0.250 | 0.000 | -0.500..0.250 |
| steady | diag_remove_old_conflicting_minus_A | 0.125 | 0.000..0.375 | 0.125 | 0.000..0.375 |
| steady | diag_zero_old_knowledge_minus_A | -0.250 | -0.750..0.250 | -0.250 | -0.750..0.250 |
| steady | diag_diagnostic_model_minus_A | 0.125 | 0.000..0.500 | 0.125 | 0.000..0.500 |
| steady | diag_ceiling_minus_A | 0.125 | 0.000..0.500 | 0.125 | 0.000..0.500 |
| steady | C_overwrite_minus_fresh | 0.250 | -0.375..0.750 | - | - |
| steady | E_early_context_minus_fresh | 0.188 | -0.375..0.750 | - | - |

Paired effects by fresh-rate stratum per scenario (fresh=0 floor, fresh=1 ceiling, 0<fresh<1 other; medians and min..max).
| scenario | stratum | n | pair | solved_median | solved_range |
| --- | --- | --- | --- | --- | --- |
| change | floor | 3 | B_fresh_minus_A | 0.000 | 0.000 |
| change | floor | 3 | C_overwrite_minus_A | 0.000 | 0.000..0.500 |
| change | floor | 3 | E_early_context_minus_A | 0.000 | 0.000 |
| change | floor | 3 | diag_remove_old_conflicting_minus_A | 0.000 | 0.000 |
| change | floor | 3 | diag_zero_old_knowledge_minus_A | 0.000 | 0.000 |
| change | floor | 3 | diag_diagnostic_model_minus_A | 1.000 | 1.000 |
| change | floor | 3 | diag_ceiling_minus_A | 1.000 | 1.000 |
| change | floor | 3 | C_overwrite_minus_fresh | 0.000 | 0.000..0.500 |
| change | floor | 3 | E_early_context_minus_fresh | 0.000 | 0.000 |
| change | ceiling | 9 | B_fresh_minus_A | 1.000 | 0.250..1.000 |
| change | ceiling | 9 | C_overwrite_minus_A | 0.000 | -0.500..0.250 |
| change | ceiling | 9 | E_early_context_minus_A | 0.250 | -0.500..1.000 |
| change | ceiling | 9 | diag_remove_old_conflicting_minus_A | 0.750 | 0.250..1.000 |
| change | ceiling | 9 | diag_zero_old_knowledge_minus_A | 1.000 | 0.250..1.000 |
| change | ceiling | 9 | diag_diagnostic_model_minus_A | 1.000 | 0.250..1.000 |
| change | ceiling | 9 | diag_ceiling_minus_A | 1.000 | 0.250..1.000 |
| change | ceiling | 9 | C_overwrite_minus_fresh | -1.000 | -1.000..-0.500 |
| change | ceiling | 9 | E_early_context_minus_fresh | -0.750 | -1.000..0.000 |
| change | other | 18 | B_fresh_minus_A | 0.500 | 0.250..0.500 |
| change | other | 18 | C_overwrite_minus_A | 0.000 | -0.250..0.250 |
| change | other | 18 | E_early_context_minus_A | 0.250 | -0.250..0.500 |
| change | other | 18 | diag_remove_old_conflicting_minus_A | 0.500 | 0.250..1.000 |
| change | other | 18 | diag_zero_old_knowledge_minus_A | 0.500 | 0.250..0.500 |
| change | other | 18 | diag_diagnostic_model_minus_A | 1.000 | 0.750..1.000 |
| change | other | 18 | diag_ceiling_minus_A | 1.000 | 0.750..1.000 |
| change | other | 18 | C_overwrite_minus_fresh | -0.375 | -0.500..0.000 |
| change | other | 18 | E_early_context_minus_fresh | 0.000 | -0.500..0.000 |
| steady | ceiling | 4 | B_fresh_minus_A | 0.062 | 0.000..0.125 |
| steady | ceiling | 4 | C_overwrite_minus_A | 0.000 | -0.250..0.000 |
| steady | ceiling | 4 | E_early_context_minus_A | 0.000 | -0.250..0.125 |
| steady | ceiling | 4 | diag_remove_old_conflicting_minus_A | 0.062 | 0.000..0.125 |
| steady | ceiling | 4 | diag_zero_old_knowledge_minus_A | 0.062 | 0.000..0.125 |
| steady | ceiling | 4 | diag_diagnostic_model_minus_A | 0.062 | 0.000..0.125 |
| steady | ceiling | 4 | diag_ceiling_minus_A | 0.062 | 0.000..0.125 |
| steady | ceiling | 4 | C_overwrite_minus_fresh | -0.062 | -0.375..0.000 |
| steady | ceiling | 4 | E_early_context_minus_fresh | 0.000 | -0.375..0.000 |
| steady | other | 26 | B_fresh_minus_A | -0.250 | -0.750..0.250 |
| steady | other | 26 | C_overwrite_minus_A | 0.000 | -0.500..0.500 |
| steady | other | 26 | E_early_context_minus_A | 0.000 | -0.500..0.250 |
| steady | other | 26 | diag_remove_old_conflicting_minus_A | 0.125 | 0.000..0.375 |
| steady | other | 26 | diag_zero_old_knowledge_minus_A | -0.312 | -0.750..0.250 |
| steady | other | 26 | diag_diagnostic_model_minus_A | 0.125 | 0.000..0.500 |
| steady | other | 26 | diag_ceiling_minus_A | 0.125 | 0.000..0.500 |
| steady | other | 26 | C_overwrite_minus_fresh | 0.312 | -0.250..0.750 |
| steady | other | 26 | E_early_context_minus_fresh | 0.250 | -0.375..0.750 |

Retention-loss and memory-growth checks per scenario and arm (median and range; D4 limits: state bytes > 2x baseline A, component > 2x baseline with >64 absolute excess, contexts > max(4,2x)).
| scenario | arm | old_loss_main | old_loss_return | probe_loss_main | probe_loss_return | main_bytes | return_bytes | base_return_bytes | ratio_med | state_2x_rows | component_growth_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | A_minimal | -0.125..1.000 | -0.500..1.000 | -0.045..0.475 | -0.227..0.419 | 19662..27692 | 25677..34519 | 25677..34519 | 1.000 | 0/30 | 0/30 |
| change | C_overwrite | -0.500..0.750 | -0.500..0.750 | 0.100..0.465 | 0.000..0.372 | 18824..21342 | 24678..27478 | 25677..34519 | 0.982 | 0/30 | 0/30 |
| change | E_early_context | 0.000..1.000 | -0.875..1.000 | 0.000..0.925 | -0.295..0.698 | 30291..39970 | 38662..51322 | 25677..34519 | 1.647 | 0/30 | 30/30 |
| steady | A_minimal | -0.625..0.125 | -1.000..0.125 | -0.750..0.067 | -0.750..0.025 | 19062..27926 | 24462..34442 | 24462..34442 | 1.000 | 0/30 | 0/30 |
| steady | C_overwrite | -0.750..0.250 | -0.750..0.125 | -0.182..0.050 | -0.182..0.025 | 18808..20190 | 24024..26150 | 24462..34442 | 0.986 | 0/30 | 0/30 |
| steady | E_early_context | -0.875..0.250 | -0.875..0.625 | -0.477..0.225 | -0.568..0.372 | 25175..39386 | 33107..48923 | 24462..34442 | 1.442 | 0/30 | 30/30 |

Per-seed experienced/updates/prediction/replay/CPU and memory counters per arm (median over worlds; CPU and process RSS are shared-host/parallel and not citable).
| scenario | seed | arm | experiences | own | delivered | updates | predictions | replays | organism_cpu_us | evaluation_cpu_us | cpu_us | state_bytes | contexts | pairs | log | beliefs | pend | switches | creates | evictions | rejected | decays | changes | peak_rss_kib |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | A_minimal | 287 | 287 | 0 | 265 | 7474 | 0 | 365643.7 | 611934.3 | 956965.6 | 26430 | 1 | 265 | 0 | 0 | 10 | 0 | 0 | 0 | 11 | 0 | 0 | 36580 |
| change | 0 | B_fresh | 192 | 192 | 0 | 188 | 0 | 0 | 113911.5 | 344119.8 | 452694.2 | 18365 | 1 | 188 | 0 | 0 | 2 | 0 | 0 | 0 | 2 | 0 | 0 | 36580 |
| change | 0 | C_overwrite | 285 | 285 | 0 | 277 | 8131 | 0 | 391969.8 | 594711.9 | 971882.2 | 26148 | 1 | 269 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| change | 0 | E_early_context | 288 | 288 | 0 | 282 | 8131 | 0 | 152020.4 | 435591.1 | 581158.6 | 43981 | 3 | 282 | 288 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 36580 |
| change | 1 | A_minimal | 282 | 282 | 0 | 262 | 8114 | 0 | 366270.4 | 563967.2 | 943895.0 | 26924 | 1 | 262 | 0 | 0 | 7 | 0 | 0 | 0 | 7 | 0 | 0 | 36580 |
| change | 1 | B_fresh | 192 | 192 | 0 | 190 | 0 | 0 | 117051.7 | 354158.7 | 471762.5 | 18605 | 1 | 190 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 36580 |
| change | 1 | C_overwrite | 283 | 283 | 0 | 276 | 8887 | 0 | 382483.7 | 558829.0 | 936285.8 | 26411 | 1 | 270 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| change | 1 | E_early_context | 285 | 285 | 0 | 282 | 9335 | 0 | 175460.1 | 429602.7 | 610328.9 | 45201 | 3 | 282 | 285 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 36580 |
| change | 2 | A_minimal | 277 | 277 | 0 | 261 | 9217 | 0 | 385725.4 | 519166.5 | 895024.2 | 26530 | 1 | 261 | 0 | 0 | 7 | 0 | 0 | 0 | 7 | 0 | 0 | 36580 |
| change | 2 | B_fresh | 192 | 192 | 0 | 187 | 0 | 0 | 110094.2 | 376746.6 | 490018.7 | 18421 | 1 | 187 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| change | 2 | C_overwrite | 286 | 286 | 0 | 278 | 8425 | 0 | 380197.9 | 509042.8 | 898152.6 | 26139 | 1 | 269 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| change | 2 | E_early_context | 292 | 292 | 0 | 286 | 9092 | 0 | 184269.9 | 479600.5 | 663330.9 | 41484 | 2 | 286 | 292 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 0 | A_minimal | 287 | 287 | 0 | 276 | 7474 | 0 | 230871.2 | 286530.7 | 515983.1 | 25790 | 1 | 276 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 36580 |
| steady | 0 | B_fresh | 192 | 192 | 0 | 191 | 0 | 0 | 82800.6 | 303820.0 | 386008.8 | 18386 | 1 | 191 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 0 | C_overwrite | 285 | 285 | 0 | 277 | 8131 | 0 | 224504.2 | 326913.4 | 551863.2 | 25454 | 1 | 276 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 0 | E_early_context | 288 | 288 | 0 | 280 | 8131 | 0 | 208851.2 | 413672.8 | 615284.6 | 36775 | 1 | 279 | 288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 1 | A_minimal | 282 | 282 | 0 | 267 | 8114 | 0 | 219491.5 | 323557.0 | 549444.9 | 25759 | 1 | 267 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 1 | B_fresh | 192 | 192 | 0 | 192 | 0 | 0 | 83632.1 | 271018.0 | 353306.6 | 18331 | 1 | 192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 1 | C_overwrite | 283 | 283 | 0 | 275 | 8887 | 0 | 222642.6 | 266251.4 | 496347.4 | 25531 | 1 | 274 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 1 | E_early_context | 285 | 285 | 0 | 278 | 9335 | 0 | 200001.0 | 359257.2 | 533840.8 | 37072 | 1 | 277 | 285 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 2 | A_minimal | 277 | 277 | 0 | 267 | 9217 | 0 | 234791.7 | 285297.7 | 509050.0 | 25459 | 1 | 267 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 36580 |
| steady | 2 | B_fresh | 192 | 192 | 0 | 190 | 0 | 0 | 79788.3 | 304292.9 | 380020.2 | 18344 | 1 | 190 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 2 | C_overwrite | 286 | 286 | 0 | 273 | 8425 | 0 | 229643.9 | 278337.9 | 503247.8 | 25341 | 1 | 272 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36580 |
| steady | 2 | E_early_context | 292 | 292 | 0 | 278 | 9092 | 0 | 179735.8 | 377493.6 | 558729.1 | 40456 | 2 | 278 | 292 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 36580 |

## What the run shows and does not show

- **The frozen CAL7 partial family removes majority floor/ceiling dominance at the
  train-selected main checkpoint, but does not eliminate it.** On train,
  checkpoint 64 is the only non-saturated candidate (13/24 other, 4 floor, 7
  ceiling, pooled fresh 0.562); checkpoints 16/32 are floor-dominated and 128 is
  ceiling-dominated. On val `change` at main 64, 18/30 rows are `other`, 9/30
  ceiling and 3/30 floor; `steady` has 26/30 other, 4/30 ceiling and no floor.
  Thus the main comparison is majority-other, but one third of `change` rows are
  still floor/ceiling and remain inconclusive for causal architecture claims.
- **D1 negative transfer is replicated on change.** `B_fresh - A_minimal` median
  is +0.500 (range 0.000..1.000), i.e. `A_minimal - B_fresh` median -0.500
  (`<= -0.2`); in the 18 `other` rows `B_fresh - A` median +0.500 (range
  0.250..0.500), pooled fresh 72/120=0.600 (Wilson 0.511..0.683) vs minimal
  12/120=0.100 (0.058..0.167), world median 0.500 vs 0.000. In `steady` the
  fresh-minus-A median is -0.250 (range -0.750..0.250; no change control), not a
  negative-transfer claim.
- **D2 E keeps a partial median advantage over A but never beats fresh.**
  On `change`, `E_early_context - A_minimal` median is +0.250 (range
  -0.500..1.000; `other` +0.250 range -0.250..0.500; ceiling +0.250; floor
  0.000), meeting the 0.2 practical threshold on the median, with pooled E
  40/120=0.333 (0.255..0.422). However `E_early_context - B_fresh` median is
  0.000 (range -1.000..0.000; `other` median 0.000 range -0.500..0.000;
  ceiling -0.750), so E closes only part of the gap and does not exceed the fresh
  control. `C_overwrite - A_minimal` median is 0.000 (range -0.500..0.500;
  `other` 0.000) and `C_overwrite - B_fresh` median -0.500 (range -1.000..0.500;
  pooled 18/120=0.150), so no overwrite benefit is demonstrated. Thus E's +0.250
  median vs A meets the registered D2-A threshold on `other` rows but not the
  E-vs-fresh criterion, and the wide per-world range shows substantial uncertainty
  (some rows are -0.500/-0.250, others +0.500/+1.000); differences below 0.2 are
  inconclusive, and the per-world spread is not hidden behind the median.
- **D3 retention constraint fails for E on change (and all arms lose old tasks
  there), but E is clean in the no-change control.** On `change`, E's old
  skill-A rate median falls from 0.562/0.562/0.625 pre-B to 0.000/0.000/0.000 at
  main (seeds 0/1/2), loss >=0.2, and its unchanged-probe loss median is
  0.597/0.640/0.588 (>=0.2); old-task retention is also 0.250 below A overall
  (range -1.000..0.000). A and C also show old-task drops on change (A
  old 0.812/0.562/0.750 -> 0.188/0.250/0.312; C 0.625/0.750/0.625 ->
  0.188/0.125/0.312), so that change-world retention loss is not specific to E;
  on `steady` there is no significant loss for any arm (old rate improves to
  0.938..1.000, probe loss ~ -0.050..0.000). By the registered D3 wording, E
  still fails the retention constraint on change (both own old-task/probe drops
  and being >=0.2 below A).
- **D4 memory growth and no-change false changes fail for E; overwrite is
  clean.** E's return state bytes ratio to A is 1.647 median (`change`) and 1.442
  (`steady`), under the 2x state-bytes limit, but component growth fails in
  30/30 rows in both scenarios because its `log` is 285-292 vs baseline A 0
  (>2x and >64 absolute excess; `pairs` 282-286, `contexts` 2-3; `beliefs` 0).
  `C_overwrite` has ratio 0.982/0.986 and 0/30 component-growth rows. In `steady`,
  `E` has a false return context switch/conflict on seed 2 (median conflict 1.0,
  context_changes 1.0, `sw_ret=1`, seeds 0/1 zero; `false_changes` 0.0 for all
  arms/seeds), while C has zero context changes/conflicts there. So E is rejected
  on the D4 tradeoff (component growth + false context switch in steady seed 2).
- **D5 marked privileged diagnostics.** On `change` at main, the marked copies
  `diag_remove_old_conflicting` (74/120=0.617; median diff +0.500, `other`
  +0.500), `diag_zero_old_knowledge` (72/120=0.600; median +0.500, matching fresh
  exactly) and `diag_diagnostic_model` (120/120=1.000; median +1.000) are
  associated with recovery, and marked `diag_ceiling` is 1.000 as expected; no
  non-ceiling condition reaches 1.000. In `steady` diagnostic deltas are
  +0.125/-0.250/+0.125/+0.125 (below +0.2 or negative). All diagnostics stay
  marked privileged/oracle copies and are never agent arms.
- **Self-directed acquisition is reported separately and gives no E advantage.**
  On `change`, self-acquisition main medians per seed are A 0.000/0.250/0.125,
  C 0.125/0.250/0.125, E 0.000/0.250/0.250 (self-recovery 128/96/128), compared
  with matched-stream E 0.500/0.125/0.125; on `steady`, self values are A
  1.000/0.875/0.875, C 0.875/1.000/1.000, E 0.875/0.938/1.000. These own-stream
  results are not mixed into the matched causal contrast.
- **Checkpoints, streams, costs and limits.** All 60 world-seed rows pass ordered
  SHA-256 equality of B/return streams across A/C/E and B_fresh and the 128+64
  budget; all replays=0, delivered=0, own=experiences; per-seed medians are in
  the counter table (experiences 192 for fresh, 277-292 for A/C/E; updates
  187-286; state bytes 18,331-45,201; CPU is shared-host/parallel and **not
  citable**; peak RSS 36,580 KiB process-level and not citable). Limits: only 10
  worlds x 3 seeds x 4 partial tasks; one main checkpoint (64) chosen by the train
  rule; 9/30 change rows remain ceiling and 3/30 floor; pooled Wilson intervals
  are descriptive/world-correlated; stages 3-4 omitted as in NT3; the run was on
  a dirty worktree at base commit `17285df` (worker harness does not commit);
  `test` was never used and remains refused.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: on the frozen CAL7 `partial` family at the train-selected main checkpoint 64 (18/30 change rows other; 9 ceiling, 3 floor), negative transfer replicates (`A_minimal - B_fresh` median -0.500; fresh 0.600 vs minimal 0.100), E_early_context keeps a median +0.250 advantage over A (other +0.250) but never beats fresh (`E - B_fresh` median 0.000, range -1..0), while overwrite shows no gain (0.000) and clean growth; E fails the retention constraint on change (old task/probe loss >=0.2 and -0.250 vs A retention) and fails D4 component growth in 30/30 rows plus a false context switch in steady seed 2 (log 285-292 vs A 0). Scope is this controlled partial family on `val`; no `test`, no general-intelligence or mechanism-promotion claim. |
| 2-3 | Leakage/controls: agent arms see only observations/planner state/task outcomes; matched B/return streams are generated once and hash-checked across all arms and fresh (all 60 rows pass; mismatch raises); fresh gets identical streams; steady is a no-change control; diagnostics/ceiling run only on marked deep copies; train selected the main budget by the pre-registered non-saturation rule before val; `test` refused by API and CLI; mechanism/unit tests execute real partial tasks, models, stream/snapshot/hash checks and refusal. |
| 4-5 | Difficulty/fairness: main 64 is majority-other on change (18/30) with fresh pooled 0.600 (Wilson 0.511..0.683) vs minimal 0.100 (0.058..0.167), but 9 ceiling and 3 floor rows remain flagged inconclusive; comparisons use identical worlds/seeds/tasks/streams/budgets and differ only in existing memory class; experiences/own/delivered/updates/predictions/replays/organism vs diagnostic CPU/state/memory are separated; CPU/RSS non-citable; differences <0.2 inconclusive. |
| 6-8 | Generalization/uncertainty/lifelong: frozen val partial world-seeds plus old held-out skill-A tasks/probes; 10x3x4 small, per-world-seed rows, per-seed medians/ranges, checkpoint curves 0/16/32/64/128, descriptive Wilson intervals, no CI/p-value claim; one uninterrupted Resident per arm, diagnostics on copies, self-acquisition reported separately on copies; delivered=0/replays=0 and hash equality recorded. |
| 9 | Next smallest test: E improves median adaptation over A on non-saturated rows but fails D3 retention on change and D4 component growth/no-change false switch and does not exceed fresh; overwrite is clean but shows no adaptation gain; therefore record a negative/tradeoff mechanism result, keep minimal as default, add no mechanism and do not promote E or overwrite; no automatic next wave, no retuning on val, `test` stays unused. |

### Registered decisions after the run

- **D1:** replicated on `change` at main 64: `A_minimal - B_fresh` median -0.500
  (overall; `other` -0.500, range -0.500..-0.250; fresh 72/120=0.600 vs A
  12/120=0.100); floor/ceiling rows (3/9) remain flagged inconclusive for causal
  claims. Main 64 is majority-other on val change (18/30), so the registered
  hypothesis "no dominant floor/ceiling" holds for the majority at main, while
  one third of rows are still floor/ceiling and are recorded as such.
- **D2:** E shows median +0.250 over A (`other` +0.250, range -0.250..0.500), but
  `E - B_fresh` median 0.000 (range -1.000..0.000; `other` 0.000), so E does not
  exceed fresh; C_overwrite - A median 0.000 and C_overwrite - fresh -0.500; no
  overwrite benefit.
- **D3:** E (and A/C) have old-task/probe loss >=0.2 on `change`; E also is 0.250
  below A retention there; on `steady` no arm has >=0.2 retention loss. E fails
  retention D3 on change and is not accepted as self-limiting.
- **D4:** E fails component growth (log 285-292 vs A 0, 30/30 rows in both
  scenarios; state-bytes ratio 1.647/1.442 <2x) and has false context switch in
  steady seed 2 (conflict/context_changes 1.0, sw_ret=1; seeds 0/1 zero;
  false_changes 0.0 all); C_overwrite is clean (ratio 0.982/0.986, 0/30) but has
  no D2 gain. E is not accepted.
- **D5:** marked privileged diagnostics on change: remove_old_conflicting median
  +0.500 (pooled 0.617), zero_old_knowledge +0.500 (0.600 = fresh),
  diagnostic_model +1.000 (1.000), marked diag_ceiling 1.000 expected; steady
  deltas +0.125/-0.250/+0.125/+0.125; all marked copies only, no superiority
  claim on ceiling.
- **D6:** E's adaptation gain is only partial vs A and fails D3/D4; C has no D2
  gain; record a negative/tradeoff result, add no mechanism, keep minimal as
  default, do not promote or edit runtime, do not run an automatic next wave;
  `steady` false-change/memory evidence and the train-fixed main budget are kept
  in the manifest; `test` remains unused.
