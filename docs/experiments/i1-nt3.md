# NT3 self-limited negative transfer from own prediction errors (`val`, not citable)

This is a new experiment document and manifest for the I1 continuation. It keeps the
existing protocols, thresholds, commands and results in [i1-protocol.md](i1-protocol.md),
[i1-continuation.md](i1-continuation.md), [i1-integration.md](i1-integration.md),
[i1-calibration.md](i1-calibration.md), [i1-transfer-diagnosis.md](i1-transfer-diagnosis.md)
and [i1-nt2.md](i1-nt2.md) unchanged. Only `val` is used; `test` is refused by the API
and the CLI. The new module `lab/i1_nt3.py` is a thin runner/analysis layer over the
existing `lab/i1_life.py` life builders and stages, `lab/i1_calibration.py` frozen
levels, existing learner/model classes and `lab/i1_nt2.py` copy/evaluation helpers. It
adds no new learner, no new network, no new skill/SF feature and no parallel
implementation of an existing mechanism.

## Phase 1: design registered before any run

### Question and difference from existing experiments

Question: can one uninterrupted minimal I1e resident **self-limit negative transfer
using only its own prediction errors**, while retaining earlier useful knowledge, on
the frozen calibrated stage-6 `detour6` world? Existing work is complementary and not
repeated as a new mechanism: [i1-integration.md](i1-integration.md) and
[i1-nt2.md](i1-nt2.md) measured/diagnosed passive negative transfer using existing
builders and **after-the-fact copy ablations**; [screening-w1-context.md](screening-w1-context.md)
and [screening-w2-noise.md](screening-w2-noise.md) compare memory rules on separate
short rule-change streams, not inside one resident's continuous life; the
memory/planning/SF screens change single components. NT3 is qualitatively different
because it asks whether candidate mechanisms already in `main` can act **during the
resident's life** from its own prediction errors, under matched observation streams,
with an explicit A -> B -> A return, a no-environment-change control, 0/16/32/64/128
checkpoint curves, retention/forgetting/false-change measurement and a larger world
sample than NT2. The minimal architecture remains the default; skills, SF and the
default experience-acquisition strategy are not changed.

### Sources actually read (2026-12-17)

- [Interference theory](https://en.wikipedia.org/wiki/Interference_theory): "Proactive
  interference is the interference of older memories with the retrieval of newer
  memories."; "Retroactive interference, also known as Retroactive inhibition, is the
  interference of newer memories with the retrieval of older memories."; "The effect of
  proactive interference was reduced when the test was immediate and when the new
  target list was different from the previously learned lists." This motivates a
  measured return A -> B -> A and a no-change control, not a claimed biological
  mechanism.
- [Rescorla–Wagner model](https://en.wikipedia.org/wiki/Rescorla%E2%80%93Wagner_model):
  "The change in the association between a CS and a US that occurs when the two are
  paired depends on how strongly the US is predicted on that trial - that is,
  informally, how 'surprised' the organism is by the US." The page also lists
  "Spontaneous recovery from extinction and recovery from extinction caused by
  reminder treatments (reinstatement)" as a failure of the simple model. This motivates
  using prediction error as the only learning/trust signal and checking retention and
  return, not assuming that error-driven overwriting is harmless.
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  "The hippocampal system permits rapid learning of new items without disrupting this
  structure, and reinstatement of new memories interleaves them with others to
  integrate them into structured neocortical memory systems." This motivates
  comparing fresh rapid acquisition against an old resident given identical new
  observations; no biological mechanism is simulated.

### Existing code inspected and reused

- `lab/i1_life.py`: `_i1e_resident`, `_i1e_fresh_transition`, `_i1e_signature`,
  `_stage1`, `_stage2`, `_stage5`, `GapVoiAcquirer`, `SelfAcquirer`, `_observe_source`,
  `_raw_predict`, `_model_exact`, `_counts`, `_replays`, `_observation_hash`,
  `_frozen_rate`, `_memory_i1c`, `_peak_rss_kib`, `LearnedVoiAgent` via the existing
  builder. No life-builder change is needed.
- `lab/skill_latent_life.py::LatentModel` (existing `LatentCauseAgent` with
  capacity 4): the current minimal baseline A and the existing context mechanism B
  already used by NT2.
- `lab/skill_belief.py::BeliefAgent`: existing per-pair confidence/trust with
  contradiction penalty and stale-age decay; reused as C (local lowering of trust in
  contradictory rules after own prediction errors). Its `decays`/`rejected` counters
  are existing diagnostics.
- `lab/skill_noise.py::WindowAgent`: existing majority counters plus a local change
  window that resets a pair after three equal new results; reused as D (local update
  after repeated prediction errors).
- `lab/skill_belief.py::TrackedContext` (subclass of `lab/skill_context.py::ContextAgent`):
  existing context memory that switches to an old context or creates a new context on
  an exact contradiction; reused as E (earlier context switch/creation than the
  baseline latent-cause evidence rule).
- `lab/skill_i0.py::I0Agent` (same limited planner and per-tick budget) and marked
  `TrueRules` oracle; `lab/skill_options.py::selective_update` was inspected but not
  used here: NT2 showed active skills gave no gain beyond matched experiences, and
  skills remain optional, not default.
- `lab/i1_calibration.py` frozen cal6 `detour6` world/tasks (`task_world`,
  `tasks_for_level`); `lab/i1_nt2.py` `_measure`, `_path_metrics`, `_probe_accuracy`,
  `_filter_conflicting`, `_zero_old_knowledge`, `_diagnostic_model`;
  `lab/i1_transfer_diag.py` `_model_state`, `_context_view`, `_path_stats`.

### One simplest mechanism per arm and controls

Each agent arm is one existing mechanism in the resident's transition memory; all
other components (planner, VOI, acquirer, world, tasks, budgets, stages) are the
existing I1e minimal ones. No agent reads world rules, phase labels, a change signal,
or the task reward as a curiosity term. Oracle/diagnostic conditions are marked and
run only on copies.

| Condition | Agent? | Diagnostic? | Privileged? | Oracle? | What it is |
|---|---|---|---|---|---|
| `A_minimal` | yes | no | no | no | existing minimal I1e resident: `LatentModel` (capacity 4) + `I0Agent` + `GapVoiAcquirer` + `LearnedVoiAgent`, stages 1,2,5 then B/return |
| `B_fresh` | yes | no | no | no | same minimal architecture with no prior life, fed the identical B and return observation stream |
| `C_trust` | yes | no | no | no | arm A with transition model replaced by existing `BeliefAgent` (per-pair trust lowered on contradictions, stale-age decay) |
| `D_repeat_update` | yes | no | no | no | arm A with transition model replaced by existing `WindowAgent` (local pair update after repeated equal new results) |
| `E_early_context` | yes | no | no | no | arm A with transition model replaced by existing `TrackedContext` (immediate context switch/create on contradiction) |
| `diag_remove_old_conflicting` | no | yes | yes | yes | privileged copy of A after 128 B observations with stored exact entries contradicting the target world removed from `agent.model` |
| `diag_zero_old_knowledge` | no | yes | yes | no | privileged diagnostic copy of A with `agent.model` replaced by a fresh minimal model replaying the same 128 B observations |
| `diag_diagnostic_model` | no | yes | yes | yes | privileged diagnostic copy of A with `agent.model = TrueRules(target)` and the same limited planner |
| `diag_ceiling` | no | yes | yes | yes | marked evaluation-only `I0Agent(TrueRules(target), seed)` ceiling |

Frozen level: `detour6` selected by cal6 on `train` (train fresh 0.667) and verified
on `val` (fresh 0.467 in [0.30,0.80]); no new calibration or tuning on val. The
frozen target world/tasks (`NEW_TASKS=4` tasks per world-seed) are unchanged.

### Protocol, streams, budgets and separate measures

- Prior life: stages 1, 2 and 5 of the existing minimal I1e protocol on the old I1
  world (`knowledge_stream` 32, `A_TASKS=4` own tasks, `A_ASSESS=8` held assessment
  tasks, `CHANGE_PROBES=48`, `CHANGE_TASKS=8`, `CHANGE_TARGET=0.8`), one uninterrupted
  `Resident` per arm. Stages 3-4 are omitted as VOI/copy-only as in NT2. The prior life
  world/task lists/seeds are identical; the arm's mechanism is active from the start
  of life, so its own actions are part of the resident.
- Two scenarios per world-seed:
  - `change`: B target is the frozen calibrated `detour6` world/tasks (new world
    relative to the old A world); return A feeds observations from the old I1 world
    (`env.rules`).
  - `steady`: **no environment change control**; B target is the same old I1 world
    (`env.rules`) with the same stream length/protocol, and return A is the old world
    too. This measures false context/trust changes, false decays, retention and memory
    growth when nothing changed.
- B adaptation stream: 128 observations per world-seed, fixed chunk checkpoints
  **0/16/32/64/128**. The stream is generated once per world-seed by a neutral fresh
  minimal `GapVoiAcquirer` on the target world starting at the first target task's
  start (existing self-directed acquisition policy; observations only) and then fed
  in the identical order to A/C/D/E and B_fresh. Its ordered SHA-256 must match for
  every arm and fresh, else `RuntimeError`. No truth labels reach the agent beyond the
  observed `(item, op, result)`.
- Return A stream: 64 observations from the old I1 world generated once per
  world-seed by a fresh minimal `GapVoiAcquirer` from a distinct seed/start, fed
  identically to every arm and fresh. The same SHA-256 check applies. This is the
  A -> B -> A return.
- Separate self-directed acquisition assessment: on a deep copy of each arm after the
  prior life, B is replayed with the arm choosing its own 128 observations through its
  own existing `GapVoiAcquirer` (its own model chooses; own stream hash recorded, not
  compared as a matched stream). It is reported apart from the matched-stream
  memory-isolation comparison and is never mixed into causal contrasts.
- Observations, action/tick/node budgets (`TASK_ACTIONS`, `TASK_TICKS`, `BUDGET`),
  tasks, worlds, seeds, 128+64 stream lengths and return lengths are equal in the
  matched comparisons. Experiences, own/delivered observations, updates, predictions,
  replays, CPU and memory are reported separately; `organism_cpu_us` excludes
  evaluation/control copies from `diagnostic_cpu_us`; shared/parallel-host CPU is
  marked non-citable. Peak RSS is process-level only (shared host).
- Measures per world-seed: target task frozen solved rate, recovery curve at
  0/16/32/64/128 and first checkpoint reaching `NEW_TARGET=0.5`, target shortest-path
  prediction rate/missing/wrong, frozen prediction mismatch/missing, planner nodes;
  old skill-A task rate before/after B and after return; old unchanged/changed probe
  accuracy; forgetting = old-rate/probe drop; acquisition wrong predictions, first
  wrong step, conflicts, context changes, false prediction changes (`before == truth`
  and `after != truth`), model counters (`switches`, `creates`, `evictions`,
  `rejected`, `decays`, `changes`); state bytes, pairs/contexts/log/beliefs/pending;
  CPU by phase, peak RSS; per-condition metadata (`agent`, `diagnostic`, `privileged`,
  `oracle`). Raw JSON is git-ignored; the document tables are rendered from that JSON
  by a small script.

### Registered criteria and decisions before the run

Sample registered now: `val`, **10 worlds** (`0..9`) x **3 seeds** (`0,1,2`) = 30
world-seed lives per scenario, two scenarios (`change`, `steady`), 4 detour6 tasks
per world-seed, 8 old skill-A assess tasks, 48 probes, 128 B observations and 64
return observations. This is a larger world sample than NT2 (5 worlds). No `test` is
ever used. Criteria are fixed here before any run and are not changed after seeing
results:

- **Practical threshold and uncertainty**: a paired solved-rate difference
  `condition - reference` is practically relevant only when its magnitude is `>= 0.2`;
  differences `< 0.2` are inconclusive, not a positive or negative claim. We report
  per-world-seed paired differences, per-seed medians and per-world min..max ranges,
  and descriptive pooled Wilson 95% intervals over tasks (world-correlated, not a
  significance claim). Failure to reach the 0.2 practical threshold is kept apart from
  statistical uncertainty (wide intervals/spreads are reported as uncertainty).
- **Fresh-rate strata and paired differences**: every world-seed is classified by
  its `B_fresh` solved rate at 128 B observations in that scenario into `floor`
  (`fresh = 0`), `ceiling` (`fresh = 1`) or `other` (`0 < fresh < 1`), and paired
  differences (`condition - A_minimal`, `arm - B_fresh`, retention difference) are
  reported per world-seed, per seed, per scenario and per stratum with `n`, median
  and min..max range. Floor and ceiling rows are flagged as inconclusive for
  architecture comparison; in particular a `1.0` fresh rate is a saturation ceiling
  that requires a harder control and cannot be used to claim mechanism superiority.
- **D1 (negative transfer on change)**: if baseline `A_minimal - B_fresh` paired
  median/per-world is `<= -0.2` at 128 B observations, negative transfer is replicated
  on this frozen level; if `> -0.2` (including ties/contentious/floor) it is
  inconclusive on those worlds, not a mechanism result.
- **D2 (adaptation benefit of a candidate mechanism)**: arm X in `C/D/E` shows a
  practical adaptation benefit if the median of its paired `X - A_minimal` differences
  over the 30 world-seeds at 128 B observations is `>= +0.2` (reported also per seed
  and per world); `X - B_fresh >= +0.2` additionally indicates it exceeds the fresh
  control. If the median is `< +0.2` (including negative), no benefit is demonstrated
  (negative result).
- **D3 (retention constraint)**: significant retention loss is declared for an arm if
  at 128 B observations or after return its old skill-A task rate or old unchanged-probe
  accuracy is `>= 0.2` below its own pre-B value, or its old-task retention is `>= 0.2`
  below baseline A at that checkpoint. A mechanism is accepted as self-limiting only
  if it passes D2 **and** has no significant retention loss.
- **D4 (memory-growth and no-change constraint)**: uncontrolled memory growth is
  declared if final (after return) state bytes `> 2x` baseline A final state bytes, or
  any model memory component (`contexts`, pairs, `log`, `beliefs`, `pending`) exceeds
  `2x` baseline A final with an absolute excess above 64 entries (for contexts:
  `> max(4, 2x baseline)`). A mechanism is accepted only with controlled growth. The
  `steady` no-change control must not show false context/cause switches or false trust
  decays on unchanged observations; if it does, that is recorded as a false-change
  failure (counts and medians reported). Forgetting/false changes are reported
  separately from statistical uncertainty.
- **D5 (existing diagnostic controls, marked privileged)**: if
  `diag_remove_old_conflicting - A_minimal >= +0.2` or
  `diag_zero_old_knowledge - A_minimal >= +0.2` or
  `diag_diagnostic_model - A_minimal >= +0.2`, the corresponding diagnostic copy is
  associated with recovery in this configuration; it is an association only and is
  never an agent arm. `diag_ceiling=1.0` is the marked expected ceiling; a `1.0` result
  for any non-ceiling condition requires a harder control and is not accepted as
  superiority.
- **D6 (what the result changes)**: if an arm in C/D/E passes D2 with D3 and D4
  satisfied and stays stable in `steady`, the next step is a follow-up proposal to
  integrate that **existing** mechanism into the minimal default (owner approval; no
  new algorithm) and verify on a harder/independent control. If an arm improves
  adaptation but fails D3 or D4, the mechanism is rejected on that tradeoff. If no arm
  passes D2, record a negative result, do not add a mechanism, and run only the
  smallest next discriminating test (for example a calibrated non-floor slice or a
  written targeted old-conflict question). If D1 fails, stop broad tuning and report
  the inconclusive replication. If floor/ceiling saturation appears, treat it as
  inconclusive, not negative, and record the harder calibrated control needed.
- **Stream and safety checks**: identical B/return stream hashes across A/C/D/E and
  B_fresh; task/seed/world equality; any hash or budget mismatch raises `RuntimeError`
  and is a failure, not a result. `test` refused; no oracle inside agent arms;
  diagnostics only on deep copies and marked privileged; existing results, thresholds
  and commands are untouched; CPU under parallel load is not citable.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: tells whether an existing mechanism in the resident can self-limit calibrated detour6 negative transfer from its own prediction errors while retaining old skill-A knowledge, and separates adaptation gain, retention/forgetting, false changes in a no-change control, memory growth and self-directed acquisition cost on a 10-world val sample; worth a low-compute pilot that decides whether to keep a mechanism, reject it on tradeoff, or stop tuning with a negative result. |
| 1 | Claim: only the controlled 8-bit detour6 family and old I1 skill world on `val`, existing minimal resident and existing model mechanisms, 128+64 observations, 4 frozen detour6 tasks and 8 old skill-A tasks; diagnostic copies are analyses, not agents; no `test`, no general intelligence, no new algorithm, no biological claim. |
| 2 | Shortcuts/leakage: agents see only `(item, op, result)` observations, planner state and task outputs; no rules, level/phase/change label, hidden facts, reward-as-curiosity or diagnostic label reaches an agent arm. B/return streams are generated independently and checked by ordered SHA-256 across arms/fresh; matched fresh gets exactly the same stream; diagnostics use truth only on marked copies/ceiling; `test` refused by API and CLI. |
| 3 | Controls: same-world/task/seed/stream fresh B; baseline minimal A as strong current solution; existing per-arm mechanism C/D/E (trust decay, repeated local update, earlier context); no-change `steady` control for false changes/retention/memory; marked privileged copy ablations and true-model ceiling F; hash/budget checks. |
| 4 | Discriminating difficulty: frozen detour6 was calibrated on train with val fresh 0.467 (not saturated) and floor 0; per-world floor/ceiling is reported explicitly; a 1.0 arm/ceiling is flagged as needing a harder control; differences `< 0.2` are inconclusive, and floor worlds where all fail are not causal proof. |
| 5 | Fair comparison: same worlds, seeds, tasks, observation order for the memory-isolated comparison, action/tick/node budgets, and components except the named existing memory mechanism; experiences, own/delivered, updates, predictions, replays, organism vs diagnostic CPU, state bytes/RSS and memory components reported apart; shared-host CPU non-citable. |
| 6 | Generalization: only new world-seed instances on `val` of the frozen calibrated detour6 family plus old held-out skill-A tasks/probes; no tuning on val and no `test`; not a new task-family generalization claim. |
| 7 | Outcomes/uncertainty: per-world-seed rows, per-seed medians and per-world min..max ranges, descriptive pooled Wilson intervals over tasks, checkpoint curves, failures/floor/ceiling flagged; failure to meet the 0.2 practical threshold is kept apart from statistical uncertainty; no CI/p-value claim. |
| 8 | Lifelong/cost: one uninterrupted `Resident` per arm carries stages 1,2,5 then B and return A; all diagnostics are copies; self-directed acquisition is assessed separately on copies; experiences/replays/updates/CPU/RSS/state/memory growth and diagnostic CPU reported separately; no skills/SF added. |
| 9 | Next smallest test: decided by D1-D6 above - integrate a passing existing mechanism only in a follow-up with owner approval, reject a tradeoff, or record a negative result and either keep the minimal default (no new mechanism) or target the smallest discriminating calibrated slice/old-conflict question if floor/ceiling made the contrast inconclusive; `test` stays unused. |

## Results on `val` (10 worlds 0..9 x seeds 0,1,2 = 30 world-seeds per scenario)

Run in `python:3.13.18-slim`: `python -m lab.i1_nt3 --split val --worlds 10
--seeds 0,1,2 --jobs 4 --level detour6 --commit e92b44a --dirty yes --image
python:3.13.18-slim --out lab/runs/i1-nt3-val.json`. The pre-registered design
and criteria were committed as `e92b44a` before this screening; the strata
clarification and reporting edits are on the working tree (`dirty=yes`; the
worker harness does not commit). Raw JSON is git-ignored and not committed;
tables below are rendered from the JSON report by `lab.i1_nt3.render_report`.
All 30 world-seeds pass the ordered SHA-256 B/return stream checks across
A/C/D/E and B_fresh and the 128+64 observation budget. `test` was never used.
CPU is shared-host/parallel and not citable; `peak_rss_kib` is process-level
(61,972-62,032 KiB per row). Settings and command are in
[i1-nt3-manifest.txt](../results/i1-nt3-manifest.txt).

### Condition solved rate at 128 B observations per world-seed
