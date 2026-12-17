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
--seeds 0,1,2 --jobs 2 --level detour6 --commit 6db3af3 --dirty yes --image
python:3.13.18-slim --out lab/runs/i1-nt3-val.json`. The pre-registered design
and criteria were committed as `e92b44a` and the fresh-rate strata/reporting
clarification as `6db3af3` before this screening; the restored per-world-seed
paired-difference table is on the working tree (`dirty=yes`; the worker harness
does not commit). The frozen level `detour6` comes from the existing `cal6`
train calibration on `main` (train fresh 0.667; no new calibration or val
tuning). `test` was never used. Raw JSON is git-ignored and not committed;
tables below are rendered from the JSON report by `lab.i1_nt3.render_report`.
All 60 world-seed rows (30 per scenario) pass the ordered SHA-256 B/return
stream checks across A/C/D/E and B_fresh and the 128+64 observation budget.
CPU is shared-host/parallel and not citable; `peak_rss_kib` is process-level
(36,244-37,436 KiB per row) and also not citable. Settings and command are in
[i1-nt3-manifest.txt](../results/i1-nt3-manifest.txt).

split=val worlds=10 seeds=[0, 1, 2] level=detour6 scenarios=['change', 'steady'] conditions=['A_minimal', 'B_fresh', 'C_trust', 'D_repeat_update', 'E_early_context', 'diag_remove_old_conflicting', 'diag_zero_old_knowledge', 'diag_diagnostic_model', 'diag_ceiling']

Condition roles (marked diagnostics/oracles are never agent arms): A_minimal agent=yes diagnostic=no privileged=no oracle=no, B_fresh agent=yes diagnostic=no privileged=no oracle=no, C_trust agent=yes diagnostic=no privileged=no oracle=no, D_repeat_update agent=yes diagnostic=no privileged=no oracle=no, E_early_context agent=yes diagnostic=no privileged=no oracle=no, diag_remove_old_conflicting agent=no diagnostic=yes privileged=yes oracle=yes, diag_zero_old_knowledge agent=no diagnostic=yes privileged=yes oracle=no, diag_diagnostic_model agent=no diagnostic=yes privileged=yes oracle=yes, diag_ceiling agent=no diagnostic=yes privileged=yes oracle=yes.

Condition solved rate at 128 B observations per world-seed.
| scenario | world | seed | A_minimal | B_fresh | C_trust | D_repeat_update | E_early_context | diag_remove_old_conflicting | diag_zero_old_knowledge | diag_diagnostic_model | diag_ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | 0 | 0.000 | 1.000 | 0.250 | 0.250 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| steady | 0 | 0 | 0.875 | 0.250 | 0.875 | 0.875 | 0.875 | 1.000 | 0.500 | 1.000 | 1.000 |
| change | 0 | 1 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 0 | 1 | 0.875 | 0.250 | 0.875 | 0.875 | 0.875 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 0 | 2 | 0.250 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 0 | 2 | 0.875 | 0.250 | 0.875 | 0.875 | 0.875 | 1.000 | 0.250 | 1.000 | 1.000 |
| change | 1 | 0 | 0.000 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 1 | 0 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 1 | 1 | 0.000 | 1.000 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 1 | 1 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 1 | 2 | 0.000 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 1 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 2 | 0 | 0.250 | 1.000 | 0.250 | 0.250 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 2 | 0 | 0.750 | 1.000 | 0.750 | 0.750 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 2 | 1 | 0.250 | 1.000 | 0.250 | 0.250 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 2 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 2 | 2 | 0.000 | 1.000 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 2 | 2 | 1.000 | 1.000 | 0.750 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 3 | 0 | 0.500 | 1.000 | 0.500 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 3 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 3 | 1 | 0.500 | 1.000 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 3 | 1 | 0.750 | 0.750 | 0.750 | 0.750 | 0.875 | 1.000 | 0.750 | 1.000 | 1.000 |
| change | 3 | 2 | 0.250 | 1.000 | 0.250 | 0.250 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 3 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 4 | 0 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 4 | 0 | 1.000 | 1.000 | 1.000 | 0.875 | 0.625 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 4 | 1 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 4 | 1 | 0.875 | 1.000 | 0.375 | 0.375 | 0.375 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 4 | 2 | 0.000 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 4 | 2 | 1.000 | 1.000 | 0.750 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 5 | 0 | 0.250 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 5 | 0 | 0.750 | 0.750 | 1.000 | 1.000 | 0.875 | 0.750 | 0.750 | 1.000 | 1.000 |
| change | 5 | 1 | 0.000 | 1.000 | 0.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 5 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 5 | 2 | 0.250 | 1.000 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 5 | 2 | 0.750 | 0.875 | 1.000 | 0.875 | 0.625 | 1.000 | 0.875 | 1.000 | 1.000 |
| change | 6 | 0 | 0.250 | 1.000 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 6 | 0 | 1.000 | 0.750 | 1.000 | 1.000 | 0.500 | 1.000 | 0.750 | 1.000 | 1.000 |
| change | 6 | 1 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 6 | 1 | 1.000 | 0.500 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 1.000 | 1.000 |
| change | 6 | 2 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 6 | 2 | 0.875 | 0.500 | 0.750 | 0.750 | 0.250 | 0.750 | 0.625 | 1.000 | 1.000 |
| change | 7 | 0 | 0.250 | 1.000 | 0.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 7 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 7 | 1 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 7 | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 7 | 2 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 7 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 8 | 0 | 0.000 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 8 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 8 | 1 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 8 | 1 | 0.875 | 1.000 | 0.875 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 8 | 2 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 8 | 2 | 1.000 | 0.375 | 1.000 | 1.000 | 1.000 | 1.000 | 0.375 | 1.000 | 1.000 |
| change | 9 | 0 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 9 | 0 | 0.875 | 1.000 | 0.750 | 0.750 | 0.750 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 9 | 1 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 9 | 1 | 0.875 | 1.000 | 0.875 | 0.875 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| change | 9 | 2 | 0.250 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| steady | 9 | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

Checkpoint curves 0/16/32/64/128, recovery and self-acquisition final per seed per arm (median over worlds, min..max).
| scenario | seed | arm | c0 | c16 | c32 | c64 | c128 | recovery | self_final | self_recovery |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | A_minimal | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 64 | 0.250 | 128 |
| change | 0 | B_fresh | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 64 | 1.000 | 64 |
| change | 0 | C_trust | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 128 | 0.250 | 128 |
| change | 0 | D_repeat_update | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 128 | 0.250 | 128 |
| change | 0 | E_early_context | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 96 | 0.625 | 64 |
| change | 1 | A_minimal | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 128 | 0.250 | 128 |
| change | 1 | B_fresh | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 64 | 1.000 | 64 |
| change | 1 | C_trust | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | n/a | 0.250 | n/a |
| change | 1 | D_repeat_update | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 16 | 0.125 | n/a |
| change | 1 | E_early_context | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 128 | 0.250 | 64 |
| change | 2 | A_minimal | 0.000 | 0.000 | 0.000 | 0.000 | 0.125 | n/a | 0.250 | 128 |
| change | 2 | B_fresh | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 128 | 1.000 | 128 |
| change | 2 | C_trust | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | n/a | 0.250 | 128 |
| change | 2 | D_repeat_update | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | n/a | 0.250 | 128 |
| change | 2 | E_early_context | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 128 | 0.250 | 128 |
| steady | 0 | A_minimal | 0.812 | 0.938 | 0.938 | 0.875 | 0.938 | 0 | 0.938 | 0 |
| steady | 0 | B_fresh | 0.000 | 0.125 | 0.250 | 0.750 | 1.000 | 64 | 1.000 | 64 |
| steady | 0 | C_trust | 0.688 | 0.812 | 0.938 | 1.000 | 1.000 | 0 | 1.000 | 0 |
| steady | 0 | D_repeat_update | 0.625 | 0.812 | 0.875 | 1.000 | 1.000 | 0 | 1.000 | 0 |
| steady | 0 | E_early_context | 0.562 | 0.750 | 0.750 | 0.938 | 0.875 | 0 | 1.000 | 0 |
| steady | 1 | A_minimal | 0.562 | 0.875 | 0.875 | 0.875 | 0.875 | 0 | 1.000 | 0 |
| steady | 1 | B_fresh | 0.000 | 0.062 | 0.312 | 0.625 | 1.000 | 64 | 1.000 | 64 |
| steady | 1 | C_trust | 0.562 | 0.875 | 0.812 | 0.938 | 0.938 | 0 | 1.000 | 0 |
| steady | 1 | D_repeat_update | 0.750 | 0.875 | 0.875 | 0.938 | 0.938 | 0 | 1.000 | 0 |
| steady | 1 | E_early_context | 0.562 | 0.750 | 0.812 | 1.000 | 1.000 | 0 | 1.000 | 0 |
| steady | 2 | A_minimal | 0.750 | 0.812 | 0.875 | 0.938 | 1.000 | 0 | 0.875 | 0 |
| steady | 2 | B_fresh | 0.000 | 0.062 | 0.312 | 0.438 | 1.000 | 64 | 1.000 | 64 |
| steady | 2 | C_trust | 0.625 | 0.875 | 0.875 | 1.000 | 1.000 | 0 | 0.938 | 0 |
| steady | 2 | D_repeat_update | 0.625 | 0.750 | 0.875 | 1.000 | 0.938 | 0 | 0.938 | 0 |
| steady | 2 | E_early_context | 0.625 | 0.625 | 0.625 | 0.750 | 1.000 | 0 | 0.938 | 0 |

Retention, memory and acquisition per seed per arm (median over worlds, min..max for key rates; positive loss = drop).
| scenario | seed | arm | old_b | old_128 | old_ret | probe_loss_b | bytes_b..ret | wrong | conf | ctxchg | false | recovery | self_final |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | A_minimal | 0.812 (0.000..1.000) | 0.188 (0.000..0.750) | 0.438 (0.250..0.750) | 0.280 | 17128..25724 | 33.0 | 1.0 | 0.0 | 0.0 | 64 | 0.250 |
| change | 0 | B_fresh | 0.000 (0.000..0.125) | 0.000 (0.000) | 0.250 (0.000..0.500) | -0.326 | 4429..17882 | 15.5 | 0.0 | 0.0 | 0.0 | 64 | 1.000 |
| change | 0 | C_trust | 0.688 (0.250..1.000) | 0.125 (0.000..0.750) | 0.438 (0.125..0.750) | 0.283 | 18494..29960 | 36.0 | 4.0 | 0.0 | 0.0 | 128 | 0.250 |
| change | 0 | D_repeat_update | 0.625 (0.250..1.000) | 0.125 (0.000..0.750) | 0.438 (0.125..0.750) | 0.283 | 22312..41274 | 36.0 | 4.0 | 0.0 | 0.0 | 128 | 0.250 |
| change | 0 | E_early_context | 0.562 (0.125..1.000) | 0.000 (0.000..0.750) | 0.250 (0.125..0.750) | 0.591 | 22557..44285 | 25.5 | 1.0 | 1.0 | 0.0 | 96 | 0.625 |
| change | 1 | A_minimal | 0.562 (0.000..1.000) | 0.250 (0.000..0.750) | 0.500 (0.125..0.750) | 0.244 | 17273..26165 | 38.0 | 3.0 | 0.0 | 0.0 | 128 | 0.250 |
| change | 1 | B_fresh | 0.000 (0.000) | 0.000 (0.000) | 0.125 (0.000..0.625) | -0.326 | 4471..18005 | 14.5 | 0.0 | 0.0 | 0.0 | 64 | 1.000 |
| change | 1 | C_trust | 0.562 (0.250..1.000) | 0.125 (0.000..0.500) | 0.500 (0.250..0.750) | 0.280 | 18517..30555 | 35.0 | 3.0 | 0.0 | 0.0 | n/a | 0.250 |
| change | 1 | D_repeat_update | 0.750 (0.250..1.000) | 0.125 (0.000..0.500) | 0.500 (0.250..0.750) | 0.275 | 22345..42133 | 34.0 | 3.0 | 0.0 | 0.0 | 16 | 0.125 |
| change | 1 | E_early_context | 0.562 (0.000..1.000) | 0.000 (0.000..0.125) | 0.312 (0.000..1.000) | 0.566 | 22592..44740 | 24.0 | 1.0 | 1.0 | 0.0 | 128 | 0.250 |
| change | 2 | A_minimal | 0.750 (0.125..1.000) | 0.250 (0.000..0.500) | 0.438 (0.125..0.625) | 0.260 | 16983..25517 | 38.5 | 4.5 | 0.0 | 0.0 | n/a | 0.250 |
| change | 2 | B_fresh | 0.000 (0.000) | 0.000 (0.000) | 0.125 (0.000..0.625) | -0.326 | 4481..17932 | 15.0 | 0.0 | 0.0 | 0.0 | 128 | 1.000 |
| change | 2 | C_trust | 0.625 (0.375..1.000) | 0.188 (0.000..0.500) | 0.438 (0.250..0.625) | 0.275 | 18546..30144 | 35.0 | 4.5 | 0.0 | 0.0 | n/a | 0.250 |
| change | 2 | D_repeat_update | 0.625 (0.375..1.000) | 0.125 (0.000..0.500) | 0.438 (0.250..0.625) | 0.275 | 22320..41672 | 34.5 | 4.5 | 0.0 | 0.0 | n/a | 0.250 |
| change | 2 | E_early_context | 0.625 (0.125..1.000) | 0.000 (0.000..0.125) | 0.250 (0.000..0.750) | 0.560 | 22470..44275 | 23.5 | 1.0 | 1.0 | 0.0 | 128 | 0.250 |
| steady | 0 | A_minimal | 0.812 (0.000..1.000) | 0.938 (0.750..1.000) | 1.000 (0.750..1.000) | -0.012 | 17109..25790 | 5.0 | 0.0 | 0.0 | 0.0 | 0 | 0.938 |
| steady | 0 | B_fresh | 0.000 (0.000..0.125) | 1.000 (0.250..1.000) | 1.000 (1.000) | -1.000 | 4429..18386 | 18.5 | 0.0 | 0.0 | 0.0 | 64 | 1.000 |
| steady | 0 | C_trust | 0.688 (0.250..1.000) | 1.000 (0.750..1.000) | 1.000 (0.750..1.000) | -0.011 | 18504..30580 | 5.0 | 0.0 | 0.0 | 0.0 | 0 | 1.000 |
| steady | 0 | D_repeat_update | 0.625 (0.250..1.000) | 1.000 (0.750..1.000) | 1.000 (0.750..1.000) | -0.011 | 22322..42554 | 5.0 | 0.0 | 0.0 | 0.0 | 0 | 1.000 |
| steady | 0 | E_early_context | 0.562 (0.125..1.000) | 0.875 (0.250..1.000) | 1.000 (0.125..1.000) | -0.011 | 22595..36775 | 7.5 | 0.0 | 0.0 | 0.0 | 0 | 1.000 |
| steady | 1 | A_minimal | 0.562 (0.000..1.000) | 0.875 (0.750..1.000) | 1.000 (0.750..1.000) | -0.048 | 17273..25759 | 6.0 | 0.0 | 0.0 | 0.0 | 0 | 1.000 |
| steady | 1 | B_fresh | 0.000 (0.000) | 1.000 (0.250..1.000) | 1.000 (1.000) | -1.000 | 4471..18331 | 17.5 | 0.0 | 0.0 | 0.0 | 64 | 1.000 |
| steady | 1 | C_trust | 0.562 (0.250..1.000) | 0.938 (0.375..1.000) | 1.000 (0.625..1.000) | -0.012 | 18502..30504 | 4.5 | 0.0 | 0.0 | 0.0 | 0 | 1.000 |
| steady | 1 | D_repeat_update | 0.750 (0.250..1.000) | 0.938 (0.375..1.000) | 1.000 (0.625..1.000) | 0.000 | 22318..42222 | 4.0 | 0.0 | 0.0 | 0.0 | 0 | 1.000 |
| steady | 1 | E_early_context | 0.562 (0.000..1.000) | 1.000 (0.375..1.000) | 1.000 (0.250..1.000) | -0.023 | 22601..37072 | 8.5 | 0.0 | 0.0 | 0.0 | 0 | 1.000 |
| steady | 2 | A_minimal | 0.750 (0.125..1.000) | 1.000 (0.750..1.000) | 1.000 (0.750..1.000) | -0.048 | 16983..25459 | 6.0 | 0.0 | 0.0 | 0.0 | 0 | 0.875 |
| steady | 2 | B_fresh | 0.000 (0.000) | 1.000 (0.250..1.000) | 1.000 (0.375..1.000) | -1.000 | 4481..18344 | 19.5 | 0.0 | 0.0 | 0.0 | 64 | 1.000 |
| steady | 2 | C_trust | 0.625 (0.375..1.000) | 1.000 (0.750..1.000) | 1.000 (0.625..1.000) | -0.047 | 18517..30344 | 4.0 | 0.5 | 0.0 | 0.0 | 0 | 0.938 |
| steady | 2 | D_repeat_update | 0.625 (0.375..1.000) | 0.938 (0.750..1.000) | 1.000 (0.625..1.000) | -0.047 | 22396..42188 | 3.5 | 0.0 | 0.0 | 0.0 | 0 | 0.938 |
| steady | 2 | E_early_context | 0.625 (0.125..1.000) | 1.000 (0.250..1.000) | 1.000 (0.250..1.000) | -0.060 | 22451..40456 | 15.5 | 1.0 | 1.0 | 0.0 | 0 | 0.938 |

Paired differences vs A_minimal and vs B_fresh per world-seed.
| scenario | world | seed | B_fresh-A | C_trust-A | D_repeat_update-A | E_early_context-A | diag_remove_old_conflicting-A | diag_zero_old_knowledge-A | diag_diagnostic_model-A | diag_ceiling-A | C_trust-fresh | D_repeat_update-fresh | E_early_context-fresh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | 0 | 1.000 | 0.250 | 0.250 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | -0.750 | -0.750 | 0.000 |
| steady | 0 | 0 | -0.625 | 0.000 | 0.000 | 0.000 | 0.125 | -0.375 | 0.125 | 0.125 | 0.625 | 0.625 | 0.625 |
| change | 0 | 1 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | -1.000 | -1.000 |
| steady | 0 | 1 | -0.625 | 0.000 | 0.000 | 0.000 | 0.125 | -0.625 | 0.125 | 0.125 | 0.625 | 0.625 | 0.625 |
| change | 0 | 2 | 0.750 | -0.250 | -0.250 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -1.000 | -1.000 | 0.000 |
| steady | 0 | 2 | -0.625 | 0.000 | 0.000 | 0.000 | 0.125 | -0.625 | 0.125 | 0.125 | 0.625 | 0.625 | 0.625 |
| change | 1 | 0 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -0.750 | -0.750 | 0.000 |
| steady | 1 | 0 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.000 | 0.000 | 0.000 |
| change | 1 | 1 | 1.000 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | -0.750 | -0.750 | -0.750 |
| steady | 1 | 1 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | 0.000 | 0.000 | 0.000 |
| change | 1 | 2 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -0.750 | -0.750 | 0.000 |
| steady | 1 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 2 | 0 | 0.750 | 0.000 | 0.000 | -0.250 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | -1.000 |
| steady | 2 | 0 | 0.250 | 0.000 | 0.000 | -0.500 | 0.250 | 0.250 | 0.250 | 0.250 | -0.250 | -0.250 | -0.750 |
| change | 2 | 1 | 0.750 | 0.000 | 0.000 | -0.250 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | -1.000 |
| steady | 2 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 2 | 2 | 1.000 | 0.250 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | -0.750 | -0.750 | -0.750 |
| steady | 2 | 2 | 0.000 | -0.250 | -0.250 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -0.250 | -0.250 | 0.000 |
| change | 3 | 0 | 0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | -0.500 | -0.500 | 0.000 |
| steady | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 3 | 1 | 0.500 | -0.250 | -0.250 | -0.250 | 0.500 | 0.500 | 0.500 | 0.500 | -0.750 | -0.750 | -0.750 |
| steady | 3 | 1 | 0.000 | 0.000 | 0.000 | 0.125 | 0.250 | 0.000 | 0.250 | 0.250 | 0.000 | 0.000 | 0.125 |
| change | 3 | 2 | 0.750 | 0.000 | 0.000 | -0.250 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | -1.000 |
| steady | 3 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 4 | 0 | 0.750 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | 0.000 |
| steady | 4 | 0 | 0.000 | 0.000 | -0.125 | -0.375 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -0.125 | -0.375 |
| change | 4 | 1 | 0.750 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | 0.000 |
| steady | 4 | 1 | 0.125 | -0.500 | -0.500 | -0.500 | 0.125 | 0.125 | 0.125 | 0.125 | -0.625 | -0.625 | -0.625 |
| change | 4 | 2 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -0.750 | -0.750 | 0.000 |
| steady | 4 | 2 | 0.000 | -0.250 | -0.250 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -0.250 | -0.250 | 0.000 |
| change | 5 | 0 | 0.750 | -0.250 | -0.250 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -1.000 | -1.000 | 0.000 |
| steady | 5 | 0 | 0.000 | 0.250 | 0.250 | 0.125 | 0.000 | 0.000 | 0.250 | 0.250 | 0.250 | 0.250 | 0.125 |
| change | 5 | 1 | 1.000 | 0.000 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | -0.750 | 0.000 |
| steady | 5 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 5 | 2 | 0.750 | 0.000 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | -0.750 |
| steady | 5 | 2 | 0.125 | 0.250 | 0.125 | -0.125 | 0.250 | 0.125 | 0.250 | 0.250 | 0.125 | 0.000 | -0.250 |
| change | 6 | 0 | 0.750 | 0.000 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | -0.750 |
| steady | 6 | 0 | -0.250 | 0.000 | 0.000 | -0.500 | 0.000 | -0.250 | 0.000 | 0.000 | 0.250 | 0.250 | -0.250 |
| change | 6 | 1 | 0.750 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | 0.000 |
| steady | 6 | 1 | -0.500 | 0.000 | 0.000 | 0.000 | 0.000 | -0.500 | 0.000 | 0.000 | 0.500 | 0.500 | 0.500 |
| change | 6 | 2 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | -1.000 | 0.000 |
| steady | 6 | 2 | -0.375 | -0.125 | -0.125 | -0.625 | -0.125 | -0.250 | 0.125 | 0.125 | 0.250 | 0.250 | -0.250 |
| change | 7 | 0 | 0.750 | -0.250 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -1.000 | -0.750 | 0.000 |
| steady | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 7 | 1 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | -1.000 | 0.000 |
| steady | 7 | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 7 | 2 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | -1.000 | 0.000 |
| steady | 7 | 2 | 0.000 | 0.000 | 0.000 | -0.750 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | -0.750 |
| change | 8 | 0 | 1.000 | 0.250 | 0.250 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -0.750 | -0.750 | 0.000 |
| steady | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| change | 8 | 1 | 0.750 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | 0.000 |
| steady | 8 | 1 | 0.125 | 0.000 | 0.000 | 0.000 | 0.125 | 0.125 | 0.125 | 0.125 | -0.125 | -0.125 | -0.125 |
| change | 8 | 2 | 0.750 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | 0.000 |
| steady | 8 | 2 | -0.625 | 0.000 | 0.000 | 0.000 | 0.000 | -0.625 | 0.000 | 0.000 | 0.625 | 0.625 | 0.625 |
| change | 9 | 0 | 1.000 | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | -1.000 | -1.000 | 0.000 |
| steady | 9 | 0 | 0.125 | -0.125 | -0.125 | -0.125 | 0.125 | 0.125 | 0.125 | 0.125 | -0.250 | -0.250 | -0.250 |
| change | 9 | 1 | 0.750 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | 0.000 |
| steady | 9 | 1 | 0.125 | 0.000 | 0.000 | 0.125 | 0.125 | 0.125 | 0.125 | 0.125 | -0.125 | -0.125 | 0.000 |
| change | 9 | 2 | 0.750 | 0.000 | 0.000 | 0.750 | 0.750 | 0.750 | 0.750 | 0.750 | -0.750 | -0.750 | 0.000 |
| steady | 9 | 2 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

Paired differences are also summarized per scenario and per fresh-rate stratum below.

Pooled condition rates with descriptive Wilson 95% intervals (world-correlated, not a significance test).
| scenario | condition | solved | tasks | rate | wilson95 | world_median | world_min..max | agent | diagnostic | privileged | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | A_minimal | 19 | 120 | 0.158 | 0.104..0.234 | 0.250 | 0.000..0.500 | yes | no | no | no |
| change | B_fresh | 120 | 120 | 1.000 | 0.969..1.000 | 1.000 | 1.000..1.000 | yes | no | no | no |
| change | C_trust | 22 | 120 | 0.183 | 0.124..0.262 | 0.250 | 0.000..0.500 | yes | no | no | no |
| change | D_repeat_update | 24 | 120 | 0.200 | 0.138..0.280 | 0.250 | 0.000..0.500 | yes | no | no | no |
| change | E_early_context | 89 | 120 | 0.742 | 0.657..0.812 | 1.000 | 0.000..1.000 | yes | no | no | no |
| change | diag_remove_old_conflicting | 116 | 120 | 0.967 | 0.917..0.987 | 1.000 | 0.000..1.000 | no | yes | yes | yes |
| change | diag_zero_old_knowledge | 120 | 120 | 1.000 | 0.969..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | no |
| change | diag_diagnostic_model | 120 | 120 | 1.000 | 0.969..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | yes |
| change | diag_ceiling | 120 | 120 | 1.000 | 0.969..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | yes |
| steady | A_minimal | 222 | 240 | 0.925 | 0.885..0.952 | 1.000 | 0.750..1.000 | yes | no | no | no |
| steady | B_fresh | 202 | 240 | 0.842 | 0.790..0.882 | 1.000 | 0.250..1.000 | yes | no | no | no |
| steady | C_trust | 218 | 240 | 0.908 | 0.865..0.939 | 1.000 | 0.375..1.000 | yes | no | no | no |
| steady | D_repeat_update | 216 | 240 | 0.900 | 0.856..0.932 | 1.000 | 0.375..1.000 | yes | no | no | no |
| steady | E_early_context | 199 | 240 | 0.829 | 0.776..0.872 | 1.000 | 0.250..1.000 | yes | no | no | no |
| steady | diag_remove_old_conflicting | 236 | 240 | 0.983 | 0.958..0.994 | 1.000 | 0.750..1.000 | no | yes | yes | yes |
| steady | diag_zero_old_knowledge | 205 | 240 | 0.854 | 0.804..0.893 | 1.000 | 0.250..1.000 | no | yes | yes | no |
| steady | diag_diagnostic_model | 240 | 240 | 1.000 | 0.984..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | yes |
| steady | diag_ceiling | 240 | 240 | 1.000 | 0.984..1.000 | 1.000 | 1.000..1.000 | no | yes | yes | yes |

Per-seed condition medians/ranges and arm checkpoint medians (no CI claimed; differences < 0.2 inconclusive).
| scenario | seed | condition | solved_median | solved_range | old_task_median | probe_unch_median | c0 | c16 | c32 | c64 | c128 | recovery_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | A_minimal | 0.250 | 0.000..0.500 | 0.188 | 0.663 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 64.000 |
| change | 0 | B_fresh | 1.000 | 1.000 | 0.000 | 0.326 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 64.000 |
| change | 0 | C_trust | 0.250 | 0.000..0.500 | 0.125 | 0.675 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 128.000 |
| change | 0 | D_repeat_update | 0.250 | 0.000..0.500 | 0.125 | 0.671 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 128.000 |
| change | 0 | E_early_context | 1.000 | 0.000..1.000 | 0.000 | 0.296 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 96.000 |
| change | 0 | diag_remove_old_conflicting | 1.000 | 0.000..1.000 | 0.000 | 0.332 | - | - | - | - | - | - |
| change | 0 | diag_zero_old_knowledge | 1.000 | 1.000 | 0.000 | 0.326 | - | - | - | - | - | - |
| change | 0 | diag_diagnostic_model | 1.000 | 1.000 | 0.000 | 0.277 | - | - | - | - | - | - |
| change | 0 | diag_ceiling | 1.000 | 1.000 | 0.000 | 0.277 | - | - | - | - | - | - |
| change | 1 | A_minimal | 0.250 | 0.000..0.500 | 0.250 | 0.675 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 128.000 |
| change | 1 | B_fresh | 1.000 | 1.000 | 0.000 | 0.326 | 0.000 | 0.000 | 0.000 | 1.000 | 1.000 | 64.000 |
| change | 1 | C_trust | 0.250 | 0.000..0.250 | 0.125 | 0.663 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | - |
| change | 1 | D_repeat_update | 0.250 | 0.000..0.250 | 0.125 | 0.663 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | 16.000 |
| change | 1 | E_early_context | 1.000 | 0.000..1.000 | 0.000 | 0.345 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 128.000 |
| change | 1 | diag_remove_old_conflicting | 1.000 | 1.000 | 0.000 | 0.332 | - | - | - | - | - | - |
| change | 1 | diag_zero_old_knowledge | 1.000 | 1.000 | 0.000 | 0.326 | - | - | - | - | - | - |
| change | 1 | diag_diagnostic_model | 1.000 | 1.000 | 0.000 | 0.277 | - | - | - | - | - | - |
| change | 1 | diag_ceiling | 1.000 | 1.000 | 0.000 | 0.277 | - | - | - | - | - | - |
| change | 2 | A_minimal | 0.125 | 0.000..0.250 | 0.250 | 0.646 | 0.000 | 0.000 | 0.000 | 0.000 | 0.125 | - |
| change | 2 | B_fresh | 1.000 | 1.000 | 0.000 | 0.326 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 128.000 |
| change | 2 | C_trust | 0.250 | 0.000..0.250 | 0.188 | 0.699 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | - |
| change | 2 | D_repeat_update | 0.250 | 0.000..0.250 | 0.125 | 0.686 | 0.000 | 0.000 | 0.000 | 0.000 | 0.250 | - |
| change | 2 | E_early_context | 1.000 | 0.000..1.000 | 0.000 | 0.326 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 128.000 |
| change | 2 | diag_remove_old_conflicting | 1.000 | 1.000 | 0.000 | 0.326 | - | - | - | - | - | - |
| change | 2 | diag_zero_old_knowledge | 1.000 | 1.000 | 0.000 | 0.326 | - | - | - | - | - | - |
| change | 2 | diag_diagnostic_model | 1.000 | 1.000 | 0.000 | 0.277 | - | - | - | - | - | - |
| change | 2 | diag_ceiling | 1.000 | 1.000 | 0.000 | 0.277 | - | - | - | - | - | - |
| steady | 0 | A_minimal | 0.938 | 0.750..1.000 | 0.938 | 0.976 | 0.812 | 0.938 | 0.938 | 0.875 | 0.938 | 0.000 |
| steady | 0 | B_fresh | 1.000 | 0.250..1.000 | 1.000 | 1.000 | 0.000 | 0.125 | 0.250 | 0.750 | 1.000 | 64.000 |
| steady | 0 | C_trust | 1.000 | 0.750..1.000 | 1.000 | 1.000 | 0.688 | 0.812 | 0.938 | 1.000 | 1.000 | 0.000 |
| steady | 0 | D_repeat_update | 1.000 | 0.750..1.000 | 1.000 | 1.000 | 0.625 | 0.812 | 0.875 | 1.000 | 1.000 | 0.000 |
| steady | 0 | E_early_context | 0.875 | 0.250..1.000 | 0.875 | 1.000 | 0.562 | 0.750 | 0.750 | 0.938 | 0.875 | 0.000 |
| steady | 0 | diag_remove_old_conflicting | 1.000 | 0.750..1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 0 | diag_zero_old_knowledge | 1.000 | 0.500..1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 0 | diag_diagnostic_model | 1.000 | 1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 0 | diag_ceiling | 1.000 | 1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 1 | A_minimal | 0.875 | 0.750..1.000 | 0.875 | 1.000 | 0.562 | 0.875 | 0.875 | 0.875 | 0.875 | 0.000 |
| steady | 1 | B_fresh | 1.000 | 0.250..1.000 | 1.000 | 1.000 | 0.000 | 0.062 | 0.312 | 0.625 | 1.000 | 64.000 |
| steady | 1 | C_trust | 0.938 | 0.375..1.000 | 0.938 | 0.976 | 0.562 | 0.875 | 0.812 | 0.938 | 0.938 | 0.000 |
| steady | 1 | D_repeat_update | 0.938 | 0.375..1.000 | 0.938 | 0.976 | 0.750 | 0.875 | 0.875 | 0.938 | 0.938 | 0.000 |
| steady | 1 | E_early_context | 1.000 | 0.375..1.000 | 1.000 | 0.988 | 0.562 | 0.750 | 0.812 | 1.000 | 1.000 | 0.000 |
| steady | 1 | diag_remove_old_conflicting | 1.000 | 1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 1 | diag_zero_old_knowledge | 1.000 | 0.250..1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 1 | diag_diagnostic_model | 1.000 | 1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 1 | diag_ceiling | 1.000 | 1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 2 | A_minimal | 1.000 | 0.750..1.000 | 1.000 | 1.000 | 0.750 | 0.812 | 0.875 | 0.938 | 1.000 | 0.000 |
| steady | 2 | B_fresh | 1.000 | 0.250..1.000 | 1.000 | 1.000 | 0.000 | 0.062 | 0.312 | 0.438 | 1.000 | 64.000 |
| steady | 2 | C_trust | 1.000 | 0.750..1.000 | 1.000 | 1.000 | 0.625 | 0.875 | 0.875 | 1.000 | 1.000 | 0.000 |
| steady | 2 | D_repeat_update | 0.938 | 0.750..1.000 | 0.938 | 1.000 | 0.625 | 0.750 | 0.875 | 1.000 | 0.938 | 0.000 |
| steady | 2 | E_early_context | 1.000 | 0.250..1.000 | 1.000 | 0.988 | 0.625 | 0.625 | 0.625 | 0.750 | 1.000 | 0.000 |
| steady | 2 | diag_remove_old_conflicting | 1.000 | 0.750..1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 2 | diag_zero_old_knowledge | 1.000 | 0.250..1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 2 | diag_diagnostic_model | 1.000 | 1.000 | 1.000 | 1.000 | - | - | - | - | - | - |
| steady | 2 | diag_ceiling | 1.000 | 1.000 | 1.000 | 1.000 | - | - | - | - | - | - |

Per-seed experienced/updates/prediction/replay/CPU and memory counters per arm (median over worlds; CPU not citable under shared load).
| scenario | seed | arm | experiences | own | delivered | updates | predictions | replays | organism_cpu_us | diagnostic_cpu_us | cpu_us | state_bytes | contexts | pairs | log | beliefs | pend | switches | creates | evictions | rejected | decays | changes | peak_rss_kib |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | A_minimal | 287 | 287 | 0 | 262 | 7474 | 0 | 314849.1 | 609605.5 | 924453.8 | 25724 | 1 | 262 | 0 | 0 | 5 | 0 | 0 | 0 | 5 | 0 | 0 | 37316 |
| change | 0 | B_fresh | 192 | 192 | 0 | 181 | 0 | 0 | 91458.5 | 266206.6 | 358156.1 | 17882 | 1 | 181 | 0 | 0 | 3 | 0 | 0 | 0 | 3 | 0 | 0 | 37316 |
| change | 0 | C_trust | 285 | 285 | 0 | 264 | 8131 | 0 | 319984.6 | 588421.3 | 927806.7 | 29960 | 1 | 262 | 0 | 262 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 37316 |
| change | 0 | D_repeat_update | 285 | 285 | 0 | 266 | 8131 | 0 | 319692.8 | 686383.9 | 1032667.4 | 41274 | 1 | 262 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| change | 0 | E_early_context | 288 | 288 | 0 | 279 | 8131 | 0 | 152350.1 | 414840.2 | 564027.0 | 44285 | 3 | 279 | 288 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 37316 |
| change | 1 | A_minimal | 282 | 282 | 0 | 263 | 8114 | 0 | 329898.8 | 610946.0 | 911997.3 | 26165 | 1 | 263 | 0 | 0 | 6 | 0 | 0 | 0 | 7 | 0 | 0 | 37316 |
| change | 1 | B_fresh | 192 | 192 | 0 | 184 | 0 | 0 | 92485.6 | 263560.9 | 359273.2 | 18005 | 1 | 184 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 37316 |
| change | 1 | C_trust | 281 | 281 | 0 | 272 | 9404 | 0 | 327792.3 | 584202.0 | 900758.9 | 30555 | 1 | 264 | 0 | 264 | 0 | 0 | 0 | 0 | 1 | 5 | 0 | 37316 |
| change | 1 | D_repeat_update | 283 | 283 | 0 | 272 | 8887 | 0 | 329646.4 | 667274.0 | 987237.8 | 42133 | 1 | 266 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| change | 1 | E_early_context | 285 | 285 | 0 | 276 | 9335 | 0 | 133909.1 | 455434.6 | 580759.9 | 44740 | 3 | 276 | 285 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 37316 |
| change | 2 | A_minimal | 277 | 277 | 0 | 254 | 9217 | 0 | 325825.1 | 620561.1 | 921695.0 | 25517 | 1 | 254 | 0 | 0 | 7 | 0 | 0 | 0 | 7 | 0 | 0 | 37316 |
| change | 2 | B_fresh | 192 | 192 | 0 | 181 | 0 | 0 | 87088.9 | 258011.1 | 350354.4 | 17932 | 1 | 181 | 0 | 0 | 3 | 0 | 0 | 0 | 3 | 0 | 0 | 37316 |
| change | 2 | C_trust | 286 | 286 | 0 | 268 | 8425 | 0 | 329478.6 | 607416.1 | 932392.6 | 30144 | 1 | 264 | 0 | 264 | 0 | 0 | 0 | 0 | 1 | 5 | 0 | 37316 |
| change | 2 | D_repeat_update | 286 | 286 | 0 | 272 | 8425 | 0 | 330587.5 | 677619.0 | 1025824.8 | 41672 | 1 | 264 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| change | 2 | E_early_context | 292 | 292 | 0 | 282 | 9092 | 0 | 169539.4 | 466642.3 | 629781.0 | 44275 | 3 | 281 | 292 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 0 | A_minimal | 287 | 287 | 0 | 276 | 7474 | 0 | 219968.5 | 283044.9 | 506777.3 | 25790 | 1 | 276 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 37316 |
| steady | 0 | B_fresh | 192 | 192 | 0 | 191 | 0 | 0 | 78168.7 | 304593.3 | 382135.0 | 18386 | 1 | 191 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 0 | C_trust | 285 | 285 | 0 | 276 | 8131 | 0 | 220902.1 | 308250.4 | 545224.2 | 30580 | 1 | 275 | 0 | 275 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 0 | D_repeat_update | 285 | 285 | 0 | 277 | 8131 | 0 | 224041.5 | 439116.8 | 661078.4 | 42554 | 1 | 276 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 0 | E_early_context | 288 | 288 | 0 | 280 | 8131 | 0 | 206022.2 | 405761.8 | 605651.6 | 36775 | 1 | 279 | 288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 1 | A_minimal | 282 | 282 | 0 | 267 | 8114 | 0 | 207998.7 | 318073.5 | 537258.4 | 25759 | 1 | 267 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 1 | B_fresh | 192 | 192 | 0 | 192 | 0 | 0 | 82211.4 | 266355.3 | 348093.4 | 18331 | 1 | 192 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 1 | C_trust | 281 | 281 | 0 | 273 | 9404 | 0 | 216799.8 | 333095.0 | 535561.5 | 30504 | 1 | 273 | 0 | 273 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 1 | D_repeat_update | 283 | 283 | 0 | 275 | 8887 | 0 | 218009.6 | 376251.8 | 603624.0 | 42222 | 1 | 274 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 1 | E_early_context | 285 | 285 | 0 | 278 | 9335 | 0 | 195048.7 | 353406.6 | 515184.5 | 37072 | 1 | 277 | 285 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 2 | A_minimal | 277 | 277 | 0 | 267 | 9217 | 0 | 232142.7 | 281862.7 | 498412.4 | 25459 | 1 | 267 | 0 | 0 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 37316 |
| steady | 2 | B_fresh | 192 | 192 | 0 | 190 | 0 | 0 | 78852.5 | 304886.0 | 379717.6 | 18344 | 1 | 190 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 2 | C_trust | 286 | 286 | 0 | 273 | 8425 | 0 | 221420.1 | 292560.3 | 516997.5 | 30344 | 1 | 272 | 0 | 272 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 37316 |
| steady | 2 | D_repeat_update | 286 | 286 | 0 | 273 | 8425 | 0 | 230474.8 | 381735.3 | 616239.1 | 42188 | 1 | 272 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 37316 |
| steady | 2 | E_early_context | 292 | 292 | 0 | 278 | 9092 | 0 | 177471.8 | 367482.8 | 548441.5 | 40456 | 2 | 278 | 292 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 37316 |

Model counter changes during B and return A per seed per arm (median over worlds; from checkpoint memory snapshots).
| scenario | seed | arm | switches_b | creates_b | evictions_b | rejected_b | decays_b | changes_b | switches_ret | creates_ret | evictions_ret | rejected_ret | decays_ret | changes_ret |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | 0 | A_minimal | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 4 | 0 | 0 |
| change | 0 | B_fresh | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| change | 0 | C_trust | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 6 | 0 |
| change | 0 | D_repeat_update | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| change | 0 | E_early_context | 1 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| change | 1 | A_minimal | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 6 | 0 | 0 |
| change | 1 | B_fresh | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| change | 1 | C_trust | 0 | 0 | 0 | 0 | 3 | 0 | 0 | 0 | 0 | 2 | 4 | 0 |
| change | 1 | D_repeat_update | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| change | 1 | E_early_context | 1 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 |
| change | 2 | A_minimal | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| change | 2 | B_fresh | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| change | 2 | C_trust | 0 | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 0 | 2 | 6 | 0 |
| change | 2 | D_repeat_update | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| change | 2 | E_early_context | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |
| steady | 0 | A_minimal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 0 | B_fresh | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 0 | C_trust | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 0 | D_repeat_update | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 0 | E_early_context | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 1 | A_minimal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 1 | B_fresh | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 1 | C_trust | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 1 | D_repeat_update | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 1 | E_early_context | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 2 | A_minimal | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |
| steady | 2 | B_fresh | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 2 | C_trust | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| steady | 2 | D_repeat_update | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| steady | 2 | E_early_context | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 |

Overall paired summaries per scenario over all world-seeds (median and min..max; differences < 0.2 inconclusive).
| scenario | pair | solved_median | solved_range | retention_median | retention_range |
| --- | --- | --- | --- | --- | --- |
| change | B_fresh-A | 0.750 | 0.500..1.000 | -0.250 | -0.750..0.000 |
| change | C_trust-A | 0.000 | -0.250..0.250 | 0.000 | -0.625..0.375 |
| change | D_repeat_update-A | 0.000 | -0.250..0.250 | 0.000 | -0.625..0.375 |
| change | E_early_context-A | 0.750 | -0.250..1.000 | -0.188 | -0.750..0.000 |
| change | diag_remove_old_conflicting-A | 0.750 | 0.000..1.000 | -0.250 | -0.750..0.125 |
| change | diag_zero_old_knowledge-A | 0.750 | 0.500..1.000 | -0.250 | -0.750..0.125 |
| change | diag_diagnostic_model-A | 0.750 | 0.500..1.000 | -0.250 | -0.750..0.000 |
| change | diag_ceiling-A | 0.750 | 0.500..1.000 | -0.250 | -0.750..0.000 |
| change | C_trust-fresh | -0.750 | -1.000..-0.500 | - | - |
| change | D_repeat_update-fresh | -0.750 | -1.000..-0.500 | - | - |
| change | E_early_context-fresh | 0.000 | -1.000..0.000 | - | - |
| steady | B_fresh-A | 0.000 | -0.625..0.250 | 0.000 | -0.625..0.250 |
| steady | C_trust-A | 0.000 | -0.500..0.250 | 0.000 | -0.500..0.250 |
| steady | D_repeat_update-A | 0.000 | -0.500..0.250 | 0.000 | -0.500..0.250 |
| steady | E_early_context-A | 0.000 | -0.750..0.125 | 0.000 | -0.750..0.125 |
| steady | diag_remove_old_conflicting-A | 0.000 | -0.125..0.250 | 0.000 | -0.125..0.250 |
| steady | diag_zero_old_knowledge-A | 0.000 | -0.625..0.250 | 0.000 | -0.625..0.250 |
| steady | diag_diagnostic_model-A | 0.000 | 0.000..0.250 | 0.000 | 0.000..0.250 |
| steady | diag_ceiling-A | 0.000 | 0.000..0.250 | 0.000 | 0.000..0.250 |
| steady | C_trust-fresh | 0.000 | -0.625..0.625 | - | - |
| steady | D_repeat_update-fresh | 0.000 | -0.625..0.625 | - | - |
| steady | E_early_context-fresh | 0.000 | -0.750..0.625 | - | - |

Paired differences by fresh-rate stratum (fresh=0 floor, fresh=1 ceiling, 0<fresh<1 other) per scenario (median and min..max; empty strata omitted).
| scenario | stratum | n | pair | solved_median | solved_range |
| --- | --- | --- | --- | --- | --- |
| change | ceiling | 30 | B_fresh-A | 0.750 | 0.500..1.000 |
| change | ceiling | 30 | C_trust-A | 0.000 | -0.250..0.250 |
| change | ceiling | 30 | D_repeat_update-A | 0.000 | -0.250..0.250 |
| change | ceiling | 30 | E_early_context-A | 0.750 | -0.250..1.000 |
| change | ceiling | 30 | diag_remove_old_conflicting-A | 0.750 | 0.000..1.000 |
| change | ceiling | 30 | diag_zero_old_knowledge-A | 0.750 | 0.500..1.000 |
| change | ceiling | 30 | diag_diagnostic_model-A | 0.750 | 0.500..1.000 |
| change | ceiling | 30 | diag_ceiling-A | 0.750 | 0.500..1.000 |
| change | ceiling | 30 | C_trust-fresh | -0.750 | -1.000..-0.500 |
| change | ceiling | 30 | D_repeat_update-fresh | -0.750 | -1.000..-0.500 |
| change | ceiling | 30 | E_early_context-fresh | 0.000 | -1.000..0.000 |
| steady | ceiling | 20 | B_fresh-A | 0.000 | 0.000..0.250 |
| steady | ceiling | 20 | C_trust-A | 0.000 | -0.500..0.125 |
| steady | ceiling | 20 | D_repeat_update-A | 0.000 | -0.500..0.125 |
| steady | ceiling | 20 | E_early_context-A | 0.000 | -0.750..0.125 |
| steady | ceiling | 20 | diag_remove_old_conflicting-A | 0.000 | 0.000..0.250 |
| steady | ceiling | 20 | diag_zero_old_knowledge-A | 0.000 | 0.000..0.250 |
| steady | ceiling | 20 | diag_diagnostic_model-A | 0.000 | 0.000..0.250 |
| steady | ceiling | 20 | diag_ceiling-A | 0.000 | 0.000..0.250 |
| steady | ceiling | 20 | C_trust-fresh | 0.000 | -0.625..0.000 |
| steady | ceiling | 20 | D_repeat_update-fresh | 0.000 | -0.625..0.000 |
| steady | ceiling | 20 | E_early_context-fresh | 0.000 | -0.750..0.000 |
| steady | other | 10 | B_fresh-A | -0.438 | -0.625..0.125 |
| steady | other | 10 | C_trust-A | 0.000 | -0.125..0.250 |
| steady | other | 10 | D_repeat_update-A | 0.000 | -0.125..0.250 |
| steady | other | 10 | E_early_context-A | 0.000 | -0.625..0.125 |
| steady | other | 10 | diag_remove_old_conflicting-A | 0.062 | -0.125..0.250 |
| steady | other | 10 | diag_zero_old_knowledge-A | -0.312 | -0.625..0.125 |
| steady | other | 10 | diag_diagnostic_model-A | 0.125 | 0.000..0.250 |
| steady | other | 10 | diag_ceiling-A | 0.125 | 0.000..0.250 |
| steady | other | 10 | C_trust-fresh | 0.375 | 0.000..0.625 |
| steady | other | 10 | D_repeat_update-fresh | 0.375 | 0.000..0.625 |
| steady | other | 10 | E_early_context-fresh | 0.312 | -0.250..0.625 |

Retention-loss and acquisition summary per mechanism arm per scenario (positive loss = drop from pre-B).
| scenario | arm | old_loss_b | old_loss_return | probe_loss_b | wrong_median | conflict_median | false_median | recovery_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| change | A_minimal | -0.500..1.000 | -0.500..0.875 | -0.091..0.439 | 38.000 | 3.000 | 0.000 | 96.000 |
| change | C_trust | -0.125..0.875 | -0.500..0.750 | 0.045..0.415 | 35.000 | 4.000 | 0.000 | 128.000 |
| change | D_repeat_update | -0.125..1.000 | -0.500..0.625 | 0.045..0.400 | 34.500 | 4.000 | 0.000 | 72.000 |
| change | E_early_context | -0.125..1.000 | -0.250..1.000 | 0.068..0.800 | 24.000 | 1.000 | 0.000 | 128.000 |
| steady | A_minimal | -0.875..0.125 | -1.000..0.125 | -0.750..0.067 | 6.000 | 0.000 | 0.000 | 0.000 |
| steady | C_trust | -0.750..0.125 | -0.750..0.125 | -0.182..0.050 | 4.500 | 0.000 | 0.000 | 0.000 |
| steady | D_repeat_update | -0.750..0.125 | -0.750..0.125 | -0.182..0.050 | 4.000 | 0.000 | 0.000 | 0.000 |
| steady | E_early_context | -0.875..0.750 | -0.875..0.625 | -0.568..0.561 | 8.500 | 0.000 | 0.000 | 0.000 |

## Research validity (after)

| # | Answer |
|---|---|
| 0 | What the result shows: on the frozen `detour6` level at 128 B observations, `A_minimal - B_fresh` has median `-0.750` (range `-1.000..-0.500`) on `change`, so D1 negative transfer is replicated; `C_trust`/`D_repeat_update` show median `0.000` gain vs `A_minimal` (ranges `-0.250..0.250`), and `E_early_context` shows median `+0.750` vs `A_minimal` (range `-0.250..1.000`) but median `0.000` vs `B_fresh` (range `-1.000..0.000`). What it does not show: no arm is accepted as self-limiting; the `change` fresh rate is saturated at `1.000` in all 30 world-seeds (stratum `ceiling` n=30), so architecture superiority cannot be claimed from a ceiling stratum; differences `< 0.2` are inconclusive. |
| 1 | Claim and limits: only this controlled `detour6` family, old I1 skill-A world, existing minimal resident and existing memory mechanisms, 128+64 fixed observations, 4 detour tasks and 8 skill-A assess tasks per world-seed on `val`; no `test`, no new algorithm, no general-intelligence or biological claim; all diagnostic/oracle conditions are marked copies/ceilings, not agents. |
| 2 | Shortcuts/leakage: agent arms see only `(item, op, result)` observations, planner state and task outcomes; no rules, level/phase/change label, hidden facts, reward-as-curiosity or diagnostic label; B/return streams are generated independently and all 60 rows match ordered SHA-256 across A/C/D/E and B_fresh and the 128+64 budget; `test` is refused by API and CLI. |
| 3 | Controls: `B_fresh` is the same minimal architecture given the identical B/return streams; `A_minimal` is the strong baseline; `C_trust`, `D_repeat_update`, `E_early_context` are existing mechanisms; `steady` is the no-change control for false switches/decays and retention; diagnostic copy ablations and `diag_ceiling` are marked privileged/oracle; hash/budget checks raise on mismatch. |
| 4 | Discriminating difficulty: `change` has a ceiling effect (`B_fresh` 120/120 = 1.000, stratum `ceiling` n=30; floor n=0, other n=0), so the baseline contrast `A_minimal` vs `B_fresh` is large (`-0.750` median) but mechanism-vs-fresh superiority is inconclusive on this saturated slice; `steady` has ceiling n=20 and other n=10 (fresh 202/240 = 0.842); no floor rows; `detour6` was frozen from `cal6` train (fresh 0.667) and the NT3 fresh control uses 128 observations (more than `cal6`'s 64), which explains the ceiling. |
| 5 | Fair comparison: same worlds, seeds, tasks, B/return observation order for matched-stream comparisons, action/tick/node budgets and components except the named existing memory mechanism; experiences, own/delivered, updates, predictions, replays, organism vs diagnostic CPU, state bytes/RSS and memory components are reported apart; CPU and RSS are shared-host/parallel and not citable. |
| 6 | Generalization: only new `val` world-seed instances of the frozen `detour6` family plus old held-out skill-A tasks/probes; no tuning on `val`, no `test`, not a new task-family generalization claim. |
| 7 | Outcomes/uncertainty: all 60 world-seed rows, per-seed medians/ranges, checkpoint curves 0/16/32/64/128, pooled descriptive Wilson intervals (world-correlated, not a significance test), failure/floor/ceiling strata and per-world-seed paired differences are reported; differences `< 0.2` are inconclusive and kept apart from uncertainty. |
| 8 | Lifelong/cost: one uninterrupted `Resident` per arm carries stages 1,2,5 then B and return A; all diagnostics are deep copies; self-directed acquisition is assessed separately on copies (e.g. `change` `E_early_context` self-final 0.625 vs matched 1.000); experiences/replays/updates/CPU/RSS/state/memory growth reported separately; no skills/SF added. |
| 9 | Next smallest test: D1 replicated but with a ceiling fresh rate and no arm passing D2+D3+D4; do not add a mechanism. Record a negative/inconclusive mechanism result and run the smallest harder calibrated control where `B_fresh` is not saturated (for example a harder cal6 level such as `detour7` with the same 128+64 protocol, or a lower B observation budget fixed before the run), plus a targeted old-conflict check; keep `test` unused. |

### Registered decisions after the run

- **D1 (negative transfer on change):** replicated; `A_minimal - B_fresh` median `-0.750` (range `-1.000..-0.500`) over 30 world-seeds, `<= -0.2`. Flagged: all `change` rows are `ceiling` (fresh = 1.0), so this is a saturated baseline contrast and not a mechanism comparison.
- **D2 (adaptation benefit):** `C_trust - A_minimal` median `0.000` (range `-0.250..0.250`) and `D_repeat_update - A_minimal` median `0.000` (range `-0.250..0.250`) are below `+0.2`: no benefit. `E_early_context - A_minimal` median `+0.750` (range `-0.250..1.000`) is `>= +0.2`, but `E_early_context - B_fresh` median `0.000` (range `-1.000..0.000`) and fresh is at the ceiling; no superiority over fresh is demonstrated.
- **D3 (retention constraint):** all three arms show retention loss on `change`: `C_trust` old-task loss at 128 B median `0.500` (probe unchanged loss `0.275`), `D_repeat_update` `0.500` (`0.275`), `E_early_context` `0.625` (`0.566`); at return medians are `0.250` for A/C/D/E (E range includes `1.0`). Thus `E_early_context` fails D3 despite its D2 gain; `C_trust`/`D_repeat_update` also fail D3 on the loss criterion.
- **D4 (memory growth and no-change control):** final state bytes for `E_early_context` are `44,285` vs baseline `25,724` (change seed 0; ~1.72x, under 2x), contexts 2-3 vs 1 and `log` 285-292 vs baseline 0 (log `> 64` absolute excess and `> 2x` baseline), so memory-growth constraint is violated by the log component; `C_trust` beliefs 262-275 vs baseline 0 (`> 64` excess, also a component-growth violation) and state bytes 29,960-30,555; `D_repeat_update` state bytes 41,274-42,133 (below 2x) with no log/beliefs/pending growth. On the `steady` no-change control, acquisition `false_changes` median is `0.0` for every arm and seed. `E_early_context` nevertheless shows false context changes on seed 2: acquisition `ctxchg`/conflict medians `1.0` (seed 0/1 `0.0`) and model `switches_b=1`, `switches_ret=1`. `C_trust` shows a false trust decay on the unchanged return of seed 2 (`decays_ret=1` median; `decays_b=0`; conflict median `0.5` on seed 2, `0.0` seeds 0/1). `C_trust`/`D_repeat_update` context switches are `0` in `steady`; these are recorded false-change/decay failures on the no-change control.
- **D5 (marked privileged diagnostics):** `diag_remove_old_conflicting - A_minimal` median `+0.750` (range `0.000..1.000`), `diag_zero_old_knowledge - A_minimal` median `+0.750` (range `0.500..1.000`), `diag_diagnostic_model - A_minimal` median `+0.750` (range `0.500..1.000`); `diag_ceiling` is `1.000` as marked expected ceiling. These are associations on marked privileged copies, never agent arms; non-ceiling `1.0` values (including `B_fresh`, `diag_zero_old_knowledge`) are saturation ceilings requiring a harder control.
- **D6 (what the result changes):** no arm in C/D/E passes D2 with D3 and D4 satisfied; record a negative/inconclusive mechanism result, do not add a mechanism, and keep the minimal default. Because the `change` fresh rate is saturated at `1.0` (and `cal6` val fresh was 0.467 at 64 observations vs NT3's 128), the next smallest discriminating test is a harder calibrated level/slice with fresh below the ceiling (pre-registered before running), not broad tuning; `test` stays unused.
