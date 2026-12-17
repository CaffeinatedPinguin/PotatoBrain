# RET1 retention of the existing I1 memory mechanism (`val`, not citable)

This is a new experiment document and manifest for the I1 continuation. It keeps the
existing protocols, thresholds, commands and results in [i1-protocol.md](i1-protocol.md),
[i1-continuation.md](i1-continuation.md), [i1-integration.md](i1-integration.md),
[i1-calibration.md](i1-calibration.md), [i1-transfer-diagnosis.md](i1-transfer-diagnosis.md)
and [i1-nt2.md](i1-nt2.md) unchanged. Only `val` is used; `test` is refused by the API and
the CLI. The new module `lab/i1_retention.py` is a reusable benchmark over existing builders
and stage-independent observation/measurement code; it adds no learner, forgetting, reset or
context mechanism, no new dependency, and changes no default experience-acquisition strategy.

## Question and relation to existing experiments

Question: how does the **existing** I1 memory mechanism of the default minimal resident
(`LatentModel`, a bounded latent-cause memory already used by `_i1e_resident("minimal")` in
`lab/i1_life.py`) retain and recover transition knowledge across the four scenarios
A->A (no-change control), A->B->A, A->B->C->A and repeated A<->B, compared with the existing
`TrackedContext` (`current`) strong control and the simple `ModelAgent` overwrite baseline?
It measures forgetting, experiences to recovery, interference on learning a new world and
relearning cost against a same-stream fresh individual, plus context-choice accuracy when
the arm has a context mechanism. The output is a reusable interface
(`lab.i1_retention.run(scenario, arm, checkpoints=...)` and `evaluate(...)`) for future NT3.

Existing work is complementary and not repeated as a new mechanism:
`lab/skill_latent_life.py` / `screening-latent-cause.md` screened latent-cause
recovery on one W1/W2/W3 stream; `lab/skill_retention.py` measured W3 forgetting/consolidation on
the skill world with replay; [i1-continuation.md](i1-continuation.md) and
[i1-integration.md](i1-integration.md) compare component ladders in stages 1-6;
[i1-transfer-diagnosis.md](i1-transfer-diagnosis.md) and [i1-nt2.md](i1-nt2.md) diagnose
stage-6 negative transfer on detour tasks. RET1 is qualitatively different because it is a
controlled, matched-stream benchmark of **retention/recovery across context orders** for the
current resident memory, with fresh twins, per-world-seed rows and a reusable interface; it
does not ask a new stage-6 question or add a memory variant. The minimal architecture remains
the default; full SF and experimental skills are not touched.

### Sources actually read (2026-12-17)

- Interference theory, [Wikipedia](https://en.wikipedia.org/wiki/Interference_theory):
  "Proactive interference is the interference of older memories with the retrieval of newer
  memories." and "Retroactive interference ... is the interference of newer memories with the
  retrieval of older memories."; the paired-associate A-B/A-C paradigm and spontaneous recovery
  are described there. This motivates the A->B->A ordering and measuring both old-on-new and
  new-on-old effects; no biological mechanism is claimed to be implemented.
- McClelland, McNaughton, O'Reilly (1995), abstract read via
  [NCBI E-utilities PMID 7624455](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=7624455&retmode=text&rettype=abstract):
  "The hippocampal system permits rapid learning of new items without disrupting this
  structure, and reinstatement of new memories interleaves them with others to integrate them
  into structured neocortical memory systems." This motivates comparing an experienced
  resident against a fresh individual on identical new-world observations; no biological
  claim is made.

## Selected mechanism, arms, scenarios and controls

One existing mechanism is measured: the default minimal I1e transition agent
(`I0Agent(LatentModel)` from `_i1e_resident("minimal")`; `LatentModel` is the existing
`LatentCauseAgent` adapter in `lab/skill_latent_life.py`). The existing `current` builder
(`I0Agent(TrackedContext)`) is our current strong control and `overwrite`
(`I0Agent(ModelAgent)`) is the simple memory baseline; the marked evaluation-only `ceiling`
(`I0Agent(TrueRules)`) is a privileged oracle ceiling only and is never an agent arm.

| Arm | Agent? | Diagnostic/oracle? | What it is |
|---|---|---|---|
| `minimal` | yes | no | default I1e minimal transition: `LatentModel` (existing latent-cause memory) |
| `current` | yes | no | existing `TrackedContext` (one model per context) strong control |
| `overwrite` | yes | no | existing `ModelAgent` last-result-wins baseline, no context selection |
| `ceiling` | no | yes (privileged oracle) | marked `TrueRules(env)` ceiling, evaluation only |

Scenarios (`lab/i1_retention.SCENARIOS`): `A_A` = A->A no-change control; `A_B_A`;
`A_B_C_A`; `A_B_repeat` = A->B->A->B->A->B. Worlds use existing generators:
A = `skill.world(split, world)`, B = `target_world(split, world, 2)` (2 changed rules),
C = `target_world(split, world, 4)` (4 changed rules). Every phase feeds 128 delivered
observations made from the same 32 practice pairs (`practice(split, world, 32)` repeated to
the phase length, deterministically shuffled per `(tag, occurrence)`); all arms in a
world-seed-scenario read the identical observation list (checked by ordered SHA-256, a mismatch
raises). There is no observation noise, no phase/context label, no hidden world state and no
oracle in any agent. Each phase has independent same-stream fresh twins (same arm, same
observations from zero), cached by stream hash. Probe pairs are 32 further practice pairs
disjoint from the base stream; frozen task success uses 4 depth-4 tasks per environment.
Checkpoints are 0/16/32/64/128 observations inside every phase.

Measured per world-seed: held-out pair prediction accuracy on A/B/C, frozen task success,
context-choice label (for `minimal`/`current`: the active context's accuracy on the observed
base pairs is compared across the scenario's environments; correct/wrong/ambiguous/unselected),
experiences, updates, predictions, replays, model memory/state bytes and CPU separately
(shared-host CPU is not citable). Derived metrics: forgetting of A after B/C (baseline A end
minus start of the return-A phase), recovery experiences to A pair accuracy >= 0.8 and to
baseline minus 0.2, A->B and A/B->C interference (experienced end minus same-stream fresh
end), relearning gain/saving against the fresh twin, and final task success. Fresh strata
use the minimal fresh twin on the A stream: task success 0 = `floor`, 1 = `ceiling`, else
`other`; all paired differences are reported per world-seed and by stratum. The registered
`val` sample is **8 worlds x seeds 0,1,2 = 24 world-seed lives** (larger than NT2's 5 worlds
x 3 seeds = 15), fixed before the run; there is no tuning on `test`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: tells whether the default minimal resident (LatentModel) keeps and recovers transition knowledge across A->A, A->B->A, A->B->C->A and repeated A<->B on identical streams, how it compares with `current` and `overwrite`, and whether a reusable NT3 benchmark separates them; one small `val` pilot decides whether to keep the current memory as default or target one specific retention/context question next. |
| 1 | Claim: only the controlled 8-bit skill world family with delivered 32-pair repeated streams (128 observations per phase, no noise), 4 arms, 8 worlds x 3 seeds x 4 scenarios; no `test`, no general intelligence, no claim that a latent-cause mechanism is necessary because the ceiling is an oracle and the other arms are controls. |
| 2 | Shortcuts/leakage: agents see only `(item, op, result)` transitions and task goals/rewards; no phase label, scenario name, env identity, fresh label or oracle reaches an agent; streams are identical across arms (ordered SHA-256 check raises on mismatch); fresh twins receive exactly the same observations as experienced phases; `ceiling` is marked oracle/privileged and excluded from `agents`; `test` refused by API and CLI. |
| 3 | Controls: same-stream fresh twins per phase/arm, `overwrite` simple no-context baseline, `current` existing strong contextual solution, A->A no-change control, marked `ceiling` oracle, base-pair accuracy for context choice and disjoint probe pairs for retention. |
| 4 | Discriminating difficulty: task success is all-or-nothing per world-seed and can floor/ceil; fresh strata (floor=0, ceiling=1, other) and per-world-seed paired differences/ranges are reported, with dropped recovery set to None and never silently treated as success. Differences < 0.2 are inconclusive; a saturated/floor stratum is inconclusive, not a negative architecture result. |
| 5 | Fair comparison: same worlds, seeds, base/probe pairs, observation order/hash, checkpoints, phase length, task sets, components, action/tick/node budgets for all arms; experiences (`lived`/`delivered`), updates, predictions, replays, model memory/state bytes and CPU reported separately; shared/parallel-host timings are marked non-citable. |
| 6 | Generalization: held-out probe pairs disjoint from the observed base pairs and held-out depth-4 tasks from the existing generator; seeds and worlds are new `val` slices; only `val`, no `test`, no tuning on val. |
| 7 | Outcomes/uncertainty: raw per-world-seed-scenario-arm rows and checkpoints in JSON, per-seed medians/ranges, strata counts and paired differences per world-seed/stratum; 8x3x4 is small, all-or-nothing per world, no CI claimed; failure to reach the 0.2 practical threshold is kept apart from statistical uncertainty. |
| 8 | Lifelong/cost: one uninterrupted transition agent per arm/world-seed-scenario carries all phases without resets; fresh twins are separate controls; only copies are used for frozen evaluation; replays are counted separately and the default experience acquisition is unchanged (delivered stream is the matched control). |
| 9 | Next smallest test: if minimal shows no forgetting/recovery gap and matches `current` within 0.2 while exceeding `overwrite`, keep the current memory and use this benchmark as the NT3 baseline; if it forgets >= 0.2 or recovers slower than the fresh twin or loses >= 0.2 to `current`, state one written retention/context question before changing anything; if fresh strata are mostly floor/ceiling, replace the task slice or calibration before any architecture comparison. |

## Registered criteria and decisions before the run

Criteria are fixed here before running and are not changed after seeing results:

- **D1 (forgetting on A)**: `forgetting_accuracy` / `forgetting_task` is baseline A end minus
  return-A start (or A accuracy after B/C); a drop >= 0.2 is shown forgetting on that
  world/stratum, a drop < 0.2 (including 0 or negative) is no measurable degradation and is
  inconclusive for a retention advantage.
- **D2 (recovery and relearning)**: recovery is the first checkpoint in the return-A phase
  with A probe accuracy >= 0.8 (`recovery_experiences`, `None` if never); `recovery_to_baseline`
  uses baseline minus 0.2; relearning is compared with the same-stream fresh twin
  (`relearning_gain_*`, `relearning_saving_experiences`). A saving of >= 16 observations or a
  gain >= 0.2 is a benefit; `< 0.2` is inconclusive/negative. If fresh already reaches 0.8
  within 16 observations the task is near-ceiling for relearning and is flagged.
- **D3 (context choice)**: for `minimal`/`current`, correct/wrong/ambiguous/unselected end
  choices are counted on the observed base pairs; if the active context is correct on >= 0.8
  of phase ends it is usable, if wrong on >= 0.2 of phase ends it is a context-selection
  concern; `overwrite` and `ceiling` report `null` (no context mechanism).
- **D4 (interference)**: B/C interference is experienced end accuracy/task minus same-stream
  fresh end; <= -0.2 is interference, >= +0.2 facilitation, in between inconclusive/neutral;
  A->B and A/B->C are reported separately.
- **D5 (A->B->C->A and repeated A<->B)**: the same D1-D4 rules apply to the first return after
  two intervening contexts and to every switch in `A_B_repeat`; a failure only in the longer
  order changes the next question to multi-context retention, not a new mechanism by itself.
- **D6 (what the result changes)**: if `minimal` shows forgetting >= 0.2 with recovery worse
  than `current` >= 0.2 or wrong context choice >= 0.2, the next step is one written
  retention/context-selection question before any code change; if `minimal` and `current` are
  within 0.2 and `minimal` beats `overwrite` by >= 0.2, keep the current memory and freeze
  RET1 as the NT3 benchmark without adding mechanisms; if `overwrite` matches `minimal` within
  0.2, latent context is not shown necessary here and NT3 needs a harder context family; if
  fresh strata are mostly floor/ceiling, no architecture ranking is claimed and the next
  smallest step is a calibrated task slice. Negative or inconclusive results are valid and
  stop broad tuning. `test` is never used; existing results, manifests and thresholds are
  untouched.

## Reusable benchmark interface

`lab.i1_retention.run(scenario, arm, world=0, seed=0, split="val", checkpoints=(0,16,32,64,128))`
returns one world-seed result with per-phase checkpoints (accuracy on every scenario
environment, task success, context choice, context counters), fresh twin curves, counters,
memory/state bytes and derived metrics. `lab.i1_retention.evaluate(...)` builds per-seed
summaries, fresh strata, paired differences per world-seed/stratum and a deterministic
`render_report`; the CLI refuses `test` and writes the JSON plus optional rendered markdown.

## Results on `val` (8 worlds x seeds 0,1,2 = 24 world-seed lives)

Run in `python:3.13.18-slim` on `val` with `--worlds 8 --seeds 0,1,2`
`--scenarios A_A,A_B_A,A_B_C_A,A_B_repeat`
`--arms minimal,current,overwrite,ceiling --checkpoints 0,16,32,64,128 --jobs 2`;
exact commit/dirty flag, command, settings and canonical report SHA-256 are in
[i1-retention-manifest.txt](../results/i1-retention-manifest.txt). Tables below are copied
from the deterministic `lab.i1_retention.render_report` output of that JSON (raw JSON is
git-ignored and not committed). `test` was never used. All 384 rows passed the ordered
observation-stream hash check across arms. Fresh strata by minimal fresh A task success:
**floor 8, other 16, ceiling 0** (world-seed list in the manifest).

### Per-seed summary (medians and min..max over 8 worlds)

The per-seed medians/ranges are the same for seeds 0, 1 and 2; per-seed raw rows are in the
JSON/manifest. `forget_a` = baseline A probe accuracy minus return-A start accuracy;
`forget_task` = baseline A task success minus return-A start task success; `rec_exp` =
first return-A checkpoint with A probe accuracy >= 0.8; `rec_base` = first return-A
checkpoint within 0.2 of baseline; `ret_end`/`ret_task` = return-A end probe/task;
`b_interf`/`c_interf` = experienced end minus same-stream fresh end on B/C; `relearn_gain` =
return-A end minus fresh A end; `ctx_end` = correct context choice share at phase ends;
counters are from the same run (experiences/updates/predictions/replays/state bytes).

| seed | scenario | arm | forget_a | forget_task | rec_exp | rec_base | ret_end | ret_task | b_interf | c_interf | relearn_gain | ctx_end | experiences | updates | predictions | replays | state_bytes | oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0/1/2 | A_A | minimal | - | - | - | - | - | - | - | - | - | 1.000 | 256 | 32 | 0 | 0 | 10644..10748 | no |
| 0/1/2 | A_A | current | - | - | - | - | - | - | - | - | - | 1.000 | 256 | 32 | 0 | 0 | 18647..19818 | no |
| 0/1/2 | A_A | overwrite | - | - | - | - | - | - | - | - | - | - | 256 | 32 | 0 | 0 | 10257..10361 | no |
| 0/1/2 | A_A | ceiling | - | - | - | - | - | - | - | - | - | - | 256 | 0 | 0 | 0 | 4406..4458 | yes |
| 0/1/2 | A_B_A | minimal | 0.047 (-0.094..0.219) | 0.000 (-0.250..0.250) | 0..64 | 0..16 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (-0.125..0.000) | - | 0.000 (0.000) | 1.000 | 384 | 64..65 | 0 | 0 | 16410..16661 | no |
| 0/1/2 | A_B_A | current | 0.047 (-0.094..0.156) | 0.000 (-0.250..0.250) | 0..64 | 0 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (0.000) | - | 0.000 (0.000) | 1.000 | 384 | 65 | 0 | 111..146 | 25789..27334 | no |
| 0/1/2 | A_B_A | overwrite | 0.047 (-0.094..0.156) | 0.000 (-0.250..0.250) | 0..64 | 0 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (0.000) | - | 0.000 (0.000) | - | 384 | 34..44 | 0 | 0 | 10257..10361 | no |
| 0/1/2 | A_B_A | ceiling | 0.000 (0.000) | 0.000 (0.000) | 0 | 0 | 1.000 (1.000) | 1.000 (1.000) | 0.000 (0.000) | - | 0.000 (0.000) | - | 384 | 0 | 0 | 0 | 4406..4458 | yes |
| 0/1/2 | A_B_C_A | minimal | 0.188 (0.000..0.375) | 0.250 (0.000..0.500) | 16..32 | 0..32 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (-0.125..0.000) | -0.094 (-0.156..0.000) | 0.000 (0.000) | 1.000 | 512 | 94..97 | 0 | 0 | 22324..22589 | no |
| 0/1/2 | A_B_C_A | current | 0.188 (-0.031..0.312) | 0.000 (-0.250..0.250) | 16 | 0..16 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | 1.000 | 512 | 97..98 | 0 | 120..257 | 33762..36524 | no |
| 0/1/2 | A_B_C_A | overwrite | 0.188 (-0.031..0.312) | 0.000 (-0.250..0.250) | 16..64 | 0..32 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | - | 512 | 44..62 | 0 | 0 | 10257..10361 | no |
| 0/1/2 | A_B_C_A | ceiling | 0.000 (0.000) | 0.000 (0.000) | 0 | 0 | 1.000 (1.000) | 1.000 (1.000) | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) | - | 512 | 0 | 0 | 0 | 4406..4458 | yes |
| 0/1/2 | A_B_repeat | minimal | 0.047 (-0.094..0.219) | 0.000 (-0.250..0.500) | 0..64 | 0..16 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (-0.125..0.000) | - | 0.000 (0.000) | 1.000 | 768 | 68 | 0 | 0 | 16539..16837 | no |
| 0/1/2 | A_B_repeat | current | 0.047 (-0.094..0.156) | 0.000 (-0.250..0.500) | 0..64 | 0 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (0.000) | - | 0.000 (0.000) | 1.000 | 768 | 120..127 | 0 | 263..322 | 36677..39316 | no |
| 0/1/2 | A_B_repeat | overwrite | 0.047 (-0.094..0.156) | 0.000 (-0.250..0.500) | 0..64 | 0 | 0.766 (0.625..0.875) | 0.250 (0.000..0.500) | 0.000 (0.000) | - | 0.000 (0.000) | - | 768 | 37..62 | 0 | 0 | 10257..10361 | no |
| 0/1/2 | A_B_repeat | ceiling | 0.000 (0.000) | 0.000 (0.000) | 0 | 0 | 1.000 (1.000) | 1.000 (1.000) | 0.000 (0.000) | - | 0.000 (0.000) | - | 768 | 0 | 0 | 0 | 4406..4458 | yes |

### Context, counters, memory and pairs

- Context end-choice counts per seed (8 worlds x phases): `minimal` and `current` are
  correct/0 wrong/0 ambiguous/0 unselected at every phase end in every scenario
  (16 A_A, 24 A_B_A, 32 A_B_C_A, 48 A_B_repeat); `overwrite` and `ceiling` have no context
  mechanism (`null`/0). Contexts/causes at the end: `minimal` 1 (A_A), 2 (A_B_A and
  A_B_repeat, 2 contexts/causes despite 6 phases in repeat: A and B causes are reused), 3
  (A_B_C_A); `current` same counts with model log 256/384/512/768 entries and replays
  111..146 / 120..257 / 263..322; `overwrite` 1 model, 0 replays; `ceiling` 0 learned
  pairs. State bytes are medians over worlds; `minimal` holds ~10.6-22.6 KB, `current`
  ~18.6-39.3 KB, `overwrite` ~10.3-10.4 KB, `ceiling` ~4.4 KB; pairs are 32 (A_A), 63-64
  (A_B_A), 92-96 (A_B_C_A), 64 (A_B_repeat) for `minimal`, 32/33-38/45-76/61-64 for
  `current`.
- CPU is shared-host/parallel (`--jobs 2`) and is **not citable**; the run JSON records
  `learn_cpu_us`/`eval_cpu_us`/`cpu_us` per row. Experiences are delivered
  `lived`=`delivered` (256/384/512/768 by scenario), `own`=0, `predictions` counts are
  separate from updates/replays/memory; no replays occur in `minimal` or `overwrite`.
- Paired differences per world-seed/stratum (`minimal_minus_current` and
  `minimal_minus_overwrite`, seed 0/1/2 identical medians): `forgetting_accuracy` median
  0.000 (range 0.000..0.125), `forgetting_task` 0.000 (-0.250..0.500 in repeat),
  `return_end_accuracy` 0.000 (0.000), `b_interf` 0.000 (-0.125..0.000), `c_interf`
  -0.094 (-0.156..0.000) for A_B_C_A, `relearning_gain` 0.000, final task median 0.000
  (one world 0.25 difference in repeat on seeds 0/2; unresolved small-sample). Recovery
  experiences differ from `current` by 0..48 observations on some A_B_A worlds, but match
  `overwrite` exactly (0 difference all worlds); `minimal_minus_ceiling` final task is
  -0.750 (-1.000..-0.500) as expected for the marked oracle. Strata: floor n=8 (3 worlds
  x seeds 0/1, 2 worlds x seed 2), other n=16, ceiling n=0; floor and other paired cells
  are in the manifest/JSON.

### Checkpoint curve example (world 0, seed 0, A_B_A; probe accuracy/task, choices)

`minimal` A: `0:0.00/0.00;16:0.72/0.00;32:0.81/0.25;64:0.88/0.50;128:0.88/0.50`;
B: `0:0.91/0.50;16:0.91/0.50;32:0.91/0.50;64:0.59/0.50;128:0.94/0.50`
(choices `wrong,wrong,wrong,correct,correct`; fresh B at 64 `0.94/0.50`); return A:
`0:0.91/0.25;16:0.91/0.25;32:0.88/0.50;64:0.88/0.50;128:0.88/0.50` (choices
`wrong,wrong,correct,correct,correct`). `current` B at 16/32/64 is `0.59/0.00`,
`0.72/0.00`, `0.94/0.25`, return A at 16 `0.88/0.50`; `overwrite` B at 64 `0.94/0.25`,
return A at 16 `0.91/0.25`. Thus the LatentModel has a visible late-switch dip on B at
checkpoint 64 on this world-seed, while end-of-phase metrics converge to the same values.

## What the run shows and does not show

- **On this matched delivered stream the three non-oracle arms are indistinguishable on
  the registered end-of-phase retention, interference and relearning metrics.** All
  medians/ranges for forgetting, recovery, return-A end accuracy/task, B/C interference
  and relearning gain are the same for `minimal`, `current` and `overwrite`; paired
  differences have median 0.000 and spread < 0.2 except isolated recovery-experience
  differences (0..48) and one 0.25 task difference on a single repeat world. This is a
  negative/inconclusive result, not a demonstrated advantage for latent-cause memory: the
  128-observation phases repeat all 32 base pairs four times, so by phase end all three
  memories relearn the current world's base pairs regardless of context mechanism.
- **Forgetting and recovery are small on the no-change/return orders; A->B->C->A shows the
  largest A loss.** `forgetting_accuracy` median 0.047 in A_B_A/A_B_repeat (range
  -0.094..0.219) and 0.188 (0.000..0.375) in A_B_C_A; `forgetting_task` median 0.250 in
  A_B_C_A and range includes 0.5; recovery to 0.8 is 16..32 observations in A_B_C_A and
  0..64 across worlds in A_B_A. Because the fresh twin reaches the same end accuracy on
  the same observations (`relearning_gain` 0.000), there is no relearning saving on this
  stream and the fresh task-success strata contain no ceiling (8 floor, 16 other).
- **Context selection is correct at phase ends for both contextual arms, with transient
  wrong/unselected choices early in a phase** (for example A_B_A world0 seed0 minimal A
  choices `unselected,wrong,wrong,correct,correct` and B `wrong,wrong,wrong,correct,correct`).
  `overwrite` has no context mechanism and reports null; the marked `ceiling` solves
  1.000 on every task and has 0 learned pairs, as expected for the privileged oracle.
- **Costs differ while measured behavior does not.** `minimal` uses 0 replays and ~10.6-22.6
  KB state; `current` keeps a growing log (111..322 replays, ~18.6-39.3 KB) and more updates;
  `overwrite` is smallest/last-writer with 0 replays; all have the same delivered
  experiences, predictions are 0 in these transition-only streams, and shared-host CPU is
  not citable. This does not show that latent-cause memory is unnecessary in general: the
  benchmark is a clean repeated-pair stream where overwrite is sufficient; the B-at-64
  curve example is the only visible mechanism difference and it is not an end-of-phase
  retained advantage.
- **Limits.** 8 worlds x 3 seeds x 4 scenarios, all-or-nothing 4-task scores, no ceiling
  fresh stratum, one deterministic stream family without noise; the runner used a dirty
  worktree (no commit was allowed in this round) and `--jobs 2` shared-host CPU is not
  citable; `test` was never used and remains refused. No mechanism was added, no existing
  result/threshold was changed.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: on the clean delivered repeated-pair stream, the default `minimal` LatentModel and the `current`/`overwrite` controls have identical end-of-phase forgetting/recovery/interference/relearning medians (differences median 0, <0.2) with correct phase-end context choices for both contextual arms; only late-switch curves and memory/replay/cost counters differ, so no retention advantage is demonstrated and the current mechanism is kept as default without adding mechanisms. Scope is this controlled `val` stream family; no `test`, no general-intelligence claim. |
| 2-3 | Leakage/controls: agents saw only delivered transition observations and task rewards; all 384 rows passed identical stream hash checks across arms; fresh twins got the exact same observations from zero; `overwrite` and `current` are simple/strong controls; `ceiling` is marked oracle/privileged and excluded from agents; `test` refused by API and CLI; mechanism tests execute real A->B->A streams, context switching/return, fresh curves, strata/paired summaries and CLI refusal. |
| 4-5 | Difficulty/fairness: fresh strata floor 8, other 16, ceiling 0; task success 0.25-0.5 median and floor worlds make all-or-nothing comparisons inconclusive, flagged as such; same worlds/seeds/streams/checkpoints/tasks/budgets; experiences, updates, predictions, replays, CPU and memory separate; differences <0.2 inconclusive; shared-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out probe pairs disjoint from the 32 base pairs and held-out depth-4 tasks; per-world-seed rows and per-seed medians/ranges, no CI claimed; one uninterrupted agent per life/scenario, fresh twins separate, no resets; replay/log counters show the cost difference. |
| 9 | Next smallest test: keep the current memory and freeze RET1 as the NT3 reusable benchmark; do not add a mechanism on this negative result. The smallest discriminating follow-up is a harder context stream (e.g. fewer repeats/earlier checkpoint weighting or noisy/overlapping contexts and a non-floor fresh slice) with the same interface and registered criteria, only after a written question; `test` stays unused. |
