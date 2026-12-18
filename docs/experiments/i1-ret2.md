# RET2 contextual memory vs overwrite under a limited relearning budget (`val`, not citable)

New experiment document and manifest for the I1 continuation. It keeps existing protocols,
thresholds, commands and results in [i1-retention.md](i1-retention.md),
[i1-protocol.md](i1-protocol.md), [i1-continuation.md](i1-continuation.md),
[i1-integration.md](i1-integration.md), [i1-calibration.md](i1-calibration.md),
[i1-transfer-diagnosis.md](i1-transfer-diagnosis.md), [i1-nt2.md](i1-nt2.md) and
[i1-calibration-partial.md](i1-calibration-partial.md) unchanged. Only `val` is used; `test` is
refused by the API and the CLI. RET2 reuses the existing RET1 benchmark
(`lab/i1_retention.py`), builders, matched streams, fresh twins, strata, task sets and
counters; it adds no learner, forgetting, reset or context mechanism, no new dependency,
and changes no default experience-acquisition strategy. The only change to
`lab/i1_retention.py` is a backward-compatible extension: each checkpoint records
`probe_by_op` (probe accuracy per operation) and `observed_ops` (operations observed so far
in that phase). `lab/i1_ret2.py` is a thin analysis/runner (new checkpoints, return metrics,
unseen vs re-observed rule split, AUC, wrong-context-choice counts, paired summaries and
report renderer).

## Question and relation to existing experiments

Question: at a **limited relearning budget** on the RET1 benchmark, does the existing
contextual memory (the default minimal `LatentModel` and the existing `TrackedContext`
strong control) beat the simple `overwrite` baseline on recovery of a previously learned
world A after an intervening world (A->B->A, A->B->C->A and repeated A<->B)? RET2 measures,
per return phase and world-seed:

- recovery speed from checkpoints `0/1/2/4/8/16/32/64/128` new observations (first
  checkpoint with A probe accuracy >= 0.8 and first within 0.2 of baseline),
- the learning-curve area (AUC) over checkpoints (`early_auc` over 0..16 observations,
  the limited-budget endpoint, and `learning_auc` over 0..128),
- retention of A rules **not yet re-observed since the return** separately from rules
  **already re-observed** in the return phase (an A rule is one operation; at each
  checkpoint the 32 A probe pairs are split by whether that operation appeared in the
  return-phase observations up to that checkpoint; checkpoint 0 has all 8 rules unseen),
- wrong context switches/choices (`context_choice` at return checkpoints and switch
  counters for contextual arms) and interference (A forgetting after the intervening
  world and intervening-world experienced-minus-fresh end accuracy/task).

Relation to existing work: `lab/i1_retention.py` and
[i1-retention.md](i1-retention.md) ran the coarse RET1 pilot (checkpoints
0/16/32/64/128) and found the three non-oracle arms indistinguishable at phase ends on
the repeated 32-pair stream (a negative/inconclusive result; the 128-observation phases
relearn all pairs regardless of context mechanism). RET2 is a qualitatively new question:
whether fine-grained, limited-budget recovery and retention of not-yet-re-observed rules
separate contextual memory from overwrite before the stream saturates. Existing memory
screens are not repeated as new mechanisms: `lab/skill_belief.py` /
[screening-w1-context.md](screening-w1-context.md) tested W1 context after a change;
`lab/skill_latent.py` and `lab/skill_latent_life.py` /
[screening-latent-cause.md](screening-latent-cause.md) tested bounded latent-cause
recovery; [i1-continuation.md](i1-continuation.md),
[i1-integration.md](i1-integration.md), [i1-transfer-diagnosis.md](i1-transfer-diagnosis.md),
[i1-nt2.md](i1-nt2.md) and [i1-calibration-partial.md](i1-calibration-partial.md) compare
component ladders/stages and task families. RET2 adds no mechanism and asks only whether
the existing contextual memory shows an advantage over overwrite under the registered
limited-budget endpoints.

### Sources actually read (2026-12-17)

- Interference theory, [Wikipedia](https://en.wikipedia.org/wiki/Interference_theory):
  "Proactive interference is the interference of older memories with the retrieval of
  newer memories." and "Retroactive interference ... is the interference of newer
  memories with the retrieval of older memories."; the paired-associate A-B/A-C
  paradigm and spontaneous recovery are described (Briggs 1954: after learning A-C,
  recall of A-B decreases, and later A-B spontaneously recovers). This motivates
  A->B->A/A->B->C->A, separating newer-on-older forgetting from older-on-newer
  interference, and measuring wrong context choices. No biological mechanism is claimed.
- Forgetting curve, [Wikipedia](https://en.wikipedia.org/wiki/Forgetting_curve):
  "Savings is defined as the relative amount of time saved on the second learning trial
  as a result of having had the first. A savings of 100% would indicate that all items
  were still known from the first trial." This motivates the return-A learning curve,
  AUC and comparing recovery/relearning against a same-stream fresh twin.
- Gershman, Blei, Niv (2010), "Context, learning, and extinction", abstract read via
  [NCBI E-utilities PMID 20063968](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=20063968&retmode=text&rettype=abstract):
  "online Bayesian inference within a model that assumes an unbounded number of latent
  causes can characterize a diverse set of behavioral results from such manipulations"
  and context dependence is absent "in younger animals, or if hippocampal lesions are
  made prior to training"; the authors "suggest an explanation in terms of a restricted
  capacity to infer new causes." This motivates measuring the existing bounded
  latent-cause memory (`minimal`) against the existing tracked-context control and
  overwrite; no biological or unbounded-capacity claim is made.

## Selected mechanism, arms, scenarios and controls

One existing mechanism is measured, with no new learner or memory variant: the default
minimal I1e transition agent (`I0Agent(LatentModel)` from `_i1e_resident("minimal")`;
`LatentModel` is the existing `LatentCauseAgent` adapter in `lab/skill_latent_life.py`).
The existing `current` builder (`I0Agent(TrackedContext)`) is our current strong control,
`overwrite` (`I0Agent(ModelAgent)`) is the simple last-result-wins baseline, and the
marked evaluation-only `ceiling` (`I0Agent(TrueRules)`) is a privileged oracle ceiling
only and is never an agent arm. RET1's builders and environment/stream/measurement code
are reused unchanged.

| Arm | Agent? | Diagnostic/oracle? | What it is |
|---|---|---|---|
| `minimal` | yes | no | default I1e minimal transition: `LatentModel` (existing latent-cause memory) |
| `current` | yes | no | existing `TrackedContext` (one model per context) strong control |
| `overwrite` | yes | no | existing `ModelAgent` last-result-wins baseline, no context selection |
| `ceiling` | no | yes (privileged oracle) | marked `TrueRules(env)` ceiling, evaluation only |

Scenarios (`lab/i1_ret2.SCENARIOS`, reusing `lab/i1_retention.SCENARIOS`): `A_B_A` =
A->B->A, `A_B_C_A` = A->B->C->A, `A_B_repeat` = A->B->A->B->A->B (two return-A phases).
Worlds use existing generators: A = `skill.world(split, world)`, B =
`target_world(split, world, 2)` (2 changed rules), C = `target_world(split, world, 4)`
(4 changed rules). Every phase feeds 128 delivered observations made from the same 32
practice pairs (`practice(split, world, 32)` repeated to phase length, deterministically
shuffled per `(tag, occurrence)`); all arms in a world-seed-scenario read the identical
observation list (checked by ordered SHA-256, a mismatch raises). There is no
observation noise, no phase/context label, no hidden world state and no oracle in any
agent. Each phase has independent same-stream fresh twins (same arm, same observations
from zero), cached by stream hash. Probe pairs are 32 further practice pairs disjoint
from the base stream; frozen task success uses 4 depth-4 tasks per environment.
Checkpoints are `0/1/2/4/8/16/32/64/128` observations inside every phase. The registered
`val` pilot sample is **8 worlds x seeds 0,1,2 = 24 world-seed lives**, the same size as
RET1, fixed before the run; no tuning on `test`.

Measured per world-seed and return phase: return-A probe accuracy/task at every
checkpoint, unseen-rule and re-observed-rule probe accuracy at every checkpoint (mean
over probe operations not yet / already seen in the return-phase observations so far),
context-choice label (`minimal`/`current`: correct/wrong/ambiguous/unselected; `overwrite`
and `ceiling` report `null`), recovery experiences to >= 0.8 and to baseline minus 0.2,
early learning AUC (0..16) and full learning AUC (0..128), forgetting, intervening-world
experienced-minus-fresh interference (accuracy and task), fresh twin recovery and end,
relearning gain, experiences/updates/predictions/replays/CPU separately (shared-host CPU
is not citable) and model memory/state bytes. Fresh strata use the minimal fresh twin on
the A stream: task success 0 = `floor`, 1 = `ceiling`, else `other`; all paired
differences are reported per world-seed and by stratum.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: RET1 at coarse checkpoints found all non-oracle arms indistinguishable at phase ends because 128 repeated observations saturate relearning. RET2 asks whether the existing contextual memory (`minimal`/`current`) beats simple `overwrite` at the **limited relearning budget** where retained A rules matter (checkpoint 0 without re-observation, first 1/2/4/8 observations, AUC 0..16, and A rules not yet re-observed since return). One small val pilot decides whether the current memory shows a practical advantage here or whether the RET1 conclusion extends to limited budgets; compute is 24 world-seed lives x 3 scenarios x 4 arms and reuses RET1 code, so it is worth the run. |
| 1 | Claim: only the controlled 8-bit skill world family with delivered 32-pair repeated streams (128 observations per phase, no noise), 4 arms, 8 worlds x 3 seeds x 3 scenarios; no `test`, no general intelligence, and no claim that latent-cause/context memory is necessary in general because the ceiling is an oracle and the arms are existing controls. |
| 2 | Shortcuts/leakage: agents see only `(item, op, result)` transitions and task goals/rewards; no phase label, scenario name, environment identity, rule-id label, fresh label or oracle reaches an agent. Streams are identical across arms (ordered SHA-256 check raises on mismatch); fresh twins receive exactly the same observations as experienced phases; the unseen/re-observed split is an evaluator-side diagnostic keyed on the operation only; `ceiling` is marked oracle/privileged and excluded from `agents`; `test` refused by API and CLI. |
| 3 | Controls: same-stream fresh twins per phase/arm, `overwrite` simple no-context baseline, `current` existing strong contextual solution, the RET1 no-change A_A control (already registered in RET1, not rerun here), marked `ceiling` oracle, base-pair accuracy for context choice and disjoint probe pairs for retention; paired differences per world-seed and fresh stratum. |
| 4 | Discriminating difficulty: task success is all-or-nothing per world-seed and can floor/ceil; fresh strata (floor=0, ceiling=1, other) and per-world-seed paired differences/ranges are reported. Probe accuracy at checkpoint 0/1/2/4/8 is non-saturated by construction; if paired differences are < 0.2 (or strata are mostly floor/ceiling) the result is inconclusive, not a negative architecture result. Differences < 0.2 are inconclusive. |
| 5 | Fair comparison: same worlds, seeds, base/probe pairs, observation order/hash, checkpoints, phase length, task sets, components, action/tick/node budgets for all arms; experiences (`lived`/`delivered`), updates, predictions, replays, model memory/state bytes and CPU reported separately; shared/parallel-host timings are marked non-citable. |
| 6 | Generalization: held-out probe pairs disjoint from the observed base pairs and held-out depth-4 tasks from the existing generator; seeds and worlds are `val` slices; only `val`, no `test`, no tuning on `val`. |
| 7 | Outcomes and uncertainty: raw per-world-seed-scenario-arm return curves/checkpoints in JSON, per-seed medians/ranges, strata counts and paired differences per world-seed/stratum; 8x3x3 is small, all-or-nothing per world, no CI claimed; failure to reach the 0.2 practical threshold is kept apart from statistical uncertainty (ranges per world-seed and stratum). |
| 8 | Lifelong/cost: one uninterrupted transition agent per arm/world-seed-scenario carries all phases without resets; fresh twins are separate controls; only copies are used for frozen evaluation; replays are counted separately and the default experience acquisition is unchanged (delivered stream is the matched control). |
| 9 | Next smallest test: if contextual arms beat overwrite by >= 0.2 on return-start/unseen-rule accuracy or early AUC consistently across strata, keep the default minimal memory and record the advantage on this benchmark; if overwrite matches within 0.2 or all fresh strata are floor/ceiling, no advantage is shown under the limited budget and the next step is either stop broad tuning or one written harder/noisy context question (not a new mechanism by itself); if `minimal` loses to `current` >= 0.2 or wrong context choices >= 0.2, state one written context-selection question before changing code. |

## Registered criteria and decisions before the run

Criteria are fixed here before running and are not changed after seeing results:

- **D1 (retention without re-observation)**: `return_start_accuracy` / `return_start_task`
  is A probe accuracy / frozen task success at the return-A checkpoint 0 (all 8 A rules
  are unseen since the return at that point; also reported separately as
  `unseen_accuracy_0`). Contextual arm advantage over `overwrite` requires a paired
  world-seed difference >= 0.2; <= -0.2 is a disadvantage; |difference| < 0.2 is
  inconclusive.
- **D2 (limited-budget recovery and AUC)**: primary limited-budget endpoint is
  `early_auc` (trapezoidal area under return-A A-probe accuracy over checkpoints 0..16
  divided by 16); `learning_auc` (0..128 divided by 128) and `recovery_experiences`
  (first checkpoint with A probe accuracy >= 0.8, `None` if never) are reported too.
  A paired difference >= 0.2 in `early_auc` (or `learning_auc`) is an advantage; < 0.2
  is inconclusive. A recovery-experience saving >= 4 observations is a practical speed
  benefit; smaller differences are inconclusive. If the same-stream fresh twin already
  reaches 0.8 within 8 observations the task is flagged near-ceiling for relearning.
- **D3 (unseen vs re-observed A rules)**: at each return checkpoint the 32 A probe pairs
  are split by whether their operation appeared in return-A observations up to that
  checkpoint. `unseen_accuracy_4` (rules not yet re-observed after 4 new observations)
  vs `seen_accuracy_4` (rules already re-observed by then) and the other reported
  checkpoints (0/1/2/8) are compared per world-seed and stratum. A contextual advantage
  requires a paired difference >= 0.2 on the unseen-rule accuracy while the seen-rule
  accuracy is reported separately; |difference| < 0.2 on unseen rules is inconclusive
  and does not show a retention advantage of contextual memory.
- **D4 (wrong context switches/choices)**: for `minimal`/`current` all non-null
  checkpoint context choices in a return phase are counted as
  correct/wrong/ambiguous/unselected; `wrong_context_share` = wrong / non-null
  checkpoints and `switches_delta` is the measured context-switch counter change inside
  the return phase. A wrong share >= 0.2 is a context-selection concern; a correct share
  >= 0.8 is usable; `overwrite`/`ceiling` report `null` (no context mechanism).
- **D5 (interference)**: A forgetting is baseline A end minus return-A start (probe and
  task); intervening-world interference is the previous B/C phase's experienced end
  minus its same-stream fresh end (accuracy and task). <= -0.2 is interference,
  >= +0.2 facilitation, in between neutral/inconclusive; repeated returns are reported
  separately by return index.
- **D6 (what the result changes)**: if a contextual arm shows a >= 0.2 world-seed
  advantage in D1/D2/D3 that is consistent across strata (not a floor/ceiling artifact)
  and `current` also beats `overwrite`, then contextual memory is shown useful under
  this limited relearning budget and the default minimal architecture is kept without
  adding mechanisms; if `overwrite` matches contextual arms within 0.2 (or only
  floor/ceiling strata exist), no advantage is shown here and the next step is to stop
  broad tuning or write one harder/noisy context question; if `minimal` loses to
  `current` by >= 0.2 or wrong context share >= 0.2, state one written
  context-selection question before changing code; if `overwrite` matches all arms
  within 0.2, latent/context memory is not shown necessary on this benchmark and NT3
  needs a harder context family. Negative or inconclusive results are valid and stop
  broad tuning. `test` is never used; existing results, manifests and thresholds are
  untouched.

## Results on `val` (8 worlds x seeds 0,1,2 = 24 world-seed lives)

Run in `python:3.13.18-slim` on `val` with `--worlds 8 --seeds 0,1,2`
`--scenarios A_B_A,A_B_C_A,A_B_repeat`
`--arms minimal,current,overwrite,ceiling --checkpoints 0,1,2,4,8,16,32,64,128
--jobs 2`; exact commit/dirty flag, command, settings, canonical report SHA-256
(`65403f2f892b7a82f9669581679bb2b562644065483ab154159b3c9ad0446213`) and per-world raw
rows are in [i1-ret2-manifest.txt](../results/i1-ret2-manifest.txt). Tables below are from
the deterministic `lab.i1_ret2.render_report` output of that JSON (raw JSON is git-ignored
and not committed). `test` was never used. All 288 rows (384 return rows; `A_B_repeat` has
two returns) passed the ordered observation-stream hash check across arms. Fresh strata by
minimal fresh A task success: **floor 8, other 16, ceiling 0** (same world-seed strata as
RET1). Shared-host CPU was measured with `--jobs 2` under shared load and is **not citable**.

### Per-seed summary (medians and min..max over 8 worlds)

Historical r1 table below showed seed-0 rows only and wrongly said the metric columns
were identical for seeds 0, 1 and 2; per-seed `start_task` and counter ranges vary and
the corrected all-seed table and paired `return_start_task` analysis are in the r2
addendum at the end. `ret` is the return index inside the scenario. `start` = return-A
checkpoint 0 (all 8 A rules unseen since return) probe accuracy / frozen task;
`rec` = first checkpoint with A probe accuracy >= 0.8; `rec_base` = first within 0.2 of
baseline; `early_auc`/`auc` = AUC over 0..16 / 0..128; `u4`/`s4` = A-rule probe accuracy
at checkpoint 4 on operations not yet / already re-observed since return; `wrong` =
wrong context-choice share over non-null return checkpoints; `interf` = intervening-world
experienced-minus-fresh end accuracy; `end` = return-A end probe accuracy / task.

| scenario | ret | arm | start | start_task | rec | rec_base | early_auc | auc | u4 | s4 | wrong | forget | interf | end | end_task |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_B_A | 0 | minimal | 0.719 (0.531..0.906) | 0.250 | 0..64 | 0..16 | 0.719 | 0.741 | 0.725 | 0.667 | 0.667 | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_A | 0 | current | 0.750 (0.531..0.906) | 0.250 | 0..64 | 0 | 0.730 | 0.761 | 0.775 | 0.583 | 0.444 | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_A | 0 | overwrite | 0.750 (0.531..0.906) | 0.250 | 0..64 | 0 | 0.723 | 0.750 | 0.775 | 0.583 | - | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_A | 0 | ceiling | 1.000 (1.000) | 1.000 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | - | 0.000 | 0.000 | 1.000 (1.000) | 1.000 |
| A_B_C_A | 0 | minimal | 0.547 (0.469..0.719) | 0.000 | 16..32 | 0..32 | 0.617 | 0.749 | 0.608 | 0.531 | 0.667 | 0.188 | -0.094 | 0.766 (0.625..0.875) | 0.250 |
| A_B_C_A | 0 | current | 0.578 (0.469..0.719) | 0.250 | 1..8 | 0..8 | 0.741 | 0.763 | 0.750 | 0.719 | 0.222 | 0.188 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_C_A | 0 | overwrite | 0.578 (0.469..0.719) | 0.250 | 16..64 | 0..32 | 0.647 | 0.719 | 0.658 | 0.604 | - | 0.188 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_C_A | 0 | ceiling | 1.000 (1.000) | 1.000 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 | - | 0.000 | 0.000 | 1.000 (1.000) | 1.000 |
| A_B_repeat | 0 | minimal | 0.719 (0.531..0.906) | 0.250 | 0..64 | 0..16 | 0.719 | 0.741 | 0.725 | 0.667 | 0.667 | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_repeat | 0 | current | 0.750 (0.531..0.906) | 0.250 | 0..64 | 0 | 0.730 | 0.761 | 0.775 | 0.583 | 0.444 | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_repeat | 0 | overwrite | 0.750 (0.531..0.906) | 0.250 | 0..64 | 0 | 0.723 | 0.750 | 0.775 | 0.583 | - | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_repeat | 1 | minimal | 0.750 (0.531..0.906) | 0.250 | 0..64 | 0 | 0.738 | 0.757 | 0.708 | 0.750 | 0.611 | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_repeat | 1 | current | 0.750 (0.531..0.906) | 0.250 | 0..64 | 0 | 0.736 | 0.763 | 0.708 | 0.750 | 0.444 | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |
| A_B_repeat | 1 | overwrite | 0.750 (0.531..0.906) | 0.250 | 0..64 | 0 | 0.740 | 0.753 | 0.708 | 0.750 | - | 0.047 | 0.000 | 0.766 (0.625..0.875) | 0.250 |

`ceiling` is `1.000`/`0`/`0`/`1.000` in every row (marked oracle, not an agent).

### Unseen vs re-observed A rules and paired differences

Per-seed unseen/re-observed medians at checkpoints 0/1/2/4/8 (seed-0 rows shown; all
three seeds are in the manifest r1 table and r2 render):

| scenario | ret | arm | u0 | u1 | u2 | u4 | u8 | s1 | s2 | s4 | s8 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_B_A | 0 | minimal | 0.719 | 0.714 | 0.732 | 0.725 | 0.844 | 0.625 | 0.688 | 0.667 | 0.656 |
| A_B_A | 0 | current | 0.750 | 0.714 | 0.750 | 0.775 | 0.823 | 0.625 | 0.688 | 0.583 | 0.704 |
| A_B_A | 0 | overwrite | 0.750 | 0.714 | 0.750 | 0.775 | 0.844 | 0.625 | 0.688 | 0.583 | 0.662 |
| A_B_C_A | 0 | minimal | 0.547 | 0.571 | 0.595 | 0.608 | 0.656 | 0.500 | 0.500 | 0.531 | 0.542 |
| A_B_C_A | 0 | current | 0.578 | 0.696 | 0.646 | 0.750 | 0.823 | 0.500 | 0.625 | 0.719 | 0.750 |
| A_B_C_A | 0 | overwrite | 0.578 | 0.625 | 0.616 | 0.658 | 0.750 | 0.625 | 0.500 | 0.604 | 0.617 |
| A_B_repeat | 0 | same as A_B_A | | | | | | | | | |
| A_B_repeat | 1 | minimal | 0.750 | 0.714 | 0.708 | 0.708 | 0.708 | 0.875 | 0.688 | 0.750 | 0.750 |
| A_B_repeat | 1 | current | 0.750 | 0.714 | 0.708 | 0.708 | 0.750 | 0.875 | 0.688 | 0.750 | 0.750 |
| A_B_repeat | 1 | overwrite | 0.750 | 0.714 | 0.708 | 0.708 | 0.708 | 0.875 | 0.688 | 0.750 | 0.750 |

Paired world-seed differences (median over 8 worlds; `all` and fresh strata floor/other;
differences < 0.2 inconclusive):

| scenario | ret | pair | start | early_auc | auc | u4 | s4 | wrong | forget | interf |
|---|---|---|---|---|---|---|---|---|---|---|
| A_B_A | 0 | minimal_minus_overwrite | 0.000 (-0.125..0.000) | 0.000 | -0.004 | 0.000 | 0.000 | - | 0.000 | 0.000 |
| A_B_A | 0 | current_minus_overwrite | 0.000 (0.000) | 0.002 | 0.000 | 0.000 | 0.000 | - | 0.000 | 0.000 |
| A_B_A | 0 | minimal_minus_current | 0.000 (-0.125..0.000) | 0.000 | 0.000 | 0.000 | 0.000 | 0.222 | 0.000 | 0.000 |
| A_B_C_A | 0 | minimal_minus_overwrite | -0.016 (-0.094..0.000) | -0.021 | 0.005 | 0.000 | 0.000 | - | 0.016 | -0.094 |
| A_B_C_A | 0 | current_minus_overwrite | 0.000 (0.000) | 0.118 | 0.030 | 0.050 | 0.167 | - | 0.000 | 0.000 |
| A_B_C_A | 0 | minimal_minus_current | -0.016 (-0.094..0.000) | -0.117 | -0.021 | -0.125 | -0.042 | 0.389 | 0.016 | -0.094 |
| A_B_repeat | 0 | same as A_B_A | | | | | | | | |
| A_B_repeat | 1 | minimal_minus_overwrite | 0.000 (0.000) | 0.000 | 0.000 | 0.000 | 0.000 | - | 0.000 | 0.000 |
| A_B_repeat | 1 | current_minus_overwrite | 0.000 (0.000) | 0.004 | 0.004 | 0.000 | 0.000 | - | 0.000 | 0.000 |
| A_B_repeat | 1 | minimal_minus_current | 0.000 (0.000) | 0.000 | 0.000 | 0.000 | 0.000 | 0.111 | 0.000 | 0.000 |

In `A_B_C_A`, `current_minus_overwrite` `early_auc` is +0.118 (floor +0.028, other +0.168;
individual-world range -0.007..+0.219); `u4` is +0.050 (floor 0.000, other +0.200) and
`s4` +0.167 (floor 0.000, other +0.250). The `minimal_minus_ceiling` paired `early_auc` is
-0.281 in `A_B_A`/`A_B_repeat` ret 0, -0.383 in `A_B_C_A`, `end` -0.234, `end_task`
-0.750, as expected for the marked oracle.

### Counters, memory and costs (separate from behaviour)

`experiences`/`delivered` are 384 (`A_B_A`), 512 (`A_B_C_A`), 768 (`A_B_repeat`), `own` 0,
`predictions` 0 for all arms. Updates are minimal 64..97, current 65..127, overwrite
34..62, ceiling 0; replays are minimal/overwrite/ceiling 0 and current 111..146
(`A_B_A`), 120..257 (`A_B_C_A`), 263..322 (`A_B_repeat`). State bytes are medians
min..max over worlds: minimal 16410..16661 / 22324..22589 / 16539..16837, current
25789..27356 / 33762..36524 / 36677..39316, overwrite 10257..10361, ceiling 4406..4458.
Memory: minimal holds 2/3/2 contexts/causes (A_B_A/A_B_C_A/A_B_repeat), 63..64 / 92..96 /
64 pairs and log 0; current 2/3/2 contexts with log 384/512/768 and pairs 33..38 / 45..76 /
61..64; overwrite 1 context, 32 pairs/log 0; ceiling 0 learned pairs. Shared-host CPU is
in the JSON (`cpu_us` roughly 0.35-2.2e6 us per row under load) and is not citable.

## What the run shows and does not show

- **The default minimal latent-cause memory does not beat overwrite at the limited
  budget.** Its return-A checkpoint-0 accuracy, unseen-rule accuracy at checkpoint 4,
  `early_auc` and `learning_auc` differences vs `overwrite` are all within 0.2 in every
  scenario (median differences 0.000 to -0.021; `A_B_C_A` early AUC -0.021, unseen4
  0.000), and end-of-return accuracy/task also match (both 0.766 / 0.250). This extends
  RET1's negative/inconclusive result to the fine 0..16 checkpoints and the unseen vs
  re-observed rule split; it does not show a retention advantage for the current default
  memory.
- **The strong `current` TrackedContext control shows only a sub-threshold early-AUC
  signal in A->B->C->A.** Against overwrite its `A_B_C_A` early-AUC median difference is
  +0.118 (other stratum +0.168, floor +0.028; world range -0.007..+0.219), unseen4
  +0.050 (other +0.200, floor 0.000), s4 +0.167; this is below the registered 0.2
  practical threshold in the overall sample and not consistent across strata, so it is
  inconclusive, not a demonstrated advantage. Recovery to >=0.8 in `A_B_C_A` is faster for
  current (1..8) than minimal/overwrite (16..32 / 16..64), but return-0 accuracy is
  identical within 0.031 and all arms converge to the same end.
- **Wrong context choices are a registered concern.** Contextual arms choose the wrong
  context at many return checkpoints (including checkpoint 0 and early fine points):
  minimal wrong share median 0.667 in `A_B_A`/`A_B_C_A`, 0.667/0.611 in repeat returns;
  current 0.444 / 0.222 / 0.444 / 0.444 (overwrite has no context mechanism). Both >= 0.2,
  and `minimal_minus_current` wrong share is +0.222 (`A_B_A`) and +0.389 (`A_B_C_A`),
  the latter >= 0.2. Final phase-end choices were correct in RET1, so this is a
  switch-timing/selection concern at early return checkpoints, not a claim that phase-end
  context selection fails.
- **Interference/forgetting are at most sub-threshold or trend-negative for minimal.**
  `A_B_C_A` A forgetting median is 0.188 (range 0..0.375) for all non-oracle arms; the
  intervening C experienced-minus-fresh accuracy is -0.094 median (world range
  -0.156..0.000) for minimal vs 0.000 for current/overwrite (< 0.2 magnitude, so
  inconclusive; a trend against minimal). `A_B_A` forgetting median is 0.047. The marked
  `ceiling` solves 1.000 everywhere with 0 learned pairs, and fresh strata have no
  ceiling row (8 floor / 16 other), so task success is saturated/all-or-nothing and gives
  no architecture ranking.
- **Costs:** contextual tracking keeps replays/log and larger state (current replay log
  111..322, up to ~39 KB; minimal ~16-23 KB and 0 replays; overwrite ~10 KB), while
  measured behaviour at phase ends does not separate them. Shared-host CPU is not
  citable. Limits: 8 worlds x 3 seeds x 3 scenarios, no noise, repeated-pair stream,
  all-or-nothing 4-task suites, dirty worktree (worker did not commit), `test` unused.

## Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | New knowledge: at 0/1/2/4/8/16/32/64/128 checkpoints the default `minimal` LatentModel does not exceed `overwrite` by 0.2 on return-start retention, learning AUC, unseen-rule accuracy or interference; `current` shows a sub-threshold early-AUC signal in A->B->C->A (+0.118 median, other stratum +0.168, range -0.007..+0.219); contextual arms have wrong-context-choice shares >= 0.2 (minimal worse than current by +0.389 in A_B_C_A). Claim is limited to this controlled 8-bit repeated-pair `val` family; no `test`, no general-intelligence or mechanism-necessity claim. |
| 2-3 | Leakage/controls: agents saw only delivered transitions and task rewards; all 288 rows (384 returns) passed identical ordered-stream hash checks; fresh twins received the exact same observations from zero; `overwrite` simple baseline, `current` strong contextual control, marked `ceiling` oracle excluded from agents (1.000 everywhere), A_B_A/A_B_C_A/A_B_repeat and fresh strata reported; `test` refused by API and CLI; tests execute real streams/curves/AUC/unseen split/wrong choices and refusal. |
| 4-5 | Difficulty/fairness: fresh strata floor 8 / other 16 / ceiling 0; end task success 0.25 median and all-or-nothing, so task ranking is inconclusive; fine early checkpoints are non-saturated; same worlds/seeds/streams/checkpoints/tasks/budgets; experiences, updates, predictions, replays, memory and CPU reported separately; differences < 0.2 kept inconclusive; shared-host CPU not citable. |
| 6-8 | Generalization/uncertainty/lifelong: held-out probe pairs disjoint from base pairs and held-out depth-4 tasks; per-world-seed raw rows with per-seed medians/ranges and strata; no CI claimed; one uninterrupted agent per life/scenario, fresh twins separate, no resets; replay/log/counter costs show the current-context memory cost. |
| 9 | Next smallest test: record one written context-selection/switch-timing question at early return checkpoints (why both contextual arms choose wrong context at checkpoint 0..early fine points, and why `minimal` differs from `current` by +0.389 wrong share in A_B_C_A) before changing code; do not add a mechanism and stop broad tuning on this benchmark. If a calibrated harder/noisy context family is tried, keep the same registered interface and criteria; `test` stays unused. |

## r2 addendum: all-seed reporting and paired `return_start_task`

Review #188 found that the seed-0 r1 table hid per-seed variation and that registered D1's
`return_start_task` was missing from `PAIRED_METRICS`/paired tables. Only the analysis
was extended: `return_start_task` is now in `PAIRED_METRICS` and the rendered paired
table. The touched `val` rerun used the same registered command/settings, commit
`036fe73ede46490808f490367e06426ce9a8660d`, dirty `yes` (worker did not commit),
`python:3.13.18-slim`; new canonical report SHA-256 is
`4ae39fb1e1c8b026f0530036988211ec79b0046e45540d5962ceb13721ed388f`. All r1 results above
remain historical; no agent, stream, scenario, checkpoint or threshold changed, and the
all-seed render and paired table are appended to
[i1-ret2-manifest.txt](../results/i1-ret2-manifest.txt).

Corrected per-seed `start_task` (return-A checkpoint 0 frozen task success median over 8
worlds), seeds 0 / 1 / 2: `A_B_A` minimal `.250/.250/.250`, current
`.250/.125/.125`, overwrite `.250/.125/.125`; `A_B_C_A` minimal `0/0/0`, current
`.250/.250/.250`, overwrite `.250/.250/.250`; `A_B_repeat` return 0 same as `A_B_A`;
return 1 minimal `.250/.125/.250`, current `.250/.125/.125`, overwrite `.250/.125/.125`;
`ceiling` is `1.000` for every seed. Per-seed counter ranges also vary (e.g. `state_bytes`
for `A_B_A` minimal seed 0 `16410..16533`, seed 1 `16538..16661`, seed 2 `16530..16653`;
CPU ranges vary too and remain non-citable). Other summary metric medians/ranges are
unchanged across seeds in this rerun; full per-seed rows are in the manifest addendum.

Paired `return_start_task` (median, min..max over worlds, seed 0 / 1 / 2):

| scenario | ret | pair | stratum | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|---|
| A_B_A | 0 | minimal_minus_overwrite | all | 0.000 (0.000) | 0.000 (0.000..0.250) | 0.000 (0.000..0.250) |
| A_B_A | 0 | minimal_minus_overwrite | floor | 0.000 (0.000) | 0.000 (0.000) | 0.125 (0.000..0.250) |
| A_B_A | 0 | current_minus_overwrite | all | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) |
| A_B_A | 0 | minimal_minus_current | all | 0.000 (0.000) | 0.000 (0.000..0.250) | 0.000 (0.000..0.250) |
| A_B_C_A | 0 | minimal_minus_overwrite | all | -0.125 (-0.250..0.000) | 0.000 (-0.250..0.000) | -0.125 (-0.250..0.000) |
| A_B_C_A | 0 | minimal_minus_overwrite | floor | 0.000 (-0.250..0.000) | 0.000 (-0.250..0.000) | -0.125 (-0.250..0.000) |
| A_B_C_A | 0 | minimal_minus_overwrite | other | -0.250 (-0.250..0.000) | 0.000 (-0.250..0.000) | -0.125 (-0.250..0.000) |
| A_B_C_A | 0 | current_minus_overwrite | all/floor/other | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) |
| A_B_C_A | 0 | minimal_minus_current | all | -0.125 (-0.250..0.000) | 0.000 (-0.250..0.000) | -0.125 (-0.250..0.000) |
| A_B_repeat | 0 | same as A_B_A | all | 0.000 (0.000) | 0.000 (0.000..0.250) | 0.000 (0.000..0.250) |
| A_B_repeat | 1 | minimal_minus_overwrite | all | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000..0.250) |
| A_B_repeat | 1 | current_minus_overwrite | all | 0.000 (0.000) | 0.000 (0.000) | 0.000 (0.000) |

`minimal_minus_ceiling` `return_start_task` is `-0.750` (`-1.000..-0.500`) in `A_B_A`
and `-1.000` (`-1.000..-0.750`) in `A_B_C_A` (marked oracle ceiling), with the
all-strata cells in the manifest addendum.

D1 re-evaluation with the now-paired task-start metric: accuracy start remains within
0.2 for all arms, while `current_minus_overwrite` task-start is exactly `0.000`; `minimal`
shows no positive task-start advantage, and in `A_B_C_A` `minimal_minus_overwrite` and
`minimal_minus_current` are negative (seed-0 other-stratum median `-0.250`, world range
`-0.250..0.000`). Because task success is all-or-nothing per world (0/0.25/0.5/1, floor
strata have zero task success) these task differences are sparse and inconclusive under
the registered 0.2 rule; they do not change the negative D1 result (contextual memory was
not shown advantageous), and the registered D1/D2/D6 criteria remain unchanged.
