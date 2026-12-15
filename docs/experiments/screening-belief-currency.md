# Belief-currency screening: confidence and selective decay of stale beliefs

`val` screening, not citable. Results on 2026-12-15 are below; command and seed are in the
[manifest](../results/skill/belief-currency-val-manifest.txt); raw JSON stays in git-ignored
`lab/runs/`.

## Design

`lab.skill_belief` is a small pilot on the S0 8-bit skill world, one resident stream without resets
or phase labels. Each world has two phases over the same 32 practice pairs: A (learning, 128
experiences: 4 visits per pair) and a test phase of 128 experiences (4 visits per pair), with
independent observation noise `e = 0.2` (a no-op result with that probability; the same mechanism as
W2). Two scenarios share the stream generator and differ only in the test-world rules:

- `steady`: A -> A; measures false decays and retention while the rules stay current.
- `change`: A -> B with `changed = 2` (partial contradiction; 2 of 8 rules replaced by
  `target_world`, same pairs); measures detection lag, adoption of changed pairs and retention of
  the unchanged pairs.

Each phase's full experience order is a seeded permutation of the repeated practice list (not a
cyclic fixed gap), so visit gaps vary and the age-penalty branch is exercised rather than aligned to a
fixed 32-tick period; a unit test on a stream shows `stale_age = 1` versus `10**9` changes decays.
`BeliefAgent` keeps per-pair `(value, confidence, last_support_tick)` and sees only
`(item, operation, result)`. A new pair starts at confidence 2 (cap 4); a matching result raises it
and refreshes support; a contradiction subtracts 1, or 2 when the belief was unsupported for more
than `stale_age = 64` ticks; only at confidence zero is the old belief decayed and replaced. This is
the local update and selective decay under test: noise should not remove a still-current belief,
while repeated or stale contradictions should. The pilot isolates confidence/capacity plus age
decay together; it does not separately sweep their two constants.

Controls: `overwrite` (existing `ModelAgent`, last result wins), `context` (existing W1
`ContextAgent`, tracked only for switch/replay counts), `evidence` (existing W2 `MajorityAgent`
evidence counts; the spec's `lab/skill_evidence.py` is absent on this tree, so the available
evidence-count baseline is used and this substitution is recorded), `window` (existing W2
`WindowAgent`: majority plus a three-equal-results change window, reporting resets) and `ceiling`
(`IdealAgent`, true rules, marked oracle, evaluation only). No agent receives a phase, changed rule
list, noise value or rule; the evaluator uses true rules only to score probes. All variants and
seeds receive the same observations per world and scenario.

The default and manifest run uses one model seed (`0`): `observe`/`predict` do not use the agent RNG,
so repeated `--seeds` values duplicate rows apart from CPU timings; the seed column stays in rows and
`--seeds` remains accepted for interface compatibility. The 30 `val` worlds are the source of
variation.

Metrics per world-seed row: `experiences`, belief/result `updates`, context `replays`, `false_decays`
(prediction was true before an observation and not true after it, during the test phase),
`detection_lag` (mean 0-based test-phase experience count elapsed when an affected pair first
predicts B truth: all affected pairs are checked at B start, with `0` if already correct, and after
every B experience; never detected charged `phase_b`, so the ceiling reports `0.0`), `detected`,
`retention` (accuracy on unaffected base pairs at the end), `adoption` (accuracy on affected base
pairs at the end), `prediction` (all base pairs), window `resets`, CPU per observation, and memory
entries (contexts, observations, rules, log, beliefs). Differences below 0.2 are inconclusive; the
ceiling is a correctness control, not a competitor.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: whether confidence from local contradictions plus age/use decay beats overwrite, context, evidence counts and a change window on current-belief retention and detection in a noisy, partial-change stream. Worth one small `val` pilot (two scenarios, 30 worlds, one model seed) in `python:3.13.18-slim`. |
| 1 | Supports only bounded claims about these variants on this 32-pair, k=2-change, e=0.2 stream; not a mechanism ranking, general intelligence, `test`, or a publication result (the issue's snapshot publications were not used or cited here). |
| 2 | Agents see `(item, operation, result)` only; no phase, noise, changed list, rule or seed-derived event is passed. Starts are practice pairs; true rules are only in the evaluator and marked ceiling. Noise and change act identically across variants/seeds; probes are seen pairs (a stated shortcut limit: unseen-item generalization is not tested). |
| 3 | Controls: existing `overwrite` (same model class), existing `context`, `evidence` evidence counts, `window` W2 majority + three-equal-results change window, and marked `ceiling` (true rules). `belief` differs from overwrite only by confidence/decay; no random floor is needed because all verbs are deterministic given the shared stream. |
| 4 | Difficulty: partial contradiction (2/8 rules), e=0.2 noise and only 4 visits per pair in the test phase keep the stream below the old I0-R exact-change ceiling: overwrite should pay false decays, cumulative evidence counts stall, context should fail on noise; these are expectations to measure, not results. If the ceiling is 1.000 on retention it is only a control; a floor on adoption or noise-free trivial cell would be reported as inconclusive. |
| 5 | Fair comparison: same worlds, stream, pairs, phases, noise, probes, seed, observation order and evaluation; no tuning per variant. Costs reported apart: experiences, updates, context replays, belief decays/rejections, window resets, CPU mean/max per observation, memory entries. The ceiling is marked and uses true rules, not counted as a learner. |
| 6 | Held out: 30 `val` worlds; new worlds are held out, not task families or unseen pairs. Model seed is fixed at 0 because learning/prediction are deterministic without the RNG; passing extra seeds only duplicates rows. No `test`; CLI refuses `test`. |
| 7 | Outcomes: per world-seed-agent rows in the JSON (retention, adoption, prediction, false decays, detection lag, detected, updates, replays, decays, window resets, CPU, memory) plus per-scenario/agent medians; `null` for empty groups; no timeouts (fixed phases). The single model seed is inactive by design; world variation and per-row failures are reported, not model-seed uncertainty. |
| 8 | Lifelong relevance: one continuous stream with no episode resets, no phase label and no oracle; the mechanism is a candidate household belief-currency component. Cost is one belief entry per seen pair (<= probes), O(1) update per observation, plus model memory; context replays are counted separately. It is not a resident architecture or a full cost model. |
| 9 | Next smallest discriminating test: after this pilot, an unseen-item probe and a slower/sparser partial-change schedule at the same noise, or an `e` sweep (0, 0.2, 0.4) only if retention/adoption are not saturated; do not extend to `test` without a registered experiment. |

## Results on `val`

Run 2026-12-15, `python:3.13.18-slim` (Python 3.13.18), 2.8 s wall on a machine running other jobs
(not citable timing); command and fields in the
[manifest](../results/skill/belief-currency-val-manifest.txt); per-world rows in git-ignored
`lab/runs/belief-currency-val.json`. Medians of 30 worlds, one model seed (0); differences below
0.2 are inconclusive.

Steady (`A -> A`, 32 unaffected pairs):

| agent | prediction = retention | false decays | updates | replays | CPU us mean/max | contexts/obs/log | decays/rejected/resets |
|---|---|---|---|---|---|---|
| overwrite | .906 | 10.0 | 51.0 | 0 | 4.42/9.72 | 1/32/0 | 0/0/0 |
| context | .672 | 7.0 | 110.0 | 457.0 | 13.75/292.85 | 7/105/256 | 0/0/0 |
| evidence | 1.000 | 1.0 | 32.5 | 0 | 8.84/17.90 | 1/32/0 | 0/0/0 |
| window | 1.000 | 1.0 | 32.5 | 0 | 10.76/17.85 | 1/32/0 | 0/0/0 |
| belief | 1.000 | 0.0 | 26.0 | 0 | 5.28/9.84 | 1/32/0 | 6.0/22.5/0 |
| ceiling | 1.000 | 0.0 | 0.0 | 0 | 1.47/3.24 | 0/0/0 | 0/0/0 |

Change (`A -> B`, 2 changed rules; affected pairs vary by world):

| agent | adoption | retention | prediction | false decays | detected | detection lag | updates | replays | CPU us mean/max | contexts/obs/log | decays/rejected/resets |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overwrite | 1.000 | .925 | .922 | 9.5 | 4.0 | 25.30 | 57.0 | 0 | 4.47/9.53 | 1/32/0 | 0/0/0 |
| context | .667 | .608 | .625 | 6.0 | 4.0 | 8.38 | 116.5 | 418.5 | 13.33/267.71 | 7.5/115/256 | 0/0/0 |
| evidence | .667 | 1.000 | .938 | 1.0 | 2.0 | 91.87 | 35.5 | 0 | 8.93/17.14 | 1/32/0 | 0/0/0 |
| window | .817 | .967 | .969 | 1.0 | 3.0 | 75.24 | 35.0 | 0 | 10.90/16.81 | 1/32/0 | 0/0/2.0 |
| belief | .817 | .967 | .938 | 1.0 | 3.0 | 74.83 | 26.5 | 0 | 5.39/9.51 | 1/32/0 | 8.0/29.5/0 |
| ceiling | 1.000 | 1.000 | 1.000 | 0.0 | 4.0 | 0.00 | 0.0 | 0 | 1.50/3.13 | 0/0/0 | 0/0/0 |

`belief` also holds 32 belief entries; every non-ceiling learner holds 32 exact pairs. `detected` is
the median count over affected pairs (which vary across worlds; missing detections are charged
`phase_b = 128` in the lag). CPU values are process-time timer means/maxima on a loaded machine, not
citable timings.

**Short prose.** In `steady`, evidence, window, belief and ceiling all reach prediction/retention
1.000, so the scenario is saturated for those four and cannot rank the three learners; overwrite
(.906, difference .094 < 0.2) is not separated by accuracy but makes 10 false decays against 0-1 for
evidence/window/belief/ceiling, while context makes 7. Context is clearly worse: .672 is more than 0.2
below all four and .234 below overwrite,
with 7 contexts, 457 replays and the largest CPU maxima. In `change`, overwrite has the highest
adoption (1.000, lag 25.30; only context detects earlier, 8.38, with adoption .667) and pays 9.5
false decays; context is worst on retention .608 /
prediction .625 (more than 0.2 below every other learner) and costs 418.5 replays and 7.5 contexts.
Evidence keeps retention 1.000 but detects only a median 2 affected pairs (lag 91.87), while window
and belief tie closely: adoption .817, retention .967, lag 74.83-75.24, false decays 1, with belief
using fewer updates (26.5 vs 35.0), no replays/resets and lower mean CPU (5.39 vs 10.90 us). Against
window, belief does not show an accuracy or detection win (all scored gaps < 0.2); against evidence
and overwrite the scored rate gaps are also below 0.2, with differences in costs, detection lag, the number
detected (evidence 2.0, overwrite 4.0 vs belief 3.0) and (for overwrite) false decays. Against
context belief's retention and prediction gaps exceed 0.2 and its CPU/replays are lower, but context
detects earlier (lag 8.38 vs 74.83, median detected 4.0 vs 3.0) and pays .608 retention vs .967
(.625 prediction vs .938); belief wins accuracy/cost only (adoption gap .150 < 0.2 is inconclusive).
The result is therefore a tradeoff and a tie with the simple W2 window, not a demonstrated win for
the confidence/decay mechanism.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The recorded run shows the pilot is near ceiling for the main rates: steady saturates evidence/window/belief/ceiling at 1.000, and in change most scored gaps among learners are below 0.2. It supports only bounded statements about this 32-pair, k=2-change, e=0.2 `val` stream; not a mechanism ranking, architecture decision, `test` or publication claim. |
| 2-3 | Observation-only boundary holds: agents see `(item, operation, result)`, no phase/noise/rule/change label; ceiling is marked and scores 1.000/0.000 false decays/0.000 lag (correctness control, not competitor). Controls include existing overwrite, W1 context, W2 evidence and W2 window; window already matches belief, so belief is not shown to add over that simple change-window control. Probes are seen practice pairs and model seed 0 is inactive (RNG unused), both limits. |
| 4-5 | Difficulty is too low (task is near ceiling), not a floor: ceiling is 1.000 in both scenarios, four agents saturate steady, and change rates cluster with overwrite adoption 1.000 and window/belief .817 within <0.2; context is clearly below the top group on retention and prediction, while evidence also trails overwrite on adoption (.667 vs 1.000). Same stream, pairs, phases, noise, order, probes and seed; no per-variant tuning. Costs are separate: belief 32 entries/26.5 updates/5.39 us mean vs window 35.0/10.90 and context up to 457 replays/7.5 contexts/256 log (steady 457 replays/7 contexts/256 log; change 418.5 replays/7.5 contexts/256 log); CPU timing is not citable. |
| 6-7 | Only 30 `val` worlds and seen-pair probes are held out; no unseen-item probe, task family or `test`. Rows are per world-seed-agent in the JSON, with medians above; there is one inactive model seed, no bootstrap interval, no timeouts, and differences <0.2 remain inconclusive rather than failures or wins. |
| 8-9 | No episode resets and no oracle: belief adds one O(1) confidence entry per seen pair and remains cheap in updates/CPU, comparable to overwrite but not free (8 decays/29.5 rejected median in change). Plainly, the belief mechanism ties `window`, is inconclusive on rates against `evidence` and `overwrite` (versus overwrite it lowers false decays 9.5 to 1 but detects ~50 experiences later; versus evidence it matches accuracy/false decays while detecting more pairs, 3 vs 2, with fewer updates/CPU), and versus current `context` wins accuracy/cost only (retention .967 vs .608, prediction .938 vs .625) while context detects earlier (lag 8.38 vs 74.83, median detected 4.0 vs 3.0); it does not demonstrate a new capability. The pilot is inconclusive for ranking; the smallest next discriminating test is an unseen-item probe plus a harder sparse/lower-signal partial-change schedule or an `e`/sparsity sweep with the same controls and worlds, to push the steady and change rates below the 1.0 ceiling; do not run `test` without a registered experiment. |

## Belief-currency 2 (p20b): confidence/age ablation, unseen items, rare contradictions and return

This is a new `val` screening section; the pilot above and its manifest are unchanged. Note: inference about
hidden causes from the literature (#20) remains to be tested and is **not** part of this task.

`lab.skill_belief --suite currency2` keeps the pilot's learner set (`overwrite`, `context`, `evidence`,
`window`, marked `ceiling`) and adds four ablations of `BeliefAgent` on the same streams:

- `belief_both`: original mechanism (confidence start 2 / cap 4 / confirmations, contradiction penalty 1,
  plus 1 when unsupported for more than `stale_age = 64` ticks).
- `belief_conf` (confidence only): age penalty disabled; contradiction always subtracts 1.
- `belief_age` (age only): no confidence counting; a fresh contradiction is rejected and a contradiction
  after more than `stale_age` ticks since the last match replaces the belief.
- `belief_none` (neither): a contradiction always replaces the belief (plain last-result-wins; expected
  to equal `overwrite`, a mechanism check).

Four scenarios use the same `practice` pairs, item/operation stream generator and noise mechanism, all
with 32 pairs and 128 experiences per phase:

- `steady_hard`: A -> A at noise 0.4 (harder than the pilot's 0.2 to avoid the steady ceiling).
- `rare`: A -> B (`changed = 2`) at noise 0.2, where the B phase observes each affected pair only once
  (instead of the uniform 4 visits per pair), so contradictory observations are ~4x rarer.
- `rare_noisy`: the same rare B schedule at noise 0.4.
- `return`: A -> B -> A (`changed = 2`, noise 0.35); after return, `return_lag` is the 0-based A2
  experience count until an affected pair predicts A truth (checked at A2 start, never -> `phase_a`).
  A fresh agent of the same kind, fed only the same A2 observations, is the from-scratch reference
  (`scratch_lag`, separate experiences/updates/CPU/memory; no phase signal and no oracle in either).

Every row also scores `unseen` prediction accuracy on probes built from a seeded sample
(`derive_seed("skill-belief2-unseen", split, index, count)`) of four practice items absent from every
base pair of the learning phase, paired with all 8 operations; if no unseen practice item remains the
probe list is empty (no fallback outside the practice pool). Unseen items are never observed as
experiences. Agents see only `(item, operation, result)`, never a phase, noise, changed list, rule or
unseen flag. Costs (experiences, updates, fresh scratch updates, CPU mean/max, memory entries) and
per-world-seed rows are reported apart; differences below 0.2 are inconclusive. The `ceiling` is a
marked true-rule oracle, not a learner. `currency2` takes noise per scenario; a non-default `--noise`
is rejected.

### Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: whether confidence counting and age penalty each contribute on the same streams, whether the belief transfers to unseen items, how it degrades under rarer/noisier contradictions, and whether returned rules recover faster than a fresh learner. Worth one small `val` run (30 worlds, one inactive model seed, `python:3.13.18-slim`); the pilot already saturated steady, so `steady_hard` raises noise and rare schedules lower contradiction frequency. |
| 1 | Supports only bounded statements about these ablations/controls on these 32-pair streams at the stated noise/schedule and on seen-pair/unseen-item probes; not an architecture decision, general intelligence, `test` or publication claim. |
| 2 | Observation-only boundary: agents receive `(item, operation, result)` only, no phase/noise/changed/rule/unseen label. Unseen probes are evaluation-only and their items never appear in any phase. The scratch reference gets only A2 observations and no phase signal. Ceiling is marked oracle; no learning shortcut. |
| 3 | Strong simple controls: existing `overwrite` (last result wins), `context` (W1 multiple contexts), `evidence` (W2 majority counts), `window` (W2 three-result change window), plus `belief_none` expected to match `overwrite`; marked `ceiling`. No random floor needed because all agents are deterministic given the stream. |
| 4 | Difficulty: pilot steady was saturated for evidence/window/belief; `steady_hard` uses noise 0.4, `rare`/`rare_noisy` observe affected pairs once per B phase (noisy one-shot contradictions can also miss), and `return` compares against a fresh scratch lane. Ceiling 1.000 is a correctness control; if all learners still saturate a cell, that cell is inconclusive rather than a win. |
| 5 | Fair comparison: same worlds, base pairs, phase lengths, observations, probes, seed and evaluation for every variant; no per-variant tuning. Costs reported separately: experiences, updates, replays, decays/rejections, CPU mean/max per observation, memory entries, and separate fresh-reference scratch cost. |
| 6 | Held out: 30 `val` worlds and a seeded sample of unseen practice-half items absent from training pairs; not task families or `test`. Model seed 0 is inactive (RNG unused in observe/predict); extra seeds duplicate rows. CLI refuses `test`. |
| 7 | Outcomes: per world-seed-agent rows in JSON (prediction, retention, adoption, unseen, false decays, detection lag/detected, return lag/returned, scratch lag/returned, updates/replays/decays/rejections/resets, CPU, memory) and medians per scenario/agent; `null` for empty groups; no timeouts (fixed phases). Differences < 0.2 are inconclusive. |
| 8 | Lifelong relevance: one continuous stream per resident-agent without episode resets or phase labels; B->A return and unseen-item probes test surviving knowledge without an oracle change signal. Cost is one belief entry per seen pair plus the shared feature model; scratch lane reports the fresh-learning cost separately. Not a resident architecture or full cost model. |
| 9 | Next experiment: only after this run, the smallest discriminating test is the ablation cell(s) showing a >= 0.2 gap; do not extend to `test` or widen the sweep without a registered protocol. |

### Results on `val` (p20b)

Run 2026-12-15 in `python:3.13.18-slim` (Python 3.13.18), 30 worlds, model seed 0 (inactive by design),
32 pairs, 128 experiences per phase; command and settings in the
[manifest](../results/skill/belief-currency2-val-manifest.txt); per world-seed-agent rows in the JSON
report produced by that command (output `lab/runs/belief-currency2-val.json`, git-ignored). CPU timings
come from a shared machine and are **not citable**. Medians; differences below 0.2 are inconclusive.
`memory` is contexts/observations/log (+ beliefs); belief variants hold 32 beliefs and all non-ceiling
learners hold 32 exact pairs (context holds 114-132.5 observations across 7-8 contexts and 256-384 log
entries). `belief_none` matches `overwrite` on every scored field (prediction, retention, adoption, unseen,
detection/return lags, false_decays) in every scenario; its mechanism counters (decays/rejected) differ.
`false_decays` in this v2 counter is collected during the B phase only, so `steady_hard` (A -> A) has
`false_decays = null` in the JSON and `--` here (not a measured zero); the pilot's steady column remains
the only false-decay reading for A -> A. `unseen` probes use the seeded four-item sample described above
(not the lexicographically first items).

`steady_hard` (A -> A, noise 0.4; not at the pilot's steady ceiling):

| agent | prediction = retention | unseen | updates | replays | decays/rejected | CPU us mean/max | memory ctx/obs/log/beliefs |
|---|---|---|---|---|---|---|---|
| overwrite | .781 | .641 | 72.0 | 0 | 0/0 | 6.56/14.86 | 1/32/0/- |
| context | .672 | .547 | 118.0 | 627 | 0/0 | 23.31/468.94 | 7/114/256/- |
| evidence | .844 | .609 | 46.5 | 0 | 0/0 | 11.16/25.56 | 1/32/0/- |
| window | .844 | .625 | 46.0 | 0 | 0/0 (resets 1) | 13.41/25.57 | 1/32/0/- |
| belief_both | .875 | .625 | 29.0 | 0 | 11.5/39.5 | 7.73/15.92 | 1/32/0/32 |
| belief_conf | .859 | .656 | 24.5 | 0 | 8.5/42.0 | 7.52/14.21 | 1/32/0/32 |
| belief_age | .781 | .578 | 26.0 | 0 | 9.0/43.5 | 7.32/14.27 | 1/32/0/32 |
| belief_none | .781 | .641 | 72.0 | 0 | 56.0/0 | 7.39/13.86 | 1/32/0/32 |
| ceiling | 1.000 | 1.000 | 0.0 | 0 | 0/0 | 1.49/3.84 | 0/0/0/- |

`rare` (A -> B, noise 0.2, affected pairs seen once in B):

| agent | adoption | retention | prediction | unseen | false decays | detected/lag | updates | decays/rejected | CPU mean/max |
|---|---|---|---|---|---|---|---|---|---|
| overwrite | 1.000 | .893 | .906 | .672 | 9.0 | 4.0/63.0 | 53.0 | 0/0 | 6.82/16.26 |
| context | .367 | .778 | .719 | .594 | 7.0 | 4.0/21.5 | 115.0 | 0/0 | 18.64/510.81 |
| evidence | .000 | 1.000 | .875 | .719 | 1.5 | 0.0/128.0 | 31.5 | 0/0 | 11.39/26.53 |
| window | .000 | 1.000 | .875 | .719 | 1.5 | 0.0/128.0 | 31.5 | 0/0 | 13.63/25.94 |
| belief_both | .000 | 1.000 | .875 | .719 | 0.0 | 0.0/128.0 | 24.5 | 5.5/25.5 | 7.92/15.88 |
| belief_conf | .000 | 1.000 | .875 | .734 | 0.0 | 0.0/128.0 | 23.0 | 4.0/26.5 | 7.71/15.02 |
| belief_age | .667 | .962 | .906 | .688 | 1.0 | 2.5/92.8 | 26.5 | 8.0/26.0 | 7.51/14.85 |
| belief_none | 1.000 | .893 | .906 | .672 | 9.0 | 4.0/63.0 | 53.0 | 35.0/0 | 7.54/14.86 |
| ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 4.0/0.0 | 0.0 | 0/0 | 1.54/3.83 |

`rare_noisy` (same rare B schedule, noise 0.4):

| agent | adoption | retention | prediction | unseen | false decays | detected/lag | updates | decays/rejected | CPU mean/max |
|---|---|---|---|---|---|---|---|---|---|
| overwrite | .750 | .815 | .797 | .609 | 15.0 | 3.0/66.3 | 77.5 | 0/0 | 6.79/14.92 |
| context | .333 | .673 | .625 | .469 | 10.0 | 4.0/23.1 | 119.0 | 0/0 | 22.03/434.63 |
| evidence | .200 | .846 | .766 | .563 | 6.0 | 1.0/106.2 | 50.5 | 0/0 | 11.34/25.45 |
| window | .200 | .849 | .766 | .594 | 5.5 | 1.0/106.2 | 50.0 | 0/0 (resets 1) | 13.58/26.73 |
| belief_both | .225 | .849 | .781 | .625 | 2.5 | 1.0/105.7 | 28.0 | 11.0/42.5 | 7.93/15.12 |
| belief_conf | .200 | .854 | .781 | .594 | 2.0 | 1.0/113.0 | 27.0 | 9.0/45.0 | 7.73/14.08 |
| belief_age | .633 | .837 | .813 | .625 | 2.0 | 2.5/85.1 | 28.0 | 10.0/44.5 | 7.50/14.41 |
| belief_none | .750 | .815 | .797 | .609 | 15.0 | 3.0/66.3 | 77.5 | 58.0/0 | 7.57/14.24 |
| ceiling | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 4.0/0.0 | 0.0 | 0/0 | 1.54/3.78 |

`return` (A -> B -> A, noise 0.35; final world A; fresh scratch lane has 128 experiences):

| agent | return_lag | scratch_lag | returned | adoption(final A) | retention | prediction | unseen | false decays(B) | lag(B)/det | updates | scratch updates | CPU mean/max | scratch CPU mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overwrite | 26.2 | 16.25 | 4.0 | 1.000 | .821 | .828 | .609 | 14.0 | 29.1/4.0 | 99.5 | 39.0 | 6.65/15.41 | 6.76 |
| context | 2.8 | 15.92 | 4.0 | .667 | .736 | .703 | .563 | 9.0 | 10.2/4.0 | 164.0 | 68.0 | 34.17/692.11 | 12.75 |
| evidence | 53.4 | 16.25 | 3.0 | .750 | .926 | .891 | .719 | 4.5 | 86.0/2.0 | 55.0 | 33.0 | 11.24/26.54 | 11.51 |
| window | 73.9 | 16.25 | 3.0 | .750 | .895 | .875 | .688 | 4.5 | 72.5/3.0 | 54.0 | 33.0 | 13.51/26.42 | 13.57 |
| belief_both | 71.0 | 17.65 | 3.0 | .750 | .926 | .875 | .688 | 2.0 | 80.4/3.0 | 39.0 | 22.0 | 7.82/16.46 | 7.88 |
| belief_conf | 70.9 | 19.15 | 2.0 | .667 | .926 | .875 | .719 | 1.0 | 89.5/2.0 | 31.5 | 21.0 | 7.70/15.50 | 7.75 |
| belief_age | 61.5 | 17.65 | 3.0 | .833 | .854 | .844 | .641 | 3.0 | 72.5/3.0 | 36.5 | 21.0 | 7.48/15.29 | 7.59 |
| belief_none | 26.2 | 16.25 | 4.0 | 1.000 | .821 | .828 | .609 | 14.0 | 29.1/4.0 | 99.5 | 39.0 | 7.52/16.16 | 7.61 |
| ceiling | 0.0 | 0.0 | 4.0 | 1.000 | 1.000 | 1.000 | 1.000 | 0.0 | 128.0/0.0 | 0.0 | 0.0 | 1.57/3.96 | 1.52 |

Context also reports 398.5 (rare), 532.0 (rare_noisy) and 1783.0 (return) replays and 8 contexts;
window reports 1/1/4.5 resets. Belief median decays/rejected are 5.5/25.5 (rare), 11.0/42.5 (rare_noisy)
and 20.0/63.5 (return) for `belief_both`. The marked ceiling is constructed with the final scenario
environment: in `return` it predicts final A truth, so its final probes are 1.000 and `return_lag` /
`scratch_lag` are 0, while its B-phase detection lag (128, detected 0) is not a B-tracking measurement
(it has no change oracle either); in `rare`/`rare_noisy` it reports 0 lag and 4 detected as expected.

**Short prose (answers to the four owner questions).**

1. **Confidence vs age.** In `steady_hard` all four ablations are within < 0.2 on retention/prediction
   (.781-.875) and unseen (.578-.656), so the accuracy ranking there is inconclusive; the counters differ
   (updates 24.5-29 for confidence variants vs 72 for overwrite/none, decays/rejections 8.5-11.5 / 39.5-43.5).
   In `rare`, `belief_both`/`belief_conf` adopt 0 affected pairs (detected 0) because one rare contradiction
   only lowers a full confidence of 4; `belief_age` (no confidence buffer) adopts .667, detects 2.5 and has
   retention .962 and 1 false decay. In `rare_noisy` the gap is larger: adoption .633 (`belief_age`) vs
   .225 (`belief_both`) and .200 (`belief_conf`), all > 0.2 gaps; `belief_both` and `belief_conf` differ by
   < 0.2 on every rate (age penalty on top of confidence is not separated here). Thus the confidence buffer
   prevents single rare contradictions from changing a belief, while disabling confidence lets the age rule
   replace a stale belief in one hit; age-only recovers more changed pairs but keeps retention at .837-.962;
   confidence-only and both are < 0.2 apart on rates, and `belief_none` equals overwrite on every scored
   field (its decays differ, e.g. 56 vs 0 in `steady_hard`).
2. **Unseen items.** On the seeded probes whose items never appear in any training pair, learners reach
   .469-.734 (ceiling 1.000); `context` is lowest (.469-.594), the three confidence/age ablations reach
   .578-.734 and `belief_none` equals overwrite (.609-.672), but no learner-learner gap reaches 0.2 in any
   scenario (largest within-scenario gap .156). They generalize partially from the feature model, far from
   the oracle, and are not separated from `overwrite`/`evidence`/`window` by the 0.2 rule. The probe pool is
   a seeded sample of 4 of the 32 unseen practice items (8 ops each), still a limitation.
3. **Rare contradictions and noise.** Compared with the pilot's uniform `change` (128 visits, 4 per pair,
   noise .2), the sparse B phase lowers adoption for the conservative learners to 0 (`evidence`, `window`,
   `belief_both`, `belief_conf`) at noise .2 and to .20-.225 at noise .4, while `overwrite` still adopts
   1.000/.750 and detects 4/3 affected pairs at 9/15 false decays. `belief_age` keeps 1/2 false decays and
   adoption .667/.633; it is the only one of the three confidence/age ablations that adopts under rarity
   (`belief_none` equals overwrite, adopting 1.000/.750). Raising noise .2 -> .4 lowers retention for
   every learner by .078-.154, cuts overwrite adoption 1.000 -> .750 and raises its false decays 9 -> 15;
   the three confidence/age ablations keep false decays <= 2.5, while `belief_none` equals overwrite
   (15.0). `context` remains worst on accuracy (.625-.778) with many replays. `belief_both` matches
   evidence/window on rare retention (1.000 vs 1.000) and adoption (0.000 vs 0.000), and in `rare_noisy`
   its adoption .225 is slightly above .200 (gap .025 < 0.2); all rate gaps against evidence/window are
   < 0.2, while against overwrite/age-only the adoption gaps exceed 0.2. `steady_hard` confirms the
   pilot's steady ceiling is gone at noise .4: .672-.875 for all learners vs 1.000 oracle.
4. **Return A -> B -> A.** Only `context` returns faster than its fresh scratch reference (2.8 vs 15.9
   experiences) because it stores and restores the old A context, at the cost of 1783 replays and .667
   final adoption. All other continuing learners are slower than fresh scratch: `belief_both` 71.0 vs
   17.65, `belief_conf` 70.9 vs 19.15, `belief_age` 61.5 vs 17.65, `overwrite`/`belief_none` 26.2 vs
   16.25, `evidence` 53.4 vs 16.25, `window` 73.9 vs 16.25, and they return 2-4 of affected pairs at
   final A adoption .667-1.000. So without an oracle of the change, the belief mechanism does **not** bring
   earlier A beliefs back faster than learning from zero; stale-confidence B beliefs delay the return
   (the three confidence/age belief ablations sit at 61.5-71.0 against 17-19 fresh, while the
   overwrite-equivalent `belief_none` is at 26.2 vs 16.25; lag units are experiences, and the paired
   scratch lane uses the same observations and budget). The marked ceiling is 0/0 on both lags.

### Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The run answers all four owner questions on bounded `val` streams: confidence-only and both are indistinguishable by rates (< 0.2) here; age-only adopts rare contradictions where the confidence buffer does not; unseen-item probes stay .469-.734 vs 1.000 oracle with no >= 0.2 learner gap; sparse/noisy change lowers retention and raises overwrite false decays; only context beats fresh scratch on return (the three confidence/age belief ablations are 61.5-71.0 vs 17-19 fresh experiences, overwrite-equivalent `belief_none` 26.2 vs 16.25). It supports no architecture decision, general intelligence, `test` or publication claim. |
| 2-3 | Observation-only boundary held: agents see only `(item, operation, result)`; unseen probes are never observed; scratch gets only A2 observations; `belief_none` matches `overwrite` on every scored field (accuracy/lag/false_decays; mechanism decays/rejected differ, an explicit mechanism check); controls include existing overwrite/context/evidence/window plus marked ceiling. Limitation recorded: v2's `false_decays` counter runs only during B, so `steady_hard` reports JSON `null`/`--` for false decays (pilot steady column remains the A -> A reading); the return ceiling holds final A rules (no change oracle), so its B detection lag is 128 and is not a failure of final probes. |
| 4-5 | Difficulty is no longer saturated in steady_hard (.672-.875 learners vs 1.000 ceiling) nor in rare/rare_noisy adoption (.000-.833 vs 1.000). Same worlds, base pairs, phase lengths, observations, noise/schedule, probes, seed and evaluation for all variants; no per-variant tuning. Costs separated: experiences 256 (two-phase) / 384 (return) per agent, updates, replays, decays/rejections, window resets, CPU mean/max, memory entries, and scratch lane 128 experiences with separate updates/CPU; CPU timings are not citable (shared machine). |
| 6-7 | Held out: 30 `val` worlds, and a seeded sample of 4 unseen practice items x 8 ops (32 probes) absent from every training pair; not task families or `test`. Rows are per world-seed-agent in the JSON report (worlds are the variation source; seed 0 is inactive); medians above, `null` for empty groups, no timeouts. Differences < 0.2 are inconclusive; rate differences of age-only adoption vs confidence variants in rare/rare_noisy exceed 0.2, while many rate cells remain ties. |
| 8-9 | One continuous stream per resident-agent without resets or phase labels; belief stays cheap (8.5-11.5 decays median in steady_hard, 28 updates median in rare_noisy, 7.3-7.9 us mean), memory one entry per seen pair (32) plus the model; context stores 8 contexts/log and 1783 replays on return. The belief's confidence buffer resists noise but delays genuinely contradictory/returned rules; return is slower than scratch, so preserving old beliefs would need a different mechanism. Smallest next test: a replay/old-value retention ablation only if the return question is prioritized, or an unseen-item probe with more held-out items and a noise-free baseline; no `test` without a registered experiment. |
