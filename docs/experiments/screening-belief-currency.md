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
