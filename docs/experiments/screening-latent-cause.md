# Latent-cause memory screening on `val` (p20c, not citable)

`val` screening, not citable; no experiment is registered. Results on 2026-12-15 are below;
command and settings are in the
[manifest](../results/skill/latent-cause-val-manifest.txt). Raw per-world-seed-agent JSON stays in
git-ignored `lab/runs/latent-cause-val.json` (not archived).

## Design

`lab.skill_latent` is a new `val` pilot on the S0 8-bit skill world, one continuous resident stream
without resets or phase labels. Each world uses 32 practice pairs and three phases of 128
experiences (4 visits per pair, each phase independently shuffled); observation noise is `e = 0.2`
(a no-op result with that probability, as in W2). Two scenarios share the stream generator:
`steady` is A -> A -> A (same rules in all phases) and `return` is A -> B -> A, where B is
`target_world(split, index, changed=2)` (2 of 8 rules changed) and the final phase returns to A.
Every variant and seed receives exactly the same observations per world and scenario. Probes and
true-rule scoring use the hidden world only in the evaluator; unseen probes are a seeded sample of
4 practice items absent from every training pair, crossed with all 8 operations, and never observed.

Mechanism: a bounded-capacity Chinese Restaurant Process (CRP) latent-cause agent,
`LatentCauseAgent`. It keeps at most `CAUSE_CAP = 4` causes; each cause has a compact per-pair
`ModelAgent` table, a CRP weight (number of assigned observations) and a recency tick. It stores no
observation log and performs no replay. The active cause predicts; a matching (or unseen) pair
updates it and clears that pair's pending mismatch count. A mismatch adds one pending contradiction
for that pair; with `m` contradictions and observation-likelihood prior `p_match = 0.9`,
`p_miss = 0.1`, existing causes that already store the observed result and a new cause compete by
`log(weight ratio) + m * log(p_match / p_miss)` (for a new cause the CRP prior ratio is
`ALPHA / weight_active`, `ALPHA = 4`). Only when `m >= MIN_EVIDENCE = 2` and the best score exceeds
`log(DECISION_ODDS)` with `DECISION_ODDS = 9` (posterior confidence 0.9) does the agent switch to
the best stored cause or open a new cause; otherwise the observation is rejected as noise. Old
causes survive, so returning to A selects the stored A cause by evidence rather than by replaying
a log. Eviction at capacity is LRU (excluding the active cause). No phase, change, noise, changed
rule, seed-derived event or "needed" label reaches any agent. All constants were fixed before the
run; `noise_prior = 0.1` is a modelling prior, not the environment noise value `0.2`.

Literature grounding (sources actually read in this round):
- S. J. Gershman, D. M. Blei, Y. Niv (2010), *Context, learning, and extinction*, Psychological
  Review 117(1):197-209, DOI 10.1037/a0017808 (PubMed
  https://pubmed.ncbi.nlm.nih.gov/20063968/). The abstract states that online Bayesian inference
  within a model assuming an unbounded number of latent causes characterizes context-dependent
  renewal and latent inhibition, and suggests an explanation in terms of a restricted capacity to
  infer new causes. Here `CAUSE_CAP = 4` is that bounded capacity, and `ALPHA` / the noisy-rule
  likelihood implement online cause inference.
- S. J. Gershman, D. M. Blei (2011), *A Tutorial on Bayesian Nonparametric Models*,
  arXiv:1106.2697v2 (https://arxiv.org/abs/1106.2697). Section 2.2 gives the CRP seating prior:
  occupied table `k` has probability proportional to `m_k` and a new table proportional to `alpha`;
  Section 2.3 states each data point is assigned to one cluster and drawn from that cluster's
  `F(y | theta_c)`, and the CRP mixture allows the number of clusters to grow and future data to use
  an unseen cluster. This pilot uses its simplest online MAP version with a finite cap and a
  mixture likelihood, not Gibbs sampling or the full posterior.
- R. P. Adams, D. J. C. MacKay (2007), *Bayesian Online Changepoint Detection*, arXiv:0710.3742v1
  (https://arxiv.org/abs/0710.3742). The paper derives an online posterior over the current run
  length with a hazard prior, recursive prediction over run-length hypotheses and truncation of
  the tail for constant average cost. That variant was considered but not implemented: it treats
  parameters before and after a changepoint as independent and keeps run-length statistics rather
  than old causes, whereas the owner question asks to preserve and recover old rules. No framework
  or new dependency is used.

Controls: `overwrite` (existing `ModelAgent`, last result wins), `context` (W1 `ContextAgent` via
`TrackedContext`; switch/replay counters, learning unchanged), `evidence` (W12 `EvidenceAgent`,
with replay cost tracked by `TrackedEvidence`), `window` (W2 `WindowAgent`, three-equal change
window), `belief` (p20b `BeliefAgent` confidence/age), `replay_uniform` (a bounded observed
archive of capacity 160 using the existing W3 `Archive` and `select("uniform", ...)`; every 64
lived observations it replays a budget of 32 uniformly sampled archived observations; all entries
are lived observations with no phase/source label, 6 triggers over 384 experiences = 192 replays),
and `ceiling` (marked `IdealAgent`, true rules supplied by the evaluator per phase, not a learner
and not a competitor). No agent has an oracle, hidden rules or a label of needed experiences.

Metrics per world-seed-agent row: `experiences` (384), `updates` (observations whose prediction for
the observed pair changed), `replays` (explicit replay observations, counted apart from lived
experiences), `false_changes` (observations where the pair's prediction was correct before and
wrong after observing it, against the current phase's true rule, over all phases),
`detection_lag` (0-based B experiences until an affected pair first predicts B truth; mean over
affected pairs, checked at B start, never detected charged 128), `detected`, `recovery_lag`
(0-based A2 experiences until an affected pair predicts A truth; checked at A2 start, never
charged 128), `recovered`, end-of-B `b_adoption`/`b_retention`, final-A `recovery_rate` on affected
pairs and `retention` on unaffected pairs, `prediction` on all base pairs, `unseen`, mechanism
counters (switches/creates/evictions/rejected/decays/resets), CPU per observation (mean/max,
plus replay CPU), and memory entries (causes/contexts, pairs, log, extra counters, pickled state
bytes, archive capacity/stored/dropped/bytes). Differences below 0.2 are inconclusive; the ceiling
is a marked correctness control.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: can a concrete literature latent-cause mechanism keep old A beliefs and recover them after A -> B -> A without a full-log replay, under observation noise and bounded memory, and how do retention/recovery, false changes, detection lag and all costs compare with existing context/evidence/window/belief and equal-observation uniform replay? Worth one small `val` run (12 worlds x 3 model seeds = 36 runs per scenario/agent, 576 rows). |
| 1 | Supports only bounded statements about this 32-pair, k=2, e=0.2, 3 x 128 stream and these mechanisms; not an architecture decision, lifelong resident result, general intelligence, `test` or publication claim. |
| 2 | Observation-only boundary: every agent sees `(item, operation, result)` only; no phase, changed list, noise value, rule, unseen flag or "needed" label. Selection in the latent agent comes from its own mismatch evidence and CRP prior; replay-uniform samples its own observed archive only, with no hypothetical samples and no phase label. True rules are used only by the evaluator and the marked ceiling; unseen probe items never occur in the stream. |
| 3 | Strong controls: existing overwrite, W1 context (with replay cost), W12 evidence, W2 window, p20b belief, bounded-archive uniform replay (existing W3 selector), plus marked ceiling. All are deterministic or seeded on the same shared observations. |
| 4 | Difficulty: e=0.2 steady can saturate some learners on retention, so steady is judged on false changes/cost as well; the A -> B -> A return is the discriminating cell (old-rule recovery versus noise resistance and B adoption); ceiling 1.0 is only a correctness control, and any saturated cell will be reported as inconclusive rather than a win. |
| 5 | Fair comparison: same worlds, 32 pairs, 3 x 128 experiences, noise, shuffled phase order, probes, seeds and evaluation for every variant; no per-variant tuning. Costs are reported separately: experiences, replays, updates, mechanism counters, CPU mean/max and replay CPU, memory entries, pickled state bytes and archive bytes; CPU timings are not citable on a shared machine. |
| 6 | Held out: 12 `val` worlds, 3 model seeds (12 x 3 = 36 runs per scenario/agent), and seeded unseen practice-item probes; not new task families and no `test` split (API and CLI refuse `test`). |
| 7 | Outcomes: per-world-seed-agent rows in JSON, per-seed medians, medians and failures/lags; no timeouts (fixed phases). Model seed is varied (0,1,2); learners other than replay-uniform are deterministic, so their seed rows repeat and world variation is the main source of variation. Differences below 0.2 are inconclusive. |
| 8 | Lifelong relevance: one continuous stream with no episode reset and no phase signal; old A cause survives B and is recovered in A2, with bounded causes (cap 4), no log and zero replays, at the cost of a per-cause feature model. Cost is reported together with archive/context costs; this is not a full resident architecture. |
| 9 | Next smallest discriminating test: if latent recovery is fast but B adoption/detection is conservative, test the same fixed mechanism at a harder noise/schedule (e.g. e=0.35 or rarer B contradictions) and capacity/eviction stress against the same controls; do not run `test` or widen tuning without a registered protocol. |

## Results on `val`

Run 2026-12-15, `python:3.13.18-slim` (Python 3.13.18), commit `local` (not published),
`dirty: yes`; 12 `val` worlds x 3 model seeds = 36 runs per scenario/agent, 576 rows total, 32
pairs, changed 2, noise 0.2, 128 experiences per phase (384 per row), 4.5 affected pairs and 27.5
unaffected pairs median per `return` world. Values below are medians from the JSON report produced
by the command in the [manifest](../results/skill/latent-cause-val-manifest.txt); CPU values are
microseconds from a shared loaded machine and are **not citable**. Per-world-seed rows and
per-seed medians are in the JSON; differences below 0.2 are inconclusive.

### `steady` (A -> A -> A, no rule change; recovery fields are `null`)

| agent | retention = prediction | unseen | false changes | updates | replays | mechanism counters | CPU us mean/max | memory (causes-or-ctx / pairs / log / state bytes / archive stored-dropped-bytes) |
|---|---|---|---|---|---|---|---|---|
| overwrite | .906 | .703 | 27.0 | 69.5 | 0 | 0 switches | 6.56/15.12 | 1/32/0/6259/0-0-0 |
| context | .844 | .609 | 18.5 | 146.0 | 1258.5 | 30 switches | 27.98/790.72 | 8/127.5/384/48076.5/0-0-0 |
| evidence | .875 | .641 | 3.5 | 41.5 | 103.0 | 2 switches, 4 pending | 10.13/583.52 | 2/58/338/20603.5/0-0-0 |
| window | 1.000 | .766 | 6.0 | 30.0 | 0 | 0.5 resets | 13.43/29.53 | 1/32/0/8800/0-0-0 |
| belief | 1.000 | .766 | 3.0 | 24.5 | 0 | 6 decays, 34.5 rejected | 7.68/15.98 | 1/32/0/6949.5/0-0-0 |
| latent | .922 | .719 | 3.0 | 45.5 | 0 | 7 switches, 1 create, 40 rejected | 7.94/31.19 | 2/64/0/12152/0-0-0 |
| replay_uniform | .906 | .688 | 27.0 | 68.0 | 192.0 | 0 resets; replay CPU 1055.43 us | 11.90/192.09 | 1/32/0/12052/160-224-6404 |
| ceiling | 1.000 | 1.000 | 0.0 | 0.0 | 0 | marked oracle | 1.46/4.33 | 1/0/0/5072/0-0-0 |

### `return` (A -> B -> A; final world A; B detection and A2 recovery)

| agent | b_adoption | b_retention | detection lag (detected) | recovery lag (recovered) | recovery rate (final A affected) | retention (unaffected) | prediction | unseen |
|---|---|---|---|---|---|---|---|---|
| overwrite | .829 | .943 | 23.03 (4.5) | 21.33 (4.5) | 1.000 | .928 | .906 | .656 |
| context | .486 | .710 | 10.20 (4.5) | 1.27 (4.5) | .583 | .768 | .734 | .578 |
| evidence | 1.000 | .928 | 33.36 (4.5) | 57.00 (4.0) | .929 | .875 | .859 | .609 |
| window | .845 | .984 | 75.25 (4.0) | 68.50 (3.5) | 1.000 | .983 | .953 | .734 |
| belief | .929 | 1.000 | 77.61 (4.0) | 58.50 (3.5) | .817 | 1.000 | .969 | .719 |
| latent | .733 | .895 | 52.30 (4.0) | 16.20 (4.5) | 1.000 | .895 | .906 | .625 |
| replay_uniform | .800 | .926 | 25.30 (4.5) | 21.33 (4.5) | .800 | .923 | .906 | .656 |
| ceiling | 1.000 | 1.000 | 0.00 (4.5) | 0.00 (4.5) | 1.000 | 1.000 | 1.000 | 1.000 |

### `return` costs and memory (medians over 36 runs/cell)

| agent | false changes | updates | replays | mechanism counters | CPU us mean/max | replay CPU us | memory (causes-or-ctx / pairs / log / state bytes / archive stored-dropped-bytes) |
|---|---|---|---|---|---|---|---|
| overwrite | 29.5 | 79.5 | 0 | — | 6.70/14.81 | 0 | 1/32/0/6278/0-0-0 |
| context | 21.0 | 156.5 | 1119.5 | 38 switches | 25.45/664.53 | 0 | 9/148.5/384/52335.5/0-0-0 |
| evidence | 2.0 | 43.5 | 118.0 | 2 switches, 3.5 pending | 10.66/679.59 | 0 | 2/40/332/20341.5/0-0-0 |
| window | 7.0 | 38.0 | 0 | 6.5 resets | 13.59/29.53 | 0 | 1/32/0/8825.5/0-0-0 |
| belief | 3.5 | 32.0 | 0 | 14 decays, 48.5 rejected | 7.85/16.19 | 0 | 1/32/0/6920.5/0-0-0 |
| latent | 3.0 | 54.5 | 0 | 7.5 switches, 2 creates, 48.5 rejected, 1.5 pending | 8.09/32.21 | 0 | 3/84/0/16983/0-0-0 |
| replay_uniform | 30.0 | 82.0 | 192.0 | 6 archive triggers | 12.01/190.76 | 1051.31 | 1/32/0/12070.5/160-224-6455.5 |
| ceiling | 0.0 | 0.0 | 0 | marked oracle | 1.53/4.38 | 0 | 1/0/0/5072/0-0-0 |

### Per-seed rows for `return` (medians over 12 worlds each; steady per-seed rows are in JSON)

| agent | seed | detection lag | recovery lag | b_adoption | recovery rate | retention | false changes | updates | replays | CPU mean us | state bytes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overwrite | 0/1/2 | 23.03 each | 21.33 each | .829 each | 1.000 each | .928 each | 29.5 each | 79.5 each | 0 | 6.69/6.73/6.68 | 6243/6285/6295 |
| context | 0/1/2 | 10.20 each | 1.27 each | .486 each | .583 each | .768 each | 21.0 each | 156.5 each | 1119.5 | 25.45/25.47/25.33 | 52296.5/52374.5/52330.5 |
| evidence | 0/1/2 | 33.36 each | 57.00 each | 1.000 each | .929 each | .875 each | 2.0 each | 43.5 each | 118.0 | 10.70/10.60/10.62 | 20288.5/20382.5/20394.5 |
| window | 0/1/2 | 75.25 each | 68.50 each | .845 each | 1.000 each | .983 each | 7.0 each | 38.0 each | 0 | 13.60/13.58/13.59 | 8799.5/8841.5/8851.5 |
| belief | 0/1/2 | 77.61 each | 58.50 each | .929 each | .817 each | 1.000 each | 3.5 each | 32.0 each | 0 | 7.84/7.87/7.82 | 6893/6935/6945 |
| latent | 0/1/2 | 52.30 each | 16.20 each | .733 each | 1.000 each | .895 each | 3.0 each | 54.5 each | 0 | 8.07/8.10/8.08 | 16943/17023/17005 |
| replay_uniform | 0 | 25.03 | 24.43 | .775 | .900 | .886 | 29.5 | 81.0 | 192 | 11.98 | 12058.5 |
| replay_uniform | 1 | 25.00 | 20.20 | .800 | .900 | .923 | 31.5 | 82.5 | 192 | 12.05 | 12070.5 |
| replay_uniform | 2 | 26.23 | 20.67 | .800 | .690 | .926 | 29.0 | 82.0 | 192 | 12.02 | 12055.5 |
| ceiling | 0/1/2 | 0.00 each | 0.00 each | 1.000 each | 1.000 each | 1.000 each | 0.0 each | 0.0 each | 0 | 1.52/1.53/1.54 | 5030/5072/5082 |

Steady seed variation is absent for deterministic learners; `replay_uniform` steady per-seed
retention is .906/.891/.938 (seeds 0/1/2), false changes 27.5/27.0/27.5, unseen .719/.672/.750.
Latent steady per-seed values are identical across seeds (retention .922, false changes 3.0,
updates 45.5, rejected 40.0). No timeouts or missing rows occurred.

**Answers to the owner questions (short prose).**

1. **Old beliefs preserved and recovered without full replay.** In `return`, `latent` recovers
   final A affected rules at `recovery_rate = 1.000` with `recovery_lag = 16.2` experiences,
   `replays = 0`, no log (`log = 0`), median 3 causes (cap 4), 84 pair entries and 16,983 state
   bytes. `belief` (1 cause, no replay) needs 58.5 experiences and returns 3.5 of 4.5 affected
   pairs (`recovery_rate = .817`, gap to latent .183 < 0.2, inconclusive on the rate; lag gap is
   ~42 experiences); `window` needs 68.5 but also reaches 1.000 final recovery; `evidence` needs
   57.0 and reaches .929; `context` is fastest (1.27) but replays 1119.5 log observations, keeps 9
   contexts/384 log entries/52,336 state bytes, and reaches only .583 final recovery (gap to
   latent .417 > 0.2) with retention .768 (gap .127 < 0.2, inconclusive); `overwrite` reaches
   1.000 with lag 21.33 and no replay, but makes 29.5 false changes versus latent 3.0 and has
   slightly lower recovery lag margin (latent 16.2 vs 21.3). `replay_uniform` (bounded archive
   160, 192 uniform replays) reaches recovery rate .800 (gap to latent .200, exactly the
   inconclusive boundary) and lag 21.33; its state is 12,071 bytes, smaller than latent's 16,983
   bytes despite 192 replays (archive stores 160 observations, drops 224), and it pays replay CPU
   1051 us. Thus old A is recoverable from compact stored causes without log replay, and shorter
   recovery than belief/window/evidence is shown on this stream; final-rate gaps against
   belief/evidence/context (except context) are below 0.2 and inconclusive, and latent memory bytes
   are larger than single-model learners. None of the learners reaches the marked ceiling's
   zero-lag/zero-false-change cell; recovery_rate 1.000 is shared by overwrite, window, latent and
   the marked oracle, so that shared 1.000 cell cannot separate them.
2. **Literature mechanism and comparison.** The implemented variant is the simplest bounded online
   CRP latent-cause mixture described above, grounded in the read Gershman-Blei-Niv (2010)
   latent-cause/restricted-capacity result and Gershman-Blei (2011) CRP prior/conditional mixture,
   with Adams-MacKay (2007) read and documented as the alternative changepoint mechanism not
   chosen because it discards pre-changepoint parameters. Compared with W1 context, W12 evidence,
   W2 window, p20b belief and W3-style uniform replay on the same streams: latent has the fewest
   replays (0) among recoverers and the best final recovery lag except context, while context's
   recovery speed costs 1119.5 replays and poor final retention/recovery; replay-uniform spends
   192 replays but does not beat latent's lag or final recovery rate (rate boundary .200); latent
   has 3.0 false changes in steady (belief 3.0, evidence 3.5, window 6.0, overwrite 27.0, replay
   27.0), but slower B adoption (.733) than evidence (1.000, gap .267 > 0.2) and belief (.929, gap
   .196 < 0.2), and slower B detection (52.3) than overwrite 23.0, replay 25.3, context 10.2 and
   evidence 33.4, though faster than belief 77.6 and window 75.3. It is a recovery/noise-robustness
   tradeoff, not a universal win.
3. **No knowledge of which experiences are needed.** No agent receives a `needed`/phase/change
   label, oracle, hidden rule or noise value; the latent agent's old-cause selection is driven
   solely by its own observed mismatches, pending evidence and CRP/likelihood scores, and
   replay-uniform samples its own lived archive without phase labels or hypothetical samples.
   The marked ceiling is the only true-rule agent and is reported as a control, not a competitor;
   the unseen probes never enter any stream, and tests check the observation-only signature and
   absence of an environment on every learner.
4. **Explicit costs and remaining issues.** Experiences are 384 per row; updates, replays, false
   changes, detection/recovery lags, mechanism counters, CPU mean/max and replay CPU, memory
   entries, pickled state bytes and archive bytes are all separate columns above and per
   world-seed-agent in JSON. CPU timings were collected while other jobs ran and are not citable.
   Latent preserves old causes cheaply in replays/log entries but not in state bytes compared with
   single-model agents, and its conservative evidence threshold delays B adoption/detection while
   making it noise-resistant; the steady scenario saturates retention for window/belief/ceiling
   (1.000), so steady accuracy cannot rank those three.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | The run answers the bounded questions on this `val` stream: compact bounded latent causes recover old A after A -> B -> A at final `recovery_rate = 1.000`, `recovery_lag = 16.2`, with 0 replays/log and 3 causes/16,983 state bytes median, while context reaches 1.27 lag only at 1119.5 replays and .583 final recovery, and belief/window/evidence need 57-68.5 experiences; however rate gaps vs belief/evidence/context are <0.2 except context recovery (.417), the rate boundary vs uniform replay is exactly .200, and latent has lower B adoption/detection than several controls. It does not support an architecture choice, lifelong resident, general intelligence, `test` or publication claim. |
| 2-3 | Observation-only boundary held: all learners see `(item, operation, result)`; no phase/noise/changed/needed/unseen label, no hidden world in any agent; unseen probes are evaluation-only; replay-uniform uses only lived archived observations (no hypothetical samples/phase label); `ceiling` is marked oracle and scores 1.000/0 false/0 lags. Strong controls include existing overwrite, W1 context, W12 evidence, W2 window, p20b belief, bounded uniform replay and marked ceiling. |
| 4-5 | Difficulty/discrimination: `steady` is saturated on retention for window, belief and ceiling (1.000) but separates false changes/updates/replays/CPU/memory and latent (.922) is below 1.0; `return` is not saturated: B adoption .486-1.000, final recovery rate .583-1.000, detection lags 10-78 and recovery lags 0-68.5, while the marked ceiling stays 1.000/0/0. Same worlds, pairs, phases, observations, noise, order, probes, seeds and evaluation for all variants; no per-variant tuning. Costs separated: experiences 384, updates, replays (latent 0, replay-uniform 192, context 1119.5, evidence 118), mechanism counters, CPU mean/max (not citable), replay CPU, entries/log/state/archive bytes. |
| 6-7 | Held out: 12 `val` worlds, model seeds 0/1/2 (36 runs per cell), seeded unseen practice-item probes; not new task families or `test`. Per-world-seed rows and per-seed medians are in JSON and the per-seed table above; deterministic learners repeat across seeds, replay-uniform varies (final recovery .900/.900/.690 across seeds); no timeouts/missing rows; differences <0.2 are marked inconclusive (e.g. latent vs belief recovery rate .183, latent vs replay rate .200 boundary, latent retention vs belief .105). |
| 8-9 | One continuous stream without resets or phase signals; old cause survives B and is recovered by evidence, bounded at 4 causes and no log; cost is 3 causes/84 pair entries/16,983 state bytes and 0 replays in return, versus context 9 contexts/148.5 pairs/384 log/52,336 bytes/1119.5 replays and replay-uniform 12,071 bytes/192 replays/160 stored dropping 224; latent is more expensive in bytes than single-model overwrite/window/belief but cheaper than context and avoids replay CPU. Limitation: one noise .2 / k=2 / 32-pair / 3 x 128 stream, 12 worlds, one mechanism capacity and constants, no task-level frozen checks and no scratch lane in this new pilot (prior p20b return scratch numbers are not reused as a direct comparison because the stream/scenario details differ). Smallest next discriminating test: the same fixed mechanism at harder noise/schedule and capacity/eviction stress with the same controls, or a registered task-level recovery check; do not run `test` without a registered protocol. |
