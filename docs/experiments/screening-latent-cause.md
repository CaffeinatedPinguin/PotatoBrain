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

# p129b: integrated latent-cause life and per-context successor features (`val`, not citable)

New `val` screening on 2026-12-15, `python:3.13.18-slim` (Python 3.13.18), commit `local` (not
published), `dirty: yes`; raw JSON stays outside git (`lab/runs/latent-cause2-val.json`, not
archived). Command and settings are in the
[manifest](../results/skill/latent-cause2-val-manifest.txt). Existing p20c results above are
unchanged; this round adds `lab/skill_latent_life.py` and fixes/extends `lab/skill_latent.py`
(capacity=1 eviction fallback and optional `weight_cap`, default behaviour unchanged). The new
module reuses existing components (`i1_life.Resident`, `I0Agent`, `skill_sf`, W1/W2/W12/W3/p20b
agents); no algorithm is copied. No new external literature was read this round; the prior
Gershman/Blei/Niv 2010, Gershman/Blei 2011 and Adams/MacKay 2007 grounding for the same bounded
CRP mechanism stands.

## Design (life and SF context)

**Life (I1 resident interface).** One uninterrupted `i1_life.Resident` per run carries one memory
component as `resident.transition = I0Agent(model)`; `LatentModel` exposes `current`/`models` so
the existing I0Agent planning and knowledge invalidation code runs without changes. The VOI
component is constructed in the resident but stages 3-6 are not evaluated here (limitation). All
agents see `(item, operation, result)` only; phases, noise, changed rules, context labels and
"needed" flags never reach an agent. Shared streams per `val` world and scenario, 32 practice
pairs, `changed=2`:
- `rare` (rare contradictions): A 96, B 96, A 96 experiences, noise 0.05 (288 total).
- `long` (long life >= 10,000 ticks, rare contradictions): A 10,000, B 256, A 256, noise 0.02
  (10,512 total).
- `contexts` (more contexts than capacity): A, C1..C5, A each 96 experiences, each C_k changes 2
  rules from A, noise 0.05; 6 contexts > cap 4/2/1 (672 total).
Arms: `overwrite` (ModelAgent), `context` (TrackedContext, replays counted), `belief`
(BeliefAgent), `window` (WindowAgent), `replay_uniform` (existing bounded archive 160, budget 32
every 64 lived observations), `latent` (default bounded CRP: alpha 4, noise_prior 0.1, odds 9,
min_evidence 2, cap 4), `latent_capped` (same, `weight_cap=32`), `latent_cap2` (cap 2),
`latent_cap1` (cap 1), and marked `ceiling` (`TrueRules`, true rules supplied by evaluator only).
`fresh` is the same component with zero life observations, assessed frozen on the same held-out
depth-4 A tasks; task success is the frozen solved rate of 4 A tasks after life versus fresh (and
4 B tasks at end of B for `rare`/`long`). Evicted cause labels and `stored_old_rule` are computed
post-hoc by the evaluator from the cause's stored predictions only; LRU excludes the active cause.

**Successor features per latent context.** On the N1 needs world (`lab/skill_needs`,
`lab/skill_sf`) a shared stream goes A1 -> B (`skill_sf.changed_world`) -> A2 with 64 practice
pairs and 192 observations per phase (3 shuffled cycles per pair; clean observations) so a pair
gets the 3 contradictions needed for a new cause at weight 192, and returning to A switches back
to the stored A cause. `latent_sf` stores one SF bundle per latent cause (keyed by cause identity
and exact-result version) and switches/reuses it when the active cause changes; `stale_sf` keeps
the first A bundle forever; `refresh_sf` rebuilds from the active cause every checkpoint;
`overwrite_sf` and `context_sf` are the existing overwrite and W1 context models; `fresh_sf` has
zero observations; marked `ceiling` is true-rule finite-horizon DP on the same `mix=(0.5,1,2)`
weight. Task success is the weighted needs rollout score/alive (120 ticks, max_level 3, gamma
0.95); prediction is exact accuracy of the active model on the 64 pairs; SF builds, reuses,
switches, active/source context, replays, cells, state bytes and CPU are separate fields.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: directly answers the owner questions — latent cause as one resident memory under I1 tasks, per-context SF switching versus stale/refresh, rare contradictions, >=10,000-tick life, >capacity contexts and eviction harm, growing CRP prior vs adaptation, capacity=1, and task success beside fresh/strong controls. Worth one small `val` run (life 4 worlds x 3 seeds x 3 scenarios x 10 arms = 360 rows; SF 2 worlds x 3 seeds x 7 arms x 3 phases = 126 rows; ~70 s CPU on the shared host). |
| 1 | Claim only for these controlled 8-bit I1/N1 `val` worlds, schedules, noise and small task block; not architecture selection, general lifelong intelligence, `test` or publication. SF `mix` scores are near the marked oracle ceiling (0.579), so learned arms are ceiling-saturated there; only stale-vs-switched SF is a discriminating contrast. |
| 2 | Observation-only boundary: every learner gets items/ops/results (or levels/actions/results in N1) only; no phase, noise, changed list, context label, hidden rules or "needed" flag. No learner has an environment; only marked `TrueRules` ceiling does. Evicted-cause labels are evaluator post-hoc diagnostics, never given to any agent. `fresh` gets no life observations; `test` refused by `evaluate` and CLI. |
| 3 | Strong controls: overwrite, W1 context with replay count, p20b belief, W2 window, bounded observed-archive uniform replay, fresh individual, marked true-rule ceiling; latent ablations cap 2/1 and capped CRP weight; SF stale/refresh/overwrite/context/fresh and marked ceiling. |
| 4 | Difficulty: rare noise .05 with 2 changed rules; long 10,512 ticks with noise .02; contexts 6 > cap 4/2/1 forces LRU eviction; task block is coarse (4 depth-4 tasks, 0.25 steps), so task success is floor-like and reported honestly; SF `mix` task score is saturated at the marked ceiling for all learned adapters, while stale B .295 vs switched .579 is >0.2. |
| 5 | Fair comparison: same shared streams/environments/seeds/phases/probes/tasks for every variant, no per-variant tuning; experiences, replays, updates, switches/creates/evictions/rejected, CPU mean/max (shared host, not citable), causes/contexts/pairs/log/state/archive bytes, SF builds/reuses/cells are reported separately; fresh is frozen with 0 life experiences; ceiling experiences 0. |
| 6 | Generalization: 4 `val` worlds (life) and 2 `val` worlds (SF), seeds 0/1/2, unseen probe pairs and task starts outside practice; harder schedules/contexts only, no new task family and no `test` split. |
| 7 | Outcomes: per-world-seed-agent rows in JSON, per-seed medians in the per-seed table and JSON; deterministic learners repeat across model seeds except replay-uniform and world-level task/eviction variation; small worlds/task block flagged; differences <0.2 inconclusive. |
| 8 | Lifelong cost: one resident object across all phases without reset; transition memory/tasks are adapted in I1, VOI stage not evaluated; replays/log/state bytes/CPU separated; latent keeps 0 replays/log in life while context replays 331/120449/2591 times in rare/long/contexts. |
| 9 | Next smallest discriminator: if capped weight helps long-life adaptation but costs noise robustness, test a registered schedule/noise point; if per-cause SF switching matters, test >capacity latent contexts with SF tables and more held-out weights; task-level claim needs more/held-out tasks (current block floor-like); do not run `test` without a registered protocol. |

## Results on `val`

Values are medians from the JSON summary (4 worlds x 3 seeds = 12 runs per scenario/agent for
life; 2 worlds x 3 seeds = 6 runs per arm/phase for SF); per-seed medians are below and in JSON.
CPU microseconds are from a shared loaded machine and are **not citable**. Differences <0.2 are
inconclusive. Memory is `causes/contexts / pairs / log / state bytes` (archive stored/dropped/bytes
reported for replay_uniform).

### `rare` (noise .05, A96 -> B96 -> A96, 288 experiences; 4.5 affected / 27.5 unaffected pairs)

| agent | repl | upd | false | det lag (det) | rec lag (rec) | b_adopt | rec_rate | ret | pred/unseen | task a/f/b | memory | cpu us mean/max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overwrite | 0 | 40.0 | 7.5 | 17.50 (4.5) | 15.17 (4.5) | 1.000 | 1.000 | .982 | .984/.656 | 0/0/.25 | 1/32/0/6214 | 10.76/19.71 |
| context | 331 | 97.0 | 4.0 | 11.00 (4.5) | 4.38 (4.5) | .900 | 1.000 | .981 | .984/.672 | 0/0/.25 | 5/104.5/288/33169 | 20.36/498.49 |
| belief | 0 | 26.5 | 0.0 | 79.33 (3.5) | 37.83 (4.5) | .775 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 1/32/0/6872 | 12.10/22.03 |
| window | 0 | 27.0 | 0.5 | 79.80 (3.5) | 61.27 (4.5) | .900 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 1/32/0/8866 | 18.27/34.35 |
| replay_uniform | 128 | 43.5 | 7.0 | 17.50 (4.5) | 12.67 (4.5) | .800 | 1.000 | .982 | .984/.625 | 0/0/.25 | 1/32/0/12177; arch 160/128/6644.5 | 15.95/198.48 |
| latent | 0 | 37.5 | 1.0 | 62.27 (3.5) | 4.50 (4.5) | .500 | 1.000 | .964 | .953/.641 | 0/0/.25 | 2/63/0/12059 | 15.84/40.13 |
| latent_capped | 0 | 49.5 | 1.5 | 27.71 (4.5) | 9.50 (4.5) | 1.000 | 1.000 | .964 | .953/.641 | 0/0/.25 | 2.5/73/0/14520 | 16.09/36.59 |
| latent_cap2 | 0 | 37.5 | 1.0 | 62.27 (3.5) | 4.50 (4.5) | .500 | 1.000 | .964 | .953/.641 | 0/0/.25 | 2/63/0/12059 | 15.65/36.62 |
| latent_cap1 | 0 | 54.5 | 2.0 | 58.90 (4.0) | 39.40 (4.5) | 1.000 | 1.000 | .944 | .953/.656 | .125/0/.25 | 1/30/0/6393.5; evict 2, old 1.5 | 15.65/39.31 |
| ceiling | 0 | 0.0 | 0.0 | 0.00 (4.5) | 0.00 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/1.000 | 1/1/1 | 1/0/0/313 | 3.94/8.49 |

### `long` (10,512 experiences, noise .02, A10,000 -> B256 -> A256)

| agent | repl | upd | false | det lag (det) | rec lag (rec) | b_adopt | rec_rate | ret | pred/unseen | task a/f/b | memory | cpu us mean/max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overwrite | 0 | 213.5 | 93.5 | 21.88 (4.5) | 42.04 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 1/32/0/6207.5 | 10.34/24.94 |
| context | 120449 | 857.5 | 88.5 | 14.10 (4.5) | 4.00 (4.5) | .333 | 1.000 | 1.000 | 1.000/.656 | 0/0/0 | 16/202.5/10512/276082.5 | 65.67/38899.86 |
| belief | 0 | 27.5 | 0.0 | 86.40 (4.5) | 77.50 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 1/32/0/6866.5 | 11.47/33.76 |
| window | 0 | 26.5 | 0.0 | 89.30 (4.5) | 82.50 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 1/32/0/8965 | 17.72/38.28 |
| replay_uniform | 5248 | 218.5 | 95.5 | 21.88 (4.5) | 42.04 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 1/32/0/12338; arch 160/10352/6778 | 15.77/221.99 |
| latent | 0 | 36.0 | 0.0 | 129.25 (4.5) | 14.50 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 2/64/0/12158, weight 10359 | 15.07/43.08 |
| latent_capped | 0 | 72.5 | 1.5 | 22.90 (4.5) | 14.50 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 4/108/0/22122.5, weight 32, evict old labels A:9 | 15.36/44.24 |
| latent_cap2 | 0 | 36.0 | 0.0 | 129.25 (4.5) | 23.50 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 2/64/0/12060.5, labels A:6,B:3 | 15.01/43.05 |
| latent_cap1 | 0 | 54.5 | 0.0 | 129.25 (4.5) | 45.17 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/.688 | 0/0/.25 | 1/32/0/6585, evict 2, old 1.5, labels A:15,B:15 | 14.98/47.92 |
| ceiling | 0 | 0.0 | 0.0 | 0.00 (4.5) | 0.00 (4.5) | 1.000 | 1.000 | 1.000 | 1.000/1.000 | 1/1/1 | 1/0/0/313 | 3.83/16.93 |

### `contexts` (6 contexts A,C1..C5,A; 672 experiences; final A after 5 intermediate contexts)

| agent | repl | upd | false | rec lag (rec) | rec_rate | ret | pred/unseen | task a/f | switches / creates / evict | evicted old (median); labels agg | memory | cpu us mean/max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| overwrite | 0 | 77.5 | 14.5 | 15.88 (5.0) | 1.000 | .981 | .984/.672 | .25/0 | 0/0/0 | 0 | 1/32/0/6175 | 10.43/19.03 |
| context | 2591 | 199.0 | 10.5 | 3.20 (5.0) | .900 | .964 | .953/.609 | .25/0 | 47.5/0/0 | 0 | 9.5/149/672/58874.5 | 32.56/1518.03 |
| belief | 0 | 47.0 | 0.0 | 61.50 (3.5) | .775 | 1.000 | .969/.656 | 0/0 | 0/0/0 | 0 | 1/32/0/6861.5 | 11.62/21.63 |
| window | 0 | 48.5 | 1.0 | 78.00 (3.5) | .775 | 1.000 | .969/.641 | 0/0 | 0/0/0 | 0 | 1/32/0/8824.5 | 17.64/33.64 |
| replay_uniform | 320 | 86.5 | 14.0 | 10.50 (5.0) | .750 | 1.000 | .969/.672 | 0/0 | 0/0/0 | 0 | 1/32/0/12122.5; arch 160/512/6579.5 | 15.58/185.43 |
| latent (cap4) | 0 | 83.5 | 1.5 | 10.60 (5.0) | 1.000 | .964 | .953/.672 | 0/0 | 10.5/4/1 | 0.5; A:6,C1:3,C2:3 | 4/116/0/22484.5, weight 243.5 | 15.33/38.96 |
| latent_capped | 0 | 109.0 | 3.0 | 26.20 (5.0) | 1.000 | .946 | .922/.641 | 0/0 | 12.5/5/2 | 0.5; A:6,C1:12,C2:9 | 4/119/0/22603.5, weight 32 | 15.71/38.94 |
| latent_cap2 | 0 | 86.0 | 1.5 | 23.38 (5.0) | 1.000 | .964 | .906/.688 | .25/0 | 8/4/3 | 1.5; A:12,C1:12,C3:6,C4:3 | 2/63.5/0/12053, weight 297 | 15.15/37.02 |
| latent_cap1 | 0 | 117.5 | 3.0 | 46.20 (4.5) | .875 | .964 | .953/.609 | 0/0 | 6/6/6 | 2.5; A:15,C1:12,C2:9,C3:12,C4:12,C5:12 | 1/31/0/6546, weight 59.5 | 15.12/36.51 |
| ceiling | 0 | 0.0 | 0.0 | 0.00 (5.0) | 1.000 | 1.000 | 1.000/1.000 | 1/1 | 0/0/0 | 0 | 1/0/0/313 | 3.85/8.48 |

Evicted-cause labels are aggregated over 12 runs (e.g. `A:12` means 12 evictions of a cause whose
stored predictions best matched A); median evictions can be below the aggregate count when only
some runs have eviction. LRU excludes the active cause.

### Per-seed medians (over 4 worlds each; seeds 0/1/2)

`det`/`rec` are detection/recovery lags; `ta` task_success_after; `tb` task_success_b (rare/long);
`false` false changes; `bytes` state bytes; `contexts` has no B phase. Full per-seed rows are in JSON.

| scenario | agent | det 0/1/2 | rec 0/1/2 | rec_rate 0/1/2 | ta 0/1/2 | tb 0/1/2 | false 0/1/2 | bytes 0/1/2 |
|---|---|---|---|---|---|---|---|---|
| rare | overwrite | 17.5/17.5/17.5 | 15.2/15.2/15.2 | 1/1/1 | 0/0/.125 | .25/.125/.125 | 7.5/7.5/7.5 | 6185/6227/6237 |
| rare | context | 11/11/11 | 4.4/4.4/4.4 | 1/1/1 | 0/0/0 | .125/.125/.25 | 4/4/4 | 33108/33194/33230 |
| rare | belief | 79.3/79.3/79.3 | 37.8/37.8/37.8 | 1/1/1 | 0/.125/.125 | .25/.125/.125 | 0/0/0 | 6849/6891/6901 |
| rare | window | 79.8/79.8/79.8 | 61.3/61.3/61.3 | 1/1/1 | 0/.125/.125 | .25/.125/.25 | .5/.5/.5 | 8840/8882/8892 |
| rare | replay_uniform | 17.5/17.5/17.5 | 11.1/13.7/12.7 | 1/1/.9 | .25/.125/0 | 0/.25/.25 | 8/7.5/7 | 12160/12196/12195 |
| rare | latent | 62.3/62.3/62.3 | 4.5/4.5/4.5 | 1/1/1 | 0/0/0 | .25/.125/.25 | 1/1/1 | 12003/12089/12071 |
| rare | latent_capped | 27.7/27.7/27.7 | 9.5/9.5/9.5 | 1/1/1 | 0/0/0 | .25/.125/.25 | 1.5/1.5/1.5 | 14477/14560/14542 |
| rare | latent_cap2 | 62.3/62.3/62.3 | 4.5/4.5/4.5 | 1/1/1 | 0/0/0 | .25/.125/.25 | 1/1/1 | 12003/12089/12071 |
| rare | latent_cap1 | 58.9/58.9/58.9 | 39.4/39.4/39.4 | 1/1/1 | .125/.125/.125 | .25/.125/.25 | 2/2/2 | 6397/6391/6391 |
| rare | ceiling | 0/0/0 | 0/0/0 | 1/1/1 | 1/1/1 | 1/1/1 | 0/0/0 | 313/313/313 |
| long | overwrite | 21.9/21.9/21.9 | 42.0/42.0/42.0 | 1/1/1 | 0/.125/.125 | .25/.125/.25 | 93.5/93.5/93.5 | 6182/6224/6234 |
| long | context | 14.1/14.1/14.1 | 4.0/4.0/4.0 | 1/1/1 | 0/.125/.125 | .125/0/.125 | 88.5/88.5/88.5 | 276050/276141/276147 |
| long | belief | 86.4/86.4/86.4 | 77.5/77.5/77.5 | 1/1/1 | 0/.125/.125 | .25/.125/.25 | 0/0/0 | 6841/6883/6893 |
| long | window | 89.3/89.3/89.3 | 82.5/82.5/82.5 | 1/1/1 | 0/.125/.125 | .25/.125/.25 | 0/0/0 | 8939/8981/8991 |
| long | replay_uniform | 21.9/21.9/21.9 | 42.0/42.0/42.0 | 1/1/1 | 0/0/.125 | .125/.25/.25 | 94.5/94.5/96.5 | 12332/12330/12346 |
| long | latent | 129.3/129.3/129.3 | 14.5/14.5/14.5 | 1/1/1 | 0/.125/.125 | .25/.125/.25 | 0/0/0 | 12095/12181/12163 |
| long | latent_capped | 22.9/22.9/22.9 | 14.5/14.5/14.5 | 1/1/1 | 0/.125/.125 | .25/.125/.25 | 1.5/1.5/1.5 | 22103/22124/22127 |
| long | latent_cap2 | 129.3/129.3/129.3 | 23.5/23.5/23.5 | 1/1/1 | 0/.125/.125 | .25/.125/.25 | 0/0/0 | 12046/12072/12095 |
| long | latent_cap1 | 129.3/129.3/129.3 | 45.2/45.2/45.2 | 1/1/1 | 0/.125/.125 | .25/.125/.25 | 0/0/0 | 6577/6560/6592 |
| long | ceiling | 0/0/0 | 0/0/0 | 1/1/1 | 1/1/1 | 1/1/1 | 0/0/0 | 313/313/313 |
| contexts | overwrite | — | 15.9/15.9/15.9 | 1/1/1 | .25/.125/.125 | — | 14.5/14.5/14.5 | 6149/6191/6201 |
| contexts | context | — | 3.2/3.2/3.2 | .9/.9/.9 | .25/.125/.125 | — | 10.5/10.5/10.5 | 58836/58890/58869 |
| contexts | belief | — | 61.5/61.5/61.5 | .775/.775/.775 | 0/.125/.125 | — | 0/0/0 | 6832/6874/6884 |
| contexts | window | — | 78/78/78 | .775/.775/.775 | 0/.125/.125 | — | 1/1/1 | 8799/8841/8851 |
| contexts | replay_uniform | — | 11.0/10.5/12.3 | .775/.775/.675 | 0/0/.125 | — | 13/14.5/13.5 | 12120/12134/12125 |
| contexts | latent | — | 10.6/10.6/10.6 | 1/1/1 | 0/0/0 | — | 1.5/1.5/1.5 | 22485/22471/22522 |
| contexts | latent_capped | — | 26.2/26.2/26.2 | 1/1/1 | 0/0/.25 | — | 3/3/3 | 22563/22585/22668 |
| contexts | latent_cap2 | — | 23.4/23.4/23.4 | 1/1/1 | .25/.25/.25 | — | 1.5/1.5/1.5 | 12048/12025/12058 |
| contexts | latent_cap1 | — | 46.2/46.2/46.2 | .875/.875/.875 | 0/.125/.125 | — | 3/3/3 | 6541/6555/6538 |
| contexts | ceiling | — | 0/0/0 | 1/1/1 | 1/1/1 | — | 0/0/0 | 313/313/313 |

### SF results (N1 needs world, `mix=(0.5,1,2)`, 64 pairs x 192 obs per phase; 2 worlds x 3 seeds)

| arm | task A1/B/A2 | pred A1/B/A2 | B active/src | A2 builds/reuses/switches | drift/context | repl | memory ctx/pairs/log/state | SF cells | SF solve CPU us A1/B/A2 (not citable) |
|---|---|---|---|---|---|---|---|---|---|
| latent_sf | .579/.579/.579 | 1/1/1 | 1/1 | 2/1/2 | ctx switch 1 B, 2 A2; creates1 | 0 | 1→2→2 / 64→128 / 0 / 13,064→24,611→24,726 | 53,248 | 190,725/376,254/376,254 |
| stale_sf | .579/.295/.579 | 1/1/1 | 1/0 | 1/0/0 | context switches 1/2; creates1 | 0 | 2 / 128 / 0 / 19,708 | 53,248 | 197,157 all phases |
| refresh_sf | .579/.579/.579 | 1/1/1 | 1/1 | 3/0/2 | context switches 1/2; creates1 | 0 | 2 / 128 / 0 / 24,611→24,708 | 53,248 | 197,787/384,352/581,100 |
| overwrite_sf | .579/.579/.579 | 1/1/1 | 0/0 | 3/0/0 | overwrite | 0 | 1 / 64 / 0 / 12,749→12,849 | 53,248 | 195,861/382,172/574,161 |
| context_sf | .579/.579/.579 | 1/1/1 | 1/1 | 3/0/0 | TrackedContext | 0→192 | 2 / 96 / 576 / 20,122→32,611 (log 192→576) | 53,248 | 195,892/388,875/585,085 |
| fresh_sf | .157/.579/.157 | 0/0/0 | 0/0 | 1/0/0 | no life obs | 0 | 1 / 0 / 0 / 8,888 | 53,248 | 43,478 once |
| ceiling | .579/.579/.579 | 1/1/1 | marked | 0/0/0 | marked true-rule DP | 0 | 0 | 491,520 | 0 |

All SF arms are deterministic across seeds 0/1/2 (identical per-seed values). `task_score` equals
the marked true-rule `mix` ceiling (.5786, constrained optimum below 1.0) for every learned
adapter that has the current model; `fresh_sf` A1/A2 (0.1571) is below it by 0.4215 >0.2 (but B
happens to score .579 with the same fixed empty-model action because changed dynamics keep needs
alive longer—reported, not a transfer win). `stale_sf` keeps A SF tables while its latent model
predicts B perfectly (prediction 1.0) and drops to .2952 at B, gap .2834 >0.2 versus
`latent_sf`/`refresh_sf`; at A2 stale A tables happen to match A again. `latent_sf` reuses the
cached A bundle on return (`reuses=1`, 2 builds total) whereas `refresh_sf`/`overwrite_sf`/
`context_sf` pay 3 builds over A1/B/A2; context_sf also pays 191.5 replays and larger state.

### Answers to owner questions (short prose)

1. **Integration with I1 and SF.** Latent cause runs as the memory/belief component inside one
   uninterrupted I1 `Resident` (`I0Agent(LatentModel)`), with frozen task-success checks after
   life versus fresh and simple controls; measured task success is floor-like on this 4-task block
   (non-oracle 0 or 0.25, fresh 0, marked ceiling 1.0), so it proves the measurement path but does
   not show a task advantage for latent. VOI stages were not run. In SF, per-cause tables switch
   with the hidden context: `latent_sf` B active context 1 uses source context 1 and returns to
   source 0 at A2 reusing cached tables; `stale_sf` at B keeps source 0 vs active 1 and scores
   .295 vs .579 (gap .283 >0.2) while its active model prediction is 1.0, isolating stale SF
   consequences. Switched/overwritten/context/refresh SF arms all reach the marked `mix` ceiling
   .579 (saturated; not separable on task score) but differ in builds, replays, state and CPU;
   `fresh_sf` is far below at A1/A2 (.157 vs .579) and `ceiling` is marked.
2. **Rare contradictions, long life, many contexts/eviction.** Rare noise .05: latent keeps
   false changes 1.0 with recovery lag 4.5 and rate 1.0, while overwrite/replay_uniform make 7.5/
   7.0 false changes; belief/window detect/return much slower (det 79-80, rec 38-61). Long life
   10,512 ticks: latent recovers A in 14.5 experiences with 0 replays/log, 2 causes/64 pairs/
   12,158 bytes, 0 false changes, while context reaches rec 4.0 only with 120,449 replays and
   276 KB and B adoption only .333; overwrite 93.5 false changes, replay_uniform 95.5 false/5248
   replays. Contexts (6 > cap): cap4 evicts LRU causes (median 1 eviction, old-rule 0.5, aggregate
   labels A:6,C1:3,C2:3) and recovers 5.0 pairs at lag 10.6/rate 1.0; cap2 evicts more (3; old
   1.5; labels A:12,C1:12,C3:6,C4:3), recovers rate 1.0 but lag rises to 23.4; cap1 evicts every
   non-active cause (6; old 2.5; labels include all A/C1..C5), keeps one cause/31 pairs/6.5 KB
   and harms recovery (rate .875, lag 46.2). Context keeps rate .9 at lag 3.2 but pays 2591
   replays/58.9 KB; belief/window only .775 rate at lags 61.5/78; replay_uniform .75 rate/320
   replays; ceiling 0/1.0. Thus eviction hurts recovery lag (and cap1 rate), not always rate at
   cap2/cap4.
3. **Growing CRP prior vs adaptation.** After long use of one context default latent has weight
   10,359 and needs detection lag 129.25 on B; `latent_capped` (weight_cap=32) detects in 22.90
   (106 experiences earlier), and in rare detects in 27.7 vs 62.3 with adoption 1.0 vs .5. So
   the growing prior does slow adaptation after a very long single context but does not block it
   (long recovery lag 14.5). Capping trades noise robustness (long false changes 1.5 vs 0,
   creates 3 vs 1, causes 4/state 22.1 KB vs 2/12.2 KB; rare false 1.5 vs 1.0) and in the
   many-context return it is worse than default (rec lag 26.2 vs 10.6, false 3.0 vs 1.5, since
   default weight is only 243.5 there), so no free fix.
4. **capacity=1.** `lab/skill_latent.py` `_append_cause` now falls back to evicting the active
   cause when capacity=1 instead of `min()` on an empty list; regression
   `test_capacity_one_evicts_active_and_adapts` checks bounded causes, eviction, adaptation and
   that the evicted old rule cannot be selected by one contradiction; `test_weight_cap...` checks
   the new optional cap. Life `latent_cap1` runs without error, stays at <=1 cause, evicts old
   rules (rare labels A:18,B:9; long A:15,B:15; contexts all contexts) and pays recovery lag/rate
   harm above. Default behaviour and all p20c numbers are unchanged.
5. **Task success, fresh and controls.** Every scenario reports frozen task success after life,
   fresh same-component individual with zero life observations, and B task at end of B, separate
   experiences/replays/updates/CPU/memory and per-seed rows, plus all simple controls
   (overwrite/context/window/belief/replay_uniform/ceiling). On this small task block success is
   at the floor (0-0.25) versus ceiling 1.0 and does not separate latent from controls; prediction
   accuracy/unseen and lags do separate, but task-level claims remain unresolved and no
   architecture selection is made. No agent has an oracle; context/phase/noise labels and evicted
   cause labels never reach agents.

## Research validity (after)

| # | Check against the recorded runs |
|---|---|
| 0-1 | Answers the owner questions on this small `val` family: latent as I1 resident component + per-cause SF switching/stale ablation + rare/long/many-context eviction + growing-prior cap + capacity=1 + task/fresh/controls with separated costs. Claim limited to these worlds/schedules/4-task block; SF `mix` is ceiling-saturated (.579), task success is floor-like (0-.25 vs ceiling 1), no architecture/general intelligence/`test` claim. |
| 2-3 | Observation-only boundary held for every learner (no env/rules/phase/noise/context/needed label; `TrueRules` ceiling only marked; evicted labels evaluator post-hoc). Controls: overwrite, W1 context, p20b belief, W2 window, bounded uniform replay, fresh (0 life obs), marked ceiling; latent cap1/cap2/capped ablations; SF stale/refresh/overwrite/context/fresh/ceiling. |
| 4-5 | Difficulty/discrimination: rare noise .05, long 10,512 ticks noise .02, 6 contexts > cap 4/2/1, SF B changed structure; latent recovers but lags/adoption separate; stale SF B gap .283 >0.2; learned SF arms equal ceiling (.579) so ceiling-saturated; task block coarse/floor; same streams/worlds/seeds/tasks for all; experiences/replays/updates/CPU (not citable)/memory/state/archive/SF cells/builds reported apart; fresh frozen 0 life; oracle 0. |
| 6-7 | Held out: 4 `val` worlds (life), 2 `val` worlds (SF), seeds 0/1/2 (360+126 rows), unseen probes, held-out task starts; not new task families or `test`. Per-seed medians/table and JSON rows; deterministic arms repeat across seeds, replay_uniform and world task/eviction variation differ; differences <0.2 inconclusive; small worlds/task block and stale-at-B-catches-up-at-A2 noted. |
| 8-9 | One resident per run, no resets; VOI stage not run (limitation); latent 0 replays/log in life, 2 causes/63 pairs/12-22 KB; context 120,449 replays/276 KB in long, replay_uniform 5248 replays/160 archive entries; SF latent state 13-24.7 KB/53,248 cells vs context 20-32.6 KB/576 log/191.5 replays, overwrite 12.7-12.8 KB. Next smallest tests: registered long-life noise/schedule for capped prior tradeoff, >capacity contexts with SF tables and more held-out weights, and a larger held-out task block to lift task success off the floor; do not run `test` without a registered protocol. |

# lc2: persistent latent-context SF cache, eviction, continuity and long problem solving (`val`, not citable)

New `val` screening on 2026-12-16 (`python:3.13.18-slim`, Python 3.13.18) on the combined
#142-#146 base. Raw JSON stays outside git (`lab/runs/latent-cause3-val.json`, not archived);
command, settings, per-world long-run rows and seeds are in
[latent-cause3-val-manifest.txt](../results/skill/latent-cause3-val-manifest.txt). Existing
results above are unchanged.

## Design

Question: does the latent-cause context mechanism, integrated with the existing resumable
successor-feature (SF) tables, make a resident solve more needs/transition problems at lower
experience/cost than overwrite, W1 context, a fresh individual and the marked ceiling, and does
its state survive eviction and exact save/resume? It differs from p20c/p129b by using persistent
monotonic context ids instead of `id(cause)`, per-context SF cache keys including task,
representation, max level and reward weights, eviction-pruned SF tables, cheap per-cause model
versioning, and a long 10,000+ tick problem-solving comparison on 8 independent `val` worlds
(plus 6-context > capacity runs with SF). Files: `lab/skill_latent.py`,
`lab/skill_latent_life.py`, `lab/skill_sf_i0.py`, `lab/skill_save.py`,
`lab/tests/test_skill_latent*.py`.

Mechanism: one simplest fixed latent-cause agent (`alpha=4`, `noise_prior=0.1`, `odds=9`,
`min_evidence=2`, capacity 4; ablation capacity 2) with persistent `Cause.cid` and a monotone
`_next_id` stored in state; `Cause.version` increments only when a stored exact result changes
(cheap incremental version, no sorting of all observations). SF tables are rebuilt through the
existing #134 mechanism (`skill_sf_i0._model_bundle` + `skill_sf_i0._solve_full` =
`SuccessorSolveSet`), not a new solver. Cache key is `(context_id, task, representation,
max_level, weights)`; when a cause is evicted its cached tables are dropped in the same step
(`sf_prunes`). `skill_save` now whitelists `Cause`, `LatentCauseAgent`, `LatentModel`,
`_EmptyModel`, `_SFManager`, `TrackedContext` and bytearrays; each cached `PlanCache` keeps its
per-context model owner for restored `predict`. Literature: no new external source was fetched
this round; the previously read sources in this document (Gershman/Blei/Niv 2010,
Gershman/Blei 2011, Adams/MacKay 2007) and the SF-I0 document (Barreto et al. 2016/2019
references there) remain the grounding; no new citation is claimed.

Tasks: `long` uses the N1 needs world, 32 pairs, A 10,000 -> B changed structure 512 -> A 512
observations (11,024 experiences, noise 0.02), and evaluates the active SF policy on the
120-tick `mix=(0.5,1,2)` needs task plus 4 depth-4 transition tasks after each phase. `contexts`
uses A,C1..C5,A with 96 observations each (6 contexts > latent capacity 4/2), noise 0.05,
reports post-hoc evicted context labels and pruned SF tables. Arms: `overwrite` (ModelAgent),
`context` (TrackedContext with replay count), `latent` (cap 4), `latent_cap2` (cap 2),
`fresh` (same component with 0 life observations) and marked `ceiling` (true rules, evaluation
only). All learners see only `(item, op, result)`, never phase/rule/change/needed labels; 8
worlds, seed 0; costs are separate (experiences, replays, SF builds/reuses/switches/prunes,
state bytes, memory, CPU—shared test container, not citable).

Criteria fixed before the run: (1) save/resume mid-long-life must match exact state hash and
policy-action hashes for all worlds; (2) evicting a context must leave no cached SF key for its
dead id and recreating it must use a new id; (3) cache must rebuild on task, representation or
weight change and reuse on identical request; (4) latent must be compared on task score,
transition tasks, experiences and cost against overwrite, context, fresh and ceiling; differences
<0.2 are inconclusive; `test` is refused.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: answers whether per-context SF caching with persistent ids is safe (no orphans, cache invalidation, exact resume) and whether latent+SF helps problem solving over overwrite/context/fresh on 8 independent 10k+ tick `val` worlds; worth one small screen (~8 worlds x 6 arms). |
| 1 | Claim only for these N1 needs worlds, 4 depth-4 tasks, 6-context schedule, `mix` weights and 32-pair streams; not architecture selection, general intelligence, `test` or publication. |
| 2 | Observation-only: agents see items/ops/results only; no phase, rules, noise, context or needed labels. `fresh` has 0 observations; `ceiling` is marked oracle. Evicted labels are evaluator post-hoc. `test` refused by evaluate and CLI. |
| 3 | Strong controls: existing overwrite (ModelAgent), W1 context (TrackedContext, replay cost), fresh (0 life experiences), marked true-rule ceiling; latent capacity ablation cap 2; existing SF-I0 resumable solver. |
| 4 | Difficulty: N1 `mix` ceiling is 0.5786 (unsaturated), transition task block is 4 tasks (coarse/floor-like, reported honestly); context/fresh separate, ceiling marked; any difference <0.2 is marked inconclusive. |
| 5 | Fair: same streams, worlds, tasks, ticks, needs task, weights, seeds and evaluation; costs reported separately (experiences, replays, SF builds/reuses/switches/prunes, state bytes, pairs/log, CPU not citable on shared container). |
| 6 | Held out: 8 `val` worlds, seed 0; unseen probe pairs for model prediction; contexts beyond capacity; no `test`, no new task family. |
| 7 | Outcomes: per-world rows and summary medians in JSON; deterministic arms; failures/timeouts none; CPU under shared test-container load marked not citable; differences <0.2 inconclusive. |
| 8 | Lifelong: one manager/agent per run across all phases without reset; persistent ids/versions/counters in state; exact continuation checked at midpoint of the 11,024-tick long run; cost includes SF tables per cached context. |
| 9 | Next smallest discriminator: if latent+SF ties overwrite on needs score, test a changed dynamics/weights schedule where stale SF differs from refreshed and use a larger held-out task block; do not run `test` without a registered protocol. |

## Results on `val`

Run in the `python:3.13.18-slim` gate container on the uncommitted worktree (commit `local`,
dirty `yes`); values are medians over 8 `val` worlds from the report printed by a small script
from the JSON structure (raw JSON not archived). CPU microseconds are from the shared loaded
container and are **not citable**. Differences <0.2 are inconclusive.

### `long` A1/B/A2 (11,024 experiences; tasks = `task_score` / 4 transition tasks)

| arm | phase | task_score | transition | pred | exp | repl | sf b/r/sw | sf prunes | contexts/pairs/log | state bytes | cpu us |
|---|---|---|---|---|---|---|---|---|---|---|---|
| overwrite | A1 | .4381 | .25 | 1.000 | 10000 | 0 | 1/0/0 | 0 | 1/32/0 | 10409 | 8.55 |
| overwrite | B | .4381 | .375 | .984 | 10512 | 0 | 2/0/0 | 0 | 1/32/0 | 10451 | 8.56 |
| overwrite | A2 | .2988 | .125 | 1.000 | 11024 | 0 | 3/0/0 | 0 | 1/32/0 | 10449 | 8.57 |
| context | A1 | .1571 | .25 | 1.000 | 10000 | 193800 | 1/0/0 | 0 | 14.5/175.5/10000 | 270538 | 97.8 |
| context | B | .1595 | .25 | 1.000 | 10512 | 194600 | 2/0/0 | 0 | 16/234/10512 | 293342 | 94.0 |
| context | A2 | .1571 | .125 | 1.000 | 11024 | 212700 | 3/0/0 | 0 | 16/232/11024 | 298385 | 97.5 |
| latent | A1 | .4381 | .25 | 1.000 | 10000 | 0 | 1/0/0 | 0 | 2/54/0 | 15692 | 10.0 |
| latent | B | .4381 | .375 | 1.000 | 10512 | 0 | 2/0/1 | 0 | 3/93.5/0 | 25680 | 10.0 |
| latent | A2 | .4381 | .25 | 1.000 | 11024 | 0 | 2/1/2 | 0 | 3/93.5/0 | 25736 | 10.1 |
| latent cap2 | A1 | .4381 | .25 | 1.000 | 10000 | 0 | 1/0/0 | 0 | 2/54/0 | 15692 | 9.94 |
| latent cap2 | B | .4381 | .375 | 1.000 | 10512 | 0 | 2/0/1 | 0 | 2/64/0 | 20594 | 9.96 |
| latent cap2 | A2 | .4381 | .25 | 1.000 | 11024 | 0 | 2/1/2 | 0 | 2/64/0 | 20628 | 10.0 |
| fresh | A1/B/A2 | .0167 | 0 | 0 | 0 | 0 | 1/0/0 | 0 | 1/0/0 | 8846 | 0 |
| ceiling | A1/B/A2 | .5786 | 1.000 | 1.000 | 0 | 0 | 0/0/0 | 0 | marked | 0 | 0 |

Per-world final `A2` task scores (worlds 0..7): overwrite .579/.579/.019/.017/.017/.579/.582/.017;
context .579/.579/.298/.017/.017/.579/.017/.017; latent .579/.579/.298/.017/.017/.579/.582/.017;
latent_cap2 identical to latent on these cells except world 5 (3 evictions/4 creates/1 SF prune);
fresh .298 (world 0), .017 elsewhere (all life-free); ceiling
.579/.579/.573/.575/.564/.579/.582/.579. Latent vs overwrite final A2 gap is .139
(.4381 vs .2988 < .2, inconclusive); latent vs context .281 (>0.2) and vs fresh .421 (>0.2);
latent vs ceiling gap .140 (<0.2, inconclusive). Transition block is floor-like (0-.5 vs
ceiling 1). Latent has 0 replays, 10-25 KB state vs context 270-298 KB + 194-213k replays;
latent cap2 evicted causes in long (aggregate labels A:6, B:1) yet kept A2 score .4381
(recreation works, no orphan tables).

### `contexts` (6 contexts > capacity, 672 experiences; cap 2 ablation)

| arm | phase | task_score | pred | builds/reuses/switches | SF prunes | contexts/pairs/log | state bytes | evicted labels (8 runs) |
|---|---|---|---|---|---|---|---|---|
| latent (cap 4) | A2 | .4381 | .9219 | 4/3/4.5 | 0 | 3.5/101/0 | 33315 | C1:1, C2:1 |
| latent_cap2 | A2 | .4381 | .9219 | 4/3/3.5 | 1 | 2/64/0 | 20796 | A:3, C1:6, C2:2, C4:1 |
| fresh | A2 | .0167 | 0 | 1/0/0 | 0 | 1/0/0 | 8846 | 0 |
| ceiling | A2 | .5786 | 1.000 | 0/0/0 | 0 | marked | 0 | 0 |

`latent_cap2` starts pruning cached SF tables when contexts exceed capacity (median `sf_prunes=1`
from C3 onward, cache keeps only active ids); evicted labels are evaluator post-hoc from stored
predictions; recreated contexts get new monotone ids (no old cache key reused). Context arm
replays thousands of log entries (C1/A2 medians 89.5/2284) and grows to ~68 KB state in this
672-tick run.

### Continuity and mechanism checks

`evaluate_integrated` ran `_continuity_check` on all 8 long worlds: save mid-life after an SF
bundle was cached, `skill_save.load_exact`, continue both twins to A2; the run reports
`all_mid_hash_match`, `all_state_hash_match` and `all_actions_match` = true (and the focused
mechanism tests in `lab/tests/test_skill_latent*.py` check ids, versions, cache invalidation on
task/representation/weights, pruning of evicted SF tables, bytearray/owner restore and refusal
of `test`). CPU/memory: 0 replays for latent, 2-3 SF builds and 1 reuse per long run; 3-4 builds
in contexts; fresh 1 build; marked ceiling 0.

## Answers to owner questions (short)

1. **Persistent context id.** `Cause.cid` is assigned from the stored monotone `_next_id`;
   save/resume preserves all ids, versions and `_next_id`, and recreated contexts never reuse an
   old id (tests plus continuity check).
2. **Eviction drops SF tables.** Cache entries are keyed by persistent context id and pruned
   on every observe when a cause disappears; `latent_cap2` contexts reports `sf_prunes=1` and no
   orphan cache key remains; long evictions/recreations still recover A2.
3. **Cheap model versioning.** `Cause.version` increments only when a stored result changes (no
   sorting of all observations); cache compares the integer version; tests verify equal repeats
   do not bump and changed results do.
4. **Cache key.** `(context id, task, representation, max_level, weights)`; changing any of
   task/representation/weights rebuilds (tested), identical request reuses; GPI policy rebuilt
   for weights.
5. **Reuse #134 resumable SF.** `_SFManager._build` calls `skill_sf_i0._model_bundle` and
   `skill_sf_i0._solve_full` (`SuccessorSolveSet`) instead of a second solver; `skill_save`
   supports the resulting state including bytearrays and per-context PlanCache owners.
6. **More contexts than capacity with SF.** `contexts` runs 6 contexts > cap 4/2; post-hoc
   eviction labels are reported (cap 2: A:3, C1:6, C2:2, C4:1), SF tables are pruned and
   recreated with new ids; A2 task score remains .4381 for both capacities.
7. **Exact save/resume.** Mid-long-life save/load of the whole manager (latent causes/ids/
   versions/counters + SF cache tables/policies + weights/task keys) matched exact state hash
   immediately and semantic state hash plus policy-action hashes after continuation for all 8
   long worlds.
8. **Problem-solving comparison.** Main measured task is the N1 needs `mix` problem (plus
   coarse 4-task transition block), 8 independent worlds, 11,024 experiences (>10k ticks).
   Latent .4381 vs overwrite .2988 (median gap .139 <0.2, inconclusive) and .4381 vs context
   .1571 / fresh .0167 (gaps >0.2) on final long A2; latent vs ceiling .5786 gap .140 is <0.2
   and inconclusive; transition block is floor-like. Latent avoids context's ~200k replays and
   10x state size but costs more CPU/state bytes than overwrite; no universal superiority is
   claimed.

## Research validity (after)

| # | Check against the recorded runs |
|---|---|
| 0-1 | Answers the bounded questions: persistent ids/version/cache/eviction/continuity mechanisms hold, and on final long A2 latent+SF scores .4381 vs overwrite .2988 (gap .139 <0.2, inconclusive) and exceeds context .1571 / fresh .0167 (gaps >0.2), with latent vs ceiling gap .140 also inconclusive; transition block is floor-like. Limited to 8 `val` worlds, seed 0, these tasks/streams; not architecture selection, general intelligence, `test` or publication. |
| 2-3 | Observation-only held for every learner; `fresh` 0 life observations; `ceiling` marked true-rule oracle; evicted labels evaluator post-hoc; `test` refused. Strong controls: overwrite, W1 context with replay count, fresh, marked ceiling; capacity ablation cap 2; existing resumable SF. |
| 4-5 | Difficulty: N1 ceiling .5786 unsaturated, latent A2 .4381 (overwrite A1/B .4381, A2 .2988), context .1571, fresh .0167; differences <0.2 marked inconclusive; 4-task transition block coarse/floor-like reported honestly. Same streams/tasks/worlds/seeds for all; experiences, replays, builds/reuses/switches/prunes, state bytes, pairs/log, CPU (shared load, not citable) separated; fresh 0 experiences, oracle 0. |
| 6-7 | Held out: 8 `val` worlds, seed 0 (all arms deterministic; no model-seed variation measured), 6 contexts > capacity, unseen probe pairs; no `test`/new task family. Per-world long rows in manifest/doc, per-world/per-phase rows in JSON (not archived); no timeouts/missing rows; differences <0.2 inconclusive. |
| 8-9 | One manager per run without reset; midpoint save/resume exact for 8/8 long worlds; latent 0 replays, 2-3 SF builds/1 reuse, 15-26 KB long state vs context 270-298 KB and ~200k replays; contexts cap2 shows prunes/evictions. Next smallest: changed dynamics/weights schedule separating stale/refreshed SF and a larger held-out task block; do not run `test` without a registered protocol. |

# lcsf: context SF cache + resumable budgeted SF job, bounded task/weight cache, switch task family (`val`, not citable)

Round 2026-12-16. New `val` screening with no experiment registered; `test` is refused.
Existing results above are unchanged. It follows the lc2 stale/weights/schedule note and the
sf2 non-saturated-task note.

## Design (registered before the run)

Question: can the latent-context SF cache reuse the genuinely resumable `BudgetSFJob` stepwise
inside a per-tick node budget (decision never blocked), bound its memory across many tasks and
reward weights inside one context, avoid recomputing consequence predictions when only need
weights change, terminate under frequent knowledge changes without restart looping, and run on a
task family where the simple strong controls (`weighted_plan`, `replan`) do not reach the marked
optimum? It differs from p20c/lc2 in `docs/experiments/screening-latent-cause.md` (synchronous
`_solve_full`, unbounded task/weight entries, no restart-progress mechanism, saturated task) and
from sf2 in `docs/experiments/screening-sf-i0.md` (fallback base task, no cache/weight split).

Literature: no new external source was fetched in this round. No new paper quote is claimed;
the existing grounding in this document (Gershman/Blei/Niv 2010, Gershman/Blei 2011,
Adams/MacKay 2007) and in `screening-sf-i0.md` (Barreto et al. 2016/2019, actually read in
earlier rounds as recorded there) remains for the reused mechanisms (CRP causes, SF/GPI).

One simplest mechanism, no new solver: `_SFManager` (in `lab/skill_latent_life.py`) caches
consequence tables by `(persistent context id, task, representation, max_level)` and keeps a
bounded per-entry LRU policy map by reward weights; `_build`/cache jobs use the existing
`BudgetSFJob` (prep -> states -> base actions -> `SuccessorSolveSet` -> `GPISolve`) stepped by
`advance(budget)`/`bundle(budget)`, with job state serialized as plain save-whitelisted data.
A weight-only change updates job weights or runs only resumable `GPISolve` on existing tables.
LRU caps: consequence entries 4, policy weights per entry 4. Model-version changes restart an
unfinished job at most `restart_limit=2`; then the current job is allowed to finish as a marked
approximation, and a ready stale entry refreshes only after `settle_ticks=4` stable ticks (also a
global burst cap on starts); a cheap weight-aware fallback answers while pending. `local_sf` is
the existing `TruncatedLocalPolicy` (horizon 8) measured for quality vs memory against full SF.
Task family: N1 needs task (`needs_task`) with a hidden need-weight schedule alternating
`W_BEFORE=(0,1,0)` and `W_AFTER=(0,0,1)` every `period=4` ticks over 240 ticks, level 2; the
learner sees only its features, actions and scalar reward; `oracle` is a marked privileged
true-rule finite-horizon DP with the known schedule (evaluation only). Controls: existing
`weighted_plan` (need-aware deadline), `replan` (from-scratch DP on detected weight change),
pre-solved `full_sf` (existing SF GPI), `local_sf`, `lcsf` (budgeted cache manager) and marked
`oracle`. Settings fixed before the run: `val` worlds 0-3, seeds 0-1, practice 96 pairs,
240 ticks, `max_level=2`, per-tick budget 512, period 4, cache caps 4/4, `test` refused.
Criteria fixed before the run: (1) mechanism checks all hold on every check world
(`decision_ok`, per-tick nodes <= budget, equal policy to unlimited solve, consequence
recomputations on weight-only change = 0, LRU task/weight bounds + evictions > 0); (2)
frequent knowledge changes: job finishes within the 8000-step limit, restarts <= 2, at least one
forced approximation, per-tick nodes <= budget; (3) task family: marked `oracle` is not a floor
(`oracle > 0.2`) and `oracle - max(weighted_plan, replan) >= 0.2` on the median over worlds and
seeds; differences < 0.2 are inconclusive; (4) local vs full quality gap is compared with the
0.2 rule and memory cells ratio reported; local SF continues only if quality gap < 0.2.
Decisions changed by the outcome: if (3) fails, the family is not used for the next big
experiment; if (4) shows a >= 0.2 loss, do not keep local SF; if (1)-(2) fail, reject the
budgeted-cache/progress integration; a negative result is valid. Per-world/per-seed rows and
separate experiences/replays/updates/CPU/memory are reported; shared-container timings are not
citable.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: settles whether the latent-context cache can use the existing resumable `BudgetSFJob` per tick without blocking decisions, whether task/weight memory can be bounded and weight-only changes can reuse consequence tables, whether frequent knowledge changes terminate, and whether a non-saturated hidden-switch task family separates simple strong controls from the marked ceiling; needed before a larger integrated experiment. |
| 1 | Claim limited to this 8-bit N1 `val` family (4 worlds, seeds 0-1), fixed hidden 4-tick weight alternation, 240 ticks, level 2, one learned model from 96 clean observations and the 0.2 rule. Does not show general intelligence, `test`, architecture selection, new feature discovery or a lifelong stream beyond these checks. |
| 2 | Observation-only: learners see item/levels/actions and scalar reward only; no phase/schedule/change tick/rule labels; marked `oracle` is privileged true-rule scheduled DP (evaluation only, `privileged=true`); `test` refused in API and CLI. |
| 3 | Strong controls: existing `weighted_plan` (need-aware deadline), from-scratch `replan` DP, pre-solved `full_sf` GPI, existing `local_sf` truncated horizon-8 policy, budgeted `lcsf`, plus marked `oracle`; all share worlds, practice observations, task, weights schedule, ticks and budget; mechanism checks compare to unlimited solve and use LRU caps separately. |
| 4 | Difficulty/ceiling: `oracle` is below 1 (0.5) but above floor and separates the strong controls by >= 0.2 at period 4 (pilot selection before registration showed period 2 controls near zero/floor-like and periods >= 6 saturated; period 4 keeps controls nonzero and gap .246); any difference < 0.2 is inconclusive, so tied learned arms are not ranked. |
| 5 | Fairness/costs: same 96 practice observations and frozen model for learned arms, same per-tick budget and schedule; experiences, replays, model updates, weight changes, consequence/policy builds, solve nodes, memory cells/cache entries (full vs local), and CPU (solve/policy/revalue/act; shared container, not citable) are separate. |
| 6 | Generalization: held out are `val` worlds 0-3, seeds 0-1, unseen task starts/probes implicit in the N1 task generator; no `test`, no new world family; task family adds only a hidden reward-weight schedule. |
| 7 | Outcomes/uncertainty: per-world/per-seed rows and per-seed summary in JSON; deterministic learned arms repeat across seeds except timing fields; all runs finish; timings under shared container load are not citable; peak memory cells reported, not isolated RSS. |
| 8 | Lifelong cost: one manager/stream per run without resets, persistent cache entries with LRU and job state; limits: lcsf budget run has 240 ticks, while standalone mechanism checks cover multi-thousand-tick budget/partial-save and frequent-change completion; no full I0 task stream. |
| 9 | Next smallest test: if this family is used for the next big experiment, add a predictive weight-change learner or longer adaptation horizon so SF/GPI can approach the marked scheduled ceiling; otherwise keep the working budgeted-cache/LRU/local-memory pieces and do not run `test`. |

## Results on `val`

Run 2026-12-16 in the fast-gate `python:3.13.18-slim` container on the working tree
(`commit=local`, `dirty=yes`; no commit, not citable); values are from the report JSON
(summary/calibration/mechanism/checks) produced by the command and extraction script in
[lcsf-val-manifest.txt](../results/skill/lcsf-val-manifest.txt). Medians over seeds 0-1 of
per-seed means over `val` worlds 0-3 (8 rows per arm), 96 practice observations, 240 ticks,
`max_level=2`, per-tick budget 512, hidden weights alternate `(0,1,0)`/`(0,0,1)` every 4 ticks,
`replays=0`, `unknown=0`, `deferred=0`, `experiences=96` (`oracle=0`), `model_updates=96`
(`oracle=0`), weight/tracker changes 59. CPU microseconds are shared-container timings and are
**not citable**.

| arm | score | alive | failures | refills | memory cells | memory bytes | table cells | local cells | consequence builds | policy builds | solve nodes | sf used ticks | fallback ticks | revalue cells | act CPU us (not citable) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| weighted_plan | .2542 | .0042 | 120.25 | 119.5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | ~8.2 ms |
| replan | .2542 | .0042 | 120.0 | 119.75 | 552960 | 63684.8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 16797312 | ~4.5 s |
| full_sf | .2542 | .0042 | 120.25 | 119.5 | 29952 | 343109.5 | 29952 | 0 | 1 | 60 | 0 | 240 | 0 | 135936 | ~1.28 s |
| local_sf | .2542 | .0042 | 120.25 | 119.5 | 4.5 | 55175.0 | 0 | 4.5 | 0 | 0 | 0 | 240 | 0 | 0 | ~18.9 ms |
| lcsf | .2542 | .0042 | 120.25 | 119.5 | 8640.0 | 367183.3 | 7488 | 0 | 1 | 0.5 | 106730.25 | 31 | 209 | 1152 | ~832 ms |
| oracle (marked) | .5000 | .0042 | 120.0 | 119.75 | 552960 | 611629.5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | ~6.4 ms |

Values are from the r2 rerun on 2026-12-16 with `workers=2` (parallel `val` worlds 0-3 as
separate processes), same settings as registered above; all JSON-derived. The r2 fixes are:
inactive-context jobs stay suspended in `advance` (never stepped with the active model),
`bundle` passes the remaining combined prep+GPI budget, selecting a previously used weight
keeps its cached policy, synchronous paths are explicit diagnostics only (`_diagnostic_sync_build`,
`_diagnostic_solve_full`, `diagnostic_sync` marker/counter; zero calls in the tick-budget
decision path), and approximate completions carry `approximate=true, exact=false, current=false`
and are not used as exact predictions or counted as SF usage.

`memory_bytes` is the whole serialized structure size (pickle protocol 4): full_sf =
shared nexts/features/actions + full tables + policy (343,109.5 B); local_sf = the entire
`TruncatedLocalPolicy` object including nexts/features/actions/weights/cache (55,175.0 B,
ratio .1608 = 6.22x smaller, 83.9% fewer bytes); replan/oracle = shared + all layers
(63,684.8 B / 611,629.5 B); lcsf = whole manager state including latent model and cache
(367,183.3 B); weighted_plan stores 0. Cell counts are still reported separately: local 4.5 vs
full 29,952 cells (ratio .00015), so the whole-structure byte comparison is much less extreme
than cells alone and is the number used for the memory conclusion. Local work is 15,344 simulated
steps with 240 calls. Model fit CPU is ~10.5 ms for non-oracle arms; lcsf per-tick nodes mean
444.7 and max 512 (combined max 512), `cache_entries=1`, `cache_weights=0.5`,
`cache_evictions=0`, `fallback_requests=209`, `solve_nodes=106730.25`,
`solve_cpu_us=809035.4`, `policy_cpu_us=4387.5` (not citable, parallel/shared container).

SF usage vs fallback is measured explicitly: full_sf and local_sf use their SF/local policy on
240/240 ticks; the lcsf arm used exact SF on only **31/240 ticks (12.9%)** and the weight-aware
fallback on **209/240 ticks (87.1%)** (`sf_used_ticks=31`, `fallback_ticks=209`; per-seed rows
identical). Therefore the lcsf score .2542 is a fallback-dominated result and is **not**
attributed to SF; it happens to equal weighted_plan .2542. Reusing cached policies on
re-selected weights reduced lcsf policy builds to median 0.5 per run and allowed the 31 exact
SF ticks; `consequence_builds=1` still shows one consequence bundle per run within budget.
All learned arms have identical per-seed/per-world scores: .2541667 on every world 0-3 and both
seeds; `oracle` .5 on every world/seed (`privileged=true`, ceiling marked). The marked `oracle`
is not a floor (0.5 > 0.2) and not 1; calibration: `oracle_minus_best_control = .2458 >= 0.2`,
`ceiling_separates_controls=true`, `ceiling_saturated=false`, `floor=false`; every learned arm
is -0.2458 below the oracle (>0.2), and all learned-arm differences are 0 (<0.2, inconclusive,
no superiority claim between weighted_plan/replan/full_sf/local_sf/lcsf).

### Mechanism checks (per check world, JSON `checks`/`mechanism`)

All registered mechanism flags are true on all 4 check worlds: `decision_ok`, `budget_ok`
(per-tick nodes <= 32 in the standalone check, and <= 512 in the lcsf run), `equal_policy` (the
budgeted finish equals the unlimited `_solve_full` policy), `same_tables` and `same_cache`
(weight-only change reused the consequence objects), `task_ok` and `weight_ok` (LRU bounds held
with evictions > 0), `progress_terminated`, `progress_budget_ok` and `progress_restarts_bounded`
(restarts <= 2). `revalue_consequence_recomputed_max = 0`: a weight-only change recomputed only
the GPI policy, never the consequence bundle; the lcsf run has `consequence_builds=1` while
median `policy_builds=0.5` (some worlds built/cached a policy) and `full_sf` has
`consequence_builds=1` with `policy_builds=60`. Bounded check (cache caps 2/2 in the check)
reports task entries <= 2, weight policies <= 2, task and weight evictions = 2, and the manager
default caps are 4 entries / 4 weights; re-selecting a cached weight reuses the old policy
object without recomputation. Frequent-change check forced at least one approximate completion
(`progress_forced_finishes_min = 1`), kept restarts = 2 and finished within the 8000-step limit;
the approximate bundle is marked `approximate=true, exact=false, current=false` and is not used
as an exact prediction. Regression tests also cover inactive-context suspension, combined
prep+GPI budget with remaining budget, partial stepwise job save/resume exactness, diagnostic
sync markers, SF-vs-fallback tick counts, whole-structure bytes and parallel-world execution.
`test` is refused by `evaluate_lcsf` and the CLI; all local/unit tests cover the stepwise budget,
cache LRU, weight-only recomputation count and frequent-change termination.

### Answers to owner questions (short)

1. **Stepwise `BudgetSFJob` in the context cache.** `_SFManager` no longer calls `_solve_full`
   synchronously: job steps use `BudgetSFJob` stepped by `advance(budget)`/`bundle(budget)`
   with save-whitelisted job state; every tick returns a decision while nodes stay within the
   combined per-tick budget (remaining budget passed to GPI). `advance` only steps the ACTIVE
   context and suspends inactive jobs; the standalone check equals the unlimited policy
   exactly. Synchronous builds are explicit diagnostics only (`_diagnostic_sync_build`,
   `_diagnostic_solve_full`, `diagnostic_sync` marker/counter; zero calls in the tick-budget
   decision path).
2. **Bounded memory for many tasks and weights.** Consequence tables are cached by
   `(context, task, representation, max_level)` with an LRU cap (default 4) and policies by
   weight inside the entry with an LRU cap (default 4), with counters and eviction; check with
   caps 2/2 evicts both tasks and weights while keeping entries <= caps (unit test also checks
   this).
3. **Weight change != consequence recomputation.** Tables and transition cache are shared
   across weights; changing weights only runs resumable `GPISolve` (policy job) or updates the
   pending job's weights; re-selecting a cached weight reuses its policy object. Check rows
   have zero consequence recomputations; lcsf/full_sf policy builds grow with weight changes
   while `consequence_builds` stays 1.
4. **Frequent knowledge changes cannot loop forever.** Restarts are capped at 2 and a stable
   refresh requires `settle_ticks=4`; after the cap the current job finishes as a marked
   approximation (`forced_finishes`, `approximate_completions`) and a global burst cap limits
   new starts. The check and unit test terminate within the limit with restarts <= 2 and forced
   approximations recorded, never exceeding the per-tick budget; approximate completions are
   marked `approximate=true, exact=false, current=false` and not used as exact predictions.
5. **Task family where simple strong controls do not reach the optimum.** The hidden 4-tick
   alternating weight family gives weighted_plan and replan .2542 versus marked true-rule oracle
   .5 (gap .2458 >= .2, oracle not floor and <1); the ceiling is marked privileged and the
   family is not saturated. All learned arms tie on this family (inconclusive); lcsf used exact
   SF on only 31/240 ticks and fallback on 209/240, so its .2542 score is fallback-dominated and
   not attributed to SF; no SF advantage is shown.
6. **Local SF memory vs quality.** Local truncated SF (horizon 8, 4.5 cached action cells, 240
   calls, 15344 simulated steps) matches full SF quality on this family (.2542 vs .2542, gap 0
   < 0.2) with whole-structure bytes 55,175 B vs full 343,109.5 B (ratio .1608, 83.9% fewer
   bytes; cells ratio 4.5/29,952 = .00015). The registered criterion says continue local SF
   when quality loss < 0.2, with the caveat that both are below the oracle ceiling so this is
   no-loss/memory evidence, not a quality win; lcsf whole manager state is 367,183.3 B.

### Research validity (after)

| # | Check against the recorded run |
|---|---|
| 0-1 | Answers all six scope questions with mechanism checks and a non-saturated `val` task family; limited to 4 worlds, seeds 0-1, 240 ticks, level 2, hidden 4-tick weights and the 0.2 rule; no `test`, general intelligence, architecture selection or publication claim. |
| 2-3 | Observation-only boundary held (only items/levels/actions/scalar reward; no schedule/phase/rule label in learners); `oracle` is marked privileged and not a learner; `test` refused; strong controls weighted_plan, replan, full_sf, local_sf, lcsf and marked oracle share worlds, practice stream, task, budget and schedule; weight-only reuse checked against consequence build counts and identical tables/cache. |
| 4-5 | Ceiling non-saturated: oracle .5 (not 1, not floor), best control .2542, gap .2458 >= .2; learned-arm ties (<.2) are inconclusive and not ranked; experiences 96 (oracle 0), replays 0, model updates 96, weight changes 59, consequence/policy builds, solve nodes, memory/table/local/cache cells and CPU fields reported separately; timing values are shared-container and not citable. |
| 6-7 | Held out: `val` worlds 0-3, seeds 0-1, per-world/per-seed rows and per-seed summary in JSON; deterministic scores across seeds/worlds here; parallel world workers=2; no timeouts/missing rows; SF-vs-fallback ticks measured (lcsf 31 exact SF / 209 fallback; fallback score not attributed to SF); memory compared both as cells and whole-structure bytes. |
| 8-9 | One manager/stream per run without resets; inactive-context jobs suspended, budgeted job state save/resume exact in unit test, frequent changes terminate with capped restarts/forced approximation, approximations marked exact/current=false; lcsf used exact SF only 31/240 ticks and did not beat weighted_plan. Limitation: dirty working tree (no commit), short 240-tick lcsf run, hidden schedule oracle privileged. Next smallest test: use this family for the next big experiment with a predictive weight learner or longer horizon if SF is to approach the marked ceiling; otherwise keep the budgeted-cache/LRU/local-memory pieces; never tune on `test`. |
