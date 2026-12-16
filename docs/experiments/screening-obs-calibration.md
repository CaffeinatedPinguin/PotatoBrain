# OBS calibration: stable-baseline CUSUM and more independent worlds (ob2)

New section; existing results, thresholds, commands and manifests in
[screening-obs005.md](screening-obs005.md), [obs-merge-manifest.txt](../results/obs-merge-manifest.txt)
and [obs005-detectors-manifest.txt](../results/obs005-detectors-manifest.txt) are unchanged.
Screening on `train`/`val` only, not citable; `test` is refused by the trace generator.
Module: `lab/obs_analyst.py` (`--calibration`, `calibration_report`,
`baseline_mode="window_median"`); tests: `lab/tests/test_obs_analyst.py`.
Raw traces and JSON stay in git-ignored `lab/runs/`; manifest:
[obs-calibration-manifest.txt](../results/obs-calibration-manifest.txt).

## Design (registered before the run)

**Question.** Does CUSUM with a stable baseline fixed before the run and many more independent
change-free worlds detect real I0 rule changes with useful delay/sensitivity at a controlled
false-alarm rate, compared with our current CUSUM as the strong control?

**Difference from existing experiments.** The p126b/m140 detector comparison
(`detector_report` in `lab/obs_analyst.py`, `screening-obs005.md`,
`obs005-detectors-manifest.txt`, `obs-merge-manifest.txt`) used the existing CUSUM with a
10-sample baseline (`baseline_windows=1`), 10 unique change-free `val` trajectories and only 3
changed `val` seeds in one world, and its CUSUM threshold hit the grid cap 30.0. This pilot keeps
that code path and all old results untouched; it adds a new certification/calibration report with
a larger fixed size, a stable baseline, a wider pre-registered grid and per-world changed rows.

**Sources read for this section (no Web Search).**

- Killick, R., Fearnhead, P., Eckley, I. A. (2012), "Optimal detection of changepoints with a
  linear computational cost", *JASA* 107(500):1590-1598, arXiv:1101.1438.
  Read [abs](https://arxiv.org/abs/1101.1438) and full text at
  [ar5iv](https://ar5iv.labs.arxiv.org/html/1101.1438): the paper minimises a penalised segment
  cost `sum C(y_{tau_{i-1}+1:tau_i}) + beta f(m)` (Eqs. 1 and 3); PELT (Algorithm 2) is optimal
  partitioning with pruning `R_{tau*+1} = {tau in R_{tau*} U {tau*} : F(tau) + C(y_{tau+1:tau*})
  + K <= F(tau*)}` for linear penalties, exact for the chosen cost/penalty, and expected linear
  only under mild conditions (e.g. linear penalty, independent segments, number of changepoints
  growing with `n`). It is an **offline** multiple-change method, not an online alert.
- CUSUM tabular equations: Page (1954), "Continuous Inspection Schemes", *Biometrika* 41(1-2),
  100-115, [DOI](https://doi.org/10.1093/biomet/41.1-2.100); equations and the rule of thumb
  `k` = half the shift read at the
  [NIST/SEMATECH e-Handbook 6.3.2.3](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm):
  `S_hi(i)=max(0, S_hi(i-1)+x_i-mu0-k)`, `S_lo(i)=max(0, S_lo(i-1)+mu0-k-x_i)`, alarm above `h`.

**One simplest mechanism chosen.** Reuse the existing two-sided standardized tabular CUSUM
(`_cusum_extracted`, `cusum_detect`) and add only an optional robust baseline mode
`baseline_mode="window_median"`: the baseline is the fixed warm-up prefix of
`baseline_windows=4` windows (`4 * 10 = 40` samples per signal), excluded from monitoring before
the run; the baseline center is the **median of the baseline window means** instead of the mean of
the first 10 samples, the scale is the pooled standard deviation around that center with the
existing floor `0.1`, and allowance `k=0.5` sigma and per-sample two-sided CUSUM are unchanged.
Categorical surprise encoding (`-ln p_base`) and the 20-tick same-signal aggregation are reused
unchanged. No second CUSUM implementation and no new detector family are added.

**Strong control.** Our current CUSUM on main: `baseline_mode="mean"` (mean/std of the first
`baseline_windows=1` window = 10 samples), allowance `0.5`, and threshold `30.0` (the train-selected
value recorded in `docs/results/obs-merge-manifest.txt`, not re-tuned after any new result). Both
methods see the same extracted resident evidence, window 10 and aggregation gap 20; evaluator
records are ignored by the analyst and never enter detection.

**Pre-registered size, splits and criteria.**

- Threshold selection uses only `train` change-free runs: worlds 0-3 x seeds 0,1,2 = 12 runs
  (same existing train set; unique behavioral signatures deduplicated by `_behavior_signature`).
- Change-free `val` evaluation: worlds 0-19 x seed 0 = **20 runs** (fixed before the run; one
  seed per world so the 20 rows are independent worlds). Duplicate signatures, if any, are marked
  `duplicate_of` and excluded from rate sums/intervals; all 20 rows are reported.
- Changed `val` evaluation: worlds 0-9 x seed 0 = 10 runs (one per world), registered I0 long
  protocol (`learn=32`, task counts A/B/A2 = 120/120/160, `changed=2`), change ticks from the
  trace. Relevant signals are `prediction_quality` and `skill_success`; `environment` remains a
  marked resampling-artifact/ceiling signal excluded from direct-change labels;
  `action_distribution` is reported but not counted as direct change detection. Only the first
  change (A -> B) is scored (the A2 return is not separately scored, as in the existing protocol).
  Per world we report false-alarm events before the first change, detected/missed relevant
  signals, sensitivity = detected relevant signals / 2, and delay ticks = first detected relevant
  event end minus the change tick (`null` if none).
- CUSUM grid fixed before the run: `4, 6, 8, 10, 12, 16, 20, 24, 30, 40, 50, 60, 80, 100` (wider
  than the old cap 30). Threshold rule fixed before the run: smallest grid point whose pooled
  unique-trajectory aggregated event rate on the 12 train change-free runs is `<= 2.0` events per
  1000 ticks, else the last grid point. The same rule selects the stable-baseline threshold; the
  control stays at its recorded `30.0`.
- False-alarm rates are aggregated events per 1000 ticks, with a 2000-resample run-level bootstrap
  95% percentile interval (seed 0) over unique trajectories; per-world rows also show events and
  ticks. Differences `< 0.2` are inconclusive; a negative result is valid.
- PELT trigger fixed before the run: add offline PELT only if the calibrated stable-baseline CUSUM
  (at its train-selected threshold) has per-world sensitivity `< 0.5` in at least half of the 10
  changed worlds **or** misses `skill_success` in at least half of them. Otherwise PELT stays
  deferred with the reason recorded. If triggered, implement our own small offline PELT from
  Algorithm 2 in `lab/obs_analyst.py`, test it on synthetic data with known change points, and
  report it as a historical/offline tool, not an online replacement.
- Experiences/updates/predictions and CPU/memory are reported separately per world/seed; replays
  are 0; timings are not citable under parallel load and peak RSS is a shared process high-water
  mark.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: will a stable pre-registered warm-up/median baseline plus 20 independent change-free worlds and 10 changed worlds give a trustworthy per-world sensitivity/delay/false-alarm estimate for CUSUM, and decide whether offline PELT is still needed? Cost: 12 short train + 20 change-free val + 10 changed val I0 traces (one pass, stdlib only), worth it because prior n was 10 unique trajectories/3 changed seeds and CUSUM sat at its grid cap. |
| 1 | Claim/limits: supports per-world CUSUM behavior on fixed I0 `val` rule changes and change-free worlds, with intervals, threshold selection on `train` and a negative/positive result; does not show general intelligence, causality/intention, calibrated probability, transfer to other task families, or any `test` result. |
| 2 | Shortcuts/leakage: detectors read resident events only (evaluator snapshots ignored); change ticks/affected signals are used only after detection to score delay/sensitivity; thresholds use `train` change-free runs only; each run has fresh baseline/state; no oracle in the agent; `test` refused before output. |
| 3 | Controls: our current CUSUM (`baseline_windows=1`, mean baseline, recorded threshold 30.0) on the identical evidence/window/aggregation; same grid rule on train for the stable method; per-world negative/change runs; no new model or oracle. |
| 4 | Discriminating difficulty: 20 independent worlds and 10 changed worlds reduce small-n noise vs 10/3, but 10 changed worlds may still floor/ceil detection; differences `< 0.2` inconclusive; no capability ceiling claim. |
| 5 | Fair comparison: same resident evidence, window 10, allowance 0.5, aggregation gap 20 and train-only selection target; same data/trace generator for both methods; experiences/updates/predictions, CPU and shared RSS reported apart; timings not citable. |
| 6 | Generalization: `val` worlds 0-19 change-free and `val` worlds 0-9 changed, seed 0, one I0 task family; `train` worlds 0-3 seeds 0-2 only for threshold selection; no `test`, no new task family. |
| 7 | Outcomes/uncertainty: per-world rows for all 20 change-free and 10 changed runs (seed, ticks, events/rate, detected/missed, sensitivity, delay, false alarms), duplicate flags, bootstrap intervals over unique trajectories; not only aggregates. |
| 8 | Lifelong/cost: one I0 resident per run without reset; experiences/delivered/updates/predictions, trace bytes and CPU per row; replays 0; process peak RSS is a shared high-water mark; detector adds 0 resident experiences/replays/updates. |
| 9 | Next experiment: if triggered, compare offline PELT segmentation on the same changed `val` worlds; otherwise keep the stable online calibration and defer PELT; smallest follow-up is one new task family or a held-out changed-world set, not tuning on `test`. |

## Results on train/val (2026-12-15 run)

Run in Docker `python:3.13.18-slim` (`--network none`, `PYTHONDONTWRITEBYTECODE=1`) through the
`calibration_report` path, **dirty worktree commit 548269b** (not committed this round; pilot, not
final proof); JSON 45 452 bytes, sha256 `c13bf86c...d863765`; full per-world raw rows in
[obs-calibration-manifest.txt](../results/obs-calibration-manifest.txt). Timings are under
parallel suite/load and not citable; peak RSS is a shared process high-water mark. All values
below were rendered from the JSON, not memory. `test` was never used; existing results/thresholds
above are unchanged.

**Train threshold selection** (12 change-free `train` runs, world 0-3 x seeds 0,1,2; 8337 ticks,
12 unique trajectories; target <= 2.0 aggregated events/1000 ticks). Stable baseline
(`window_median`, `baseline_windows=4`, 40-sample warm-up) selected threshold **16.0** (13 events,
1.559/1000; action_distribution 12, skill_success 1); grid candidates 4:37, 6:25, 8:22, 10:19,
12:17, 16:13, 20:13, 24:12, 30:11, 40:11, 50:10, 60:10, 80:10, 100:9 events. Control (mean,
`baseline_windows=1`, fixed recorded threshold 30.0) had 22 train events, 2.639/1000 (action 9,
skill 13).

**Change-free `val`** (20 worlds x seed 0 = 20 unique runs, 12 997 ticks, fixed size before run;
run-level bootstrap 95% over unique trajectories):

| method | threshold | raw alerts | events | rate/1000 | CI95 | action / env / pred / skill events |
|---|---|---|---|---|---|---|
| stable | 16.0 | 171 | 23 | 1.770 | [1.010, 2.652] | 22 / 0 / 0 / 1 |
| control | 30.0 | 306 | 23 | 1.770 | [1.371, 2.170] | 17 / 0 / 0 / 6 |

Per-world change-free rows (replays 0, duplicate_of null in all 20; experiences/delivered = lived;
full experiences, updates, predictions, trace bytes, CPU and signal counts are in the manifest):

| world | ticks | records | lived/delivered | updates | predictions | stable events (raw) | control events (raw) |
|---|---|---|---|---|---|---|---|
| 0 | 612 | 22159 | 516/516 | 429 | 21062 | 0 (0) | 1 (29) |
| 1 | 638 | 24993 | 525/525 | 407 | 23861 | 2 (30) | 2 (66) |
| 2 | 653 | 27245 | 520/520 | 397 | 26103 | 0 (0) | 1 (6) |
| 3 | 630 | 24330 | 519/519 | 422 | 23212 | 0 (0) | 2 (29) |
| 4 | 643 | 26489 | 522/522 | 400 | 25355 | 1 (12) | 1 (25) |
| 5 | 644 | 26344 | 519/519 | 409 | 25212 | 1 (22) | 1 (7) |
| 6 | 614 | 23311 | 514/514 | 397 | 22214 | 1 (2) | 1 (5) |
| 7 | 653 | 25484 | 531/531 | 409 | 24331 | 2 (8) | 1 (4) |
| 8 | 642 | 26130 | 523/523 | 431 | 24996 | 1 (1) | 2 (7) |
| 9 | 633 | 23906 | 535/535 | 421 | 22769 | 3 (9) | 1 (4) |
| 10 | 629 | 24364 | 515/515 | 402 | 23251 | 1 (1) | 0 (0) |
| 11 | 706 | 34445 | 511/511 | 405 | 33259 | 2 (30) | 1 (20) |
| 12 | 679 | 31128 | 512/512 | 411 | 29968 | 1 (15) | 1 (11) |
| 13 | 638 | 25499 | 517/517 | 427 | 24375 | 0 (0) | 2 (30) |
| 14 | 825 | 51849 | 477/477 | 387 | 50578 | 1 (14) | 1 (3) |
| 15 | 618 | 23144 | 518/518 | 414 | 22039 | 0 (0) | 1 (12) |
| 16 | 636 | 24318 | 526/526 | 409 | 23187 | 1 (14) | 1 (7) |
| 17 | 609 | 21492 | 525/525 | 417 | 20389 | 0 (0) | 2 (34) |
| 18 | 646 | 24676 | 532/532 | 397 | 23529 | 5 (6) | 0 (0) |
| 19 | 649 | 25306 | 525/525 | 417 | 24163 | 1 (7) | 1 (7) |

**Changed `val` per world** (worlds 0-9 x seed 0, one run per world; A/B/A2 task counts
120/120/160, learn 32, changed=2; events/raw alerts; false alarms are events before the first
change; sensitivity = detected relevant signals / 2; delay in ticks or null). Full per-row raw
values (ticks, records, solved, lived/delivered, updates, predictions, bytes, CPU) are in the
manifest.

| world | stable false alarms (raw) | stable sensitivity | stable delay | stable detected / missed | control false alarms (raw) | control sensitivity | control delay | control detected / missed |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 (0) | 0.0 | null | [] / pred, skill | 1 (29) | 0.5 | 68 | skill / pred |
| 1 | 2 (30) | 0.5 | 138 | skill / pred | 2 (66) | 0.5 | 81 | skill / pred |
| 2 | 0 (0) | 0.0 | null | [] / pred, skill | 1 (6) | 0.0 | null | [] / pred, skill |
| 3 | 0 (0) | 0.0 | null | [] / pred, skill | 2 (29) | 0.5 | 89 | skill / pred |
| 4 | 1 (12) | 0.0 | null | [] / pred, skill | 1 (25) | 0.0 | null | [] / pred, skill |
| 5 | 1 (22) | 0.0 | null | [] / pred, skill | 1 (7) | 0.0 | null | [] / pred, skill |
| 6 | 1 (2) | 0.0 | null | [] / pred, skill | 1 (5) | 0.0 | null | [] / pred, skill |
| 7 | 2 (8) | 0.0 | null | [] / pred, skill | 1 (4) | 0.0 | null | [] / pred, skill |
| 8 | 1 (1) | 0.0 | null | [] / pred, skill | 2 (7) | 0.0 | null | [] / pred, skill |
| 9 | 3 (9) | 0.0 | null | [] / pred, skill | 1 (4) | 0.0 | null | [] / pred, skill |

All boundary-crossing events are 0; `prediction_quality` was never detected by either method
(0/10 worlds); `skill_success` was detected in 1/10 worlds by stable (world 1, delay 138) and
3/10 by control (worlds 0,1,3, delays 68/81/89); stable had 11 false-alarm events total vs
control 13. The stable-baseline mechanism therefore did **not** improve detection and gave the
same pooled 1.770/1000 false-alarm rate; it moved false alarms from `skill_success` (6 -> 1
events) to `action_distribution` (17 -> 22 events). `environment` stayed at 0 for both.

**PELT trigger:** true per the pre-registered rule (`stable` sensitivity < 0.5 in 9/10 worlds;
`skill_success` missed in 9/10 worlds). Therefore the offline PELT tool below is added.

## Offline PELT historical tool (Killick et al. 2012)

`lab/obs_analyst.py: pelt_change_points(values, penalty, min_size=1)` is a small stdlib-only
exact PELT implementation of Algorithm 2 read from
[arXiv:1101.1438 / ar5iv](https://ar5iv.labs.arxiv.org/html/1101.1438): it minimises the
L2/quadratic segment cost `sum SSE(segment) + penalty * segments` with `F(0) = -penalty`, pruning
by `F(tau) + C(tau+1..s) + K <= F(s)` with `K=0` for this cost, and reconstructs sorted 0-based
segment start indices. It is an **offline historical** segmentation over a whole series (e.g.
one extracted signal per run), not an online alert; it needs a chosen cost and penalty and
assumes independent segments, which the resident traces do not necessarily satisfy. Unit test
`test_pelt_offline_known_change_points` checks known synthetic change points
`[0]*20+[10]*20+[0]*20` -> `[20, 40]`, flat data -> no points, a too-large penalty -> no
points, `min_size=4` -> `[20, 30]`, and invalid penalty refusal. A real-trace PELT cost/penalty
comparison on the changed worlds is the next test, not claimed here.

## Research validity (after)

What the result shows: on 20 independent change-free `val` worlds the stable-baseline CUSUM
(4-window warm-up, median-of-window-means center, threshold 16.0 selected on train) and the
current control CUSUM (10-sample mean baseline, threshold 30.0) both give 1.770 aggregated
false-alarm events per 1000 ticks with run-bootstrap 95% intervals [1.010, 2.652] and
[1.371, 2.170] (difference 0.0, well below 0.2, inconclusive); the stable method moves events
from `skill_success` (6 -> 1) to `action_distribution` (17 -> 22). On 10 changed `val` worlds the
stable method detects `skill_success` in only 1/10 (delay 138) vs control 3/10 (delays 68/81/89),
never detects `prediction_quality` (0/10 each), and has slightly fewer total false-alarm events
(11 vs 13); per-world sensitivities are 0.0 in 9/10 stable worlds and 0.0 in 7/10 control worlds.
Thus the pre-registered PELT trigger fired (9/10 low sensitivity, 9/10 skill misses); the offline
PELT implementation and synthetic known-change-point test are added as a historical tool. What
it does not show: a stable-baseline CUSUM advantage, usefulness of PELT on real resident traces
(not run on them here), calibrated probabilities, causality/intention, general intelligence,
transfer beyond I0 `val` worlds 0-19/0-9, or any `test` result; the timing and shared-RSS numbers
are not citable, the worktree was dirty (commit 548269b + changes) so this is a pilot not final
proof, and `n=10` changed worlds with seed 0 is small. The smallest next test is a fixed
cost/penalty PELT comparison on the same changed `val` worlds plus one held-out changed-world
set, without tuning on `test`.

## OBS ob3: offline PELT on real resident traces, online/offline split and I1 stage-6 evidence package

New section; all ob2 results, thresholds, commands and manifests above are unchanged. Only `val`
(plus the existing `train` threshold-selection split) is used; `test` is refused before output.
Raw traces/JSON stay in git-ignored `lab/runs/`; manifest:
[obs-pelt-manifest.txt](../results/obs-pelt-manifest.txt). Module: `lab/obs_analyst.py`,
`lab/obs_package.py`, `lab/obs_export.py`; tests: `lab/tests/test_obs_analyst.py`,
`lab/tests/test_obs_package.py`, new `lab/tests/test_obs_pelt.py`.

### Design (registered before the run)

**Question.** Does the existing exact offline PELT (`lab/obs_analyst.py: pelt_change_points`) find
behavior changes in **real** resident `val` traces with a controlled false-alarm rate, useful
sensitivity and finite delay, compared with our current online CUSUM as the strong control, and how
does historical offline analysis stay separate from online detection? This is a diagnostic
question about an existing resident, not a new memory/planning/SF capability.

**Difference from existing experiments.** `screening-obs-calibration.md` (ob2) calibrated online
CUSUM baselines and only unit-tested PELT on synthetic known change points; PELT was never run on
real resident traces. `lab/obs_analyst.py` already has `pelt_change_points`, `extract_evidence`,
`cusum_detect`/`_cusum_extracted`, `aggregate_alerts`, `bootstrap_rate_per_1000`;
`screening-obs005.md` and `obs-merge-manifest.txt` hold earlier online detector results;
`obs-package.md` (p89b/p128b/ob2) exports I0 real traces and selected evidence but has no I1
stage-6 failed-attempt package. This section adds no new detector family and no new resident
mechanism.

**Sources read for this section (no Web Search).** Killick, R., Fearnhead, P., Eckley, I. A.
(2012), "Optimal detection of changepoints with a linear computational cost", *JASA*
107(500):1590-1598, read at [ar5iv:1101.1438](https://ar5iv.labs.arxiv.org/html/1101.1438):
Section 2 Eq. (1) minimises `sum C(segment) + beta f(m)`; Algorithm 2 (PELT) keeps candidates
`R_{tau*+1} = {tau in R_{tau*} U {tau*} : F(tau) + C(y_{tau+1:tau*}) + K <= F(tau*)}`; Theorem 3.1
states pruning keeps the exact minimum; Section 3.1 notes `K=0` for the log-likelihood/piecewise
cost and worst-case `O(n^2)`; Theorem 3.2 gives `O(n)` expected cost under linear penalty and
segment assumptions. It is explicitly an **offline** multiple-changepoint method, not an online
alert. Tabular CUSUM equations are the ones cited in the ob2 section above (Page 1954; NIST/SEMATECH
6.3.2.3); no other source is claimed as newly read.

**One simplest mechanism reused.** `offline_pelt_report(records, ...)` runs the existing
`extract_evidence` per independent `(run, world, resident)` and the existing
`pelt_change_points` (Algorithm 2, L2 segment cost, `K=0`, `min_size` samples) on one numeric
series per signal and run: `prediction_quality`/`skill_success` keep their numeric values;
integer categorical values (actions) keep their numeric values and other categorical values use
deterministic sorted category codes from that run's own complete series (offline only, no state
from another run). No
online/historical state is shared: `online_detection_report` and `offline_pelt_report` are separate
functions with separate reports (`mode: "online"` CUSUM alerts vs `mode: "offline"` PELT segment
change points), fresh per run, and both refuse `test`. `pelt_report` evaluates both kinds on the
same real trace evidence; the existing `obs_export`/`obs_package` package and selection code
stays in charge of evidence packaging.

**Strong control.** Our current online CUSUM on main: `baseline_mode="mean"`,
`baseline_windows=1`, recorded threshold `30.0` (`obs-merge-manifest.txt`), plus the ob2
train-selected stable-baseline CUSUM (`baseline_mode="window_median"`, `baseline_windows=4`,
threshold `16.0`); both on the same extracted resident evidence, window 10, allowance 0.5, 20-tick
same-signal aggregation. Evaluator records are ignored by extraction and never enter detection.
No threshold is re-tuned after any new result.

**Pre-registered size, splits and criteria.**

- PELT penalty grid fixed before the run: `8, 16, 32, 64, 128`, `min_size=10` samples, aggregation
  gap 20 ticks. Penalty selection uses only 4 `train` change-free runs (worlds 0-1 x seeds 0,1,
  unique behavioral signatures): smallest penalty whose pooled unique-run aggregated PELT
  changepoint event rate is `<= 2.0` per 1000 ticks, else the last grid point.
- Change-free `val`: worlds 0-11 x seed 0 = 12 independent runs (fresh traces from existing
  `write_i0_change_free_trace`, fixed before run). `val` changed: worlds 12-17 x seed 0 = 6
  disjoint independent worlds (existing `write_i0_long_trace`, learn 32, task counts A/B/A2 =
  120/120/160, changed=2).
- Relevant direct-change signals are `prediction_quality` and `skill_success`; `environment` is
  the marked artifact/ceiling signal excluded from direct-change labels; `action_distribution` is
  reported but not counted as direct detection. Only first change (A -> B) is scored. Sensitivity =
  detected relevant signals / 2; delay = first scored event end/point tick minus change tick
  (`null` if none); false-alarm rate = aggregated events per 1000 ticks with 2000-resample
  run-level bootstrap 95% interval (seed 0) over unique runs; per-world rows/ranges reported
  separately. Differences `< 0.2` are inconclusive; a negative result is valid.
- Decision rules fixed before the run: (a) PELT is never used as an online detector, even if it
  scores well; (b) if selected PELT has `val` false-alarm rate `<= 2.0/1000` and changed-world
  sensitivity at least `+0.2` above both online controls it is recorded as a useful offline
  historical diagnostic; otherwise it is recorded negative/inconclusive with its interval/spread and
  no val tuning is added; (c) the online/offline split is kept if mechanism tests show per-run
  isolation, run order/presence invariance and `test` refusal.
- Experiences, delivered, replays, updates, predictions, CPU and memory are reported separately per
  world/seed; detector adds 0 resident experiences/replays/updates; timings under parallel load are
  not citable; peak RSS is the shared process high-water mark.
- I1 stage-6 evidence package source fixed before the run: `val` worlds 0-2 x seeds 0,1,2, variant
  `self` (existing R2 acquisition with `current` components) through stages 1-6 using existing
  `lab.i1_life` functions; stage 6 self-chosen detour experiences and frozen task attempts are
  traced read-only; one failed run (`after_solved_rate < fresh_solved_rate`, else first run) is
  selected by run id through the existing selection path. Package/report limits are unchanged
  (`EXPORT_LIMITS`, 6 files, `max_total_bytes=196608`, selected evidence `<= 65536` bytes); two
  builds must be byte-identical; `test` is refused before output; export adds 0/0/0
  experiences/replays/updates. Decision: keep the I1 stage-6 package generator if the real package
  is deterministic, within the unchanged limits, resident/evaluator separated, hashes match and the
  selected failed run is present; otherwise record the failure and do not loosen limits.

## Results on `train`/`val` (ob3, 2026-12-16 run)

Run in Docker `python:3.13.18-slim` through the `pelt_report` path in the lab test process
(harness shell blocked direct Docker; temporary test removed before the final tree), **dirty
worktree commit 9195f8b** (not committed this round; pilot, not final proof). Canonical CLI:
`python -m lab.obs_analyst --pelt --out lab/runs/obs-pelt.json`. JSON 77 292 bytes, sha256
`f268aa5426e0283e9394e724a5866e4219992b2ec3b11ea8e53b042a835fdc5c`; all values below were
rendered from that JSON by a small script, not from memory; full per-world rows, CPU and trace
bytes are in [obs-pelt-manifest.txt](../results/obs-pelt-manifest.txt). Timings are under
parallel suite load and not citable; peak RSS is a shared process high-water mark. `test` was
never used; existing results/thresholds above are unchanged. `online` and `offline` reports are
separate (`mode: "online"` CUSUM alerts vs `mode: "offline"` PELT changepoints, fresh per run,
`state_carried_between_runs: false`; tests cover run order/presence invariance and `test` refusal).

**Train penalty selection** (4 change-free `train` runs, worlds 0-1 x seeds 0,1; 2847 ticks, all
4 unique; target `<= 2.0` events/1000 ticks): grid 8:40 (action 36, env 4) 14.050; 16:48 (44/4)
16.860; 32:10 (6/4) 3.512; 64:6 (2/4) 2.107; 128:2 (env 2) **0.702** -> selected penalty
**128.0** (`min_size=10`, aggregation gap 20).

**Change-free `val`** (12 independent worlds 0-11 x seed 0, 7697 ticks; all unique):

| method | setting | raw | events | rate/1000 | CI95 | action / env / pred / skill |
|---|---|---|---|---|---|---|
| stable online | threshold 16.0 | 115 | 14 | 1.819 | [1.055, 2.601] | 13 / 0 / 0 / 1 |
| control online | threshold 30.0 | 202 | 14 | 1.819 | [1.316, 2.339] | 10 / 0 / 0 / 4 |
| offline PELT | penalty 128.0 | 9 | 8 | 1.039 | [0.520, 1.576] | 3 / 5 / 0 / 0 |

Per-world change-free rows (replays 0, duplicate_of null all 12; lived=delivered; full
experiences/updates/predictions/trace bytes/CPU are in the manifest):

| world | ticks | records | lived | updates | predictions | trace bytes | stable events (raw) | control events (raw) | PELT events (raw) |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 612 | 22159 | 516 | 429 | 21062 | 5355992 | 0 (0) | 1 (29, skill) | 0 (0) |
| 1 | 638 | 24993 | 525 | 407 | 23861 | 6039734 | 2 (30, action+skill) | 2 (66, action+skill) | 1 (1, action) |
| 2 | 653 | 27245 | 520 | 397 | 26103 | 6585907 | 0 (0) | 1 (6, action) | 1 (1, env) |
| 3 | 630 | 24330 | 519 | 422 | 23212 | 5880768 | 0 (0) | 2 (29, skill) | 1 (2, env) |
| 4 | 643 | 26489 | 522 | 400 | 25355 | 6402842 | 1 (12, action) | 1 (25, action) | 1 (1, env) |
| 5 | 644 | 26344 | 519 | 409 | 25212 | 6366753 | 1 (22, action) | 1 (7, action) | 2 (2, action+env) |
| 6 | 614 | 23311 | 514 | 397 | 22214 | 5635004 | 1 (2, action) | 1 (5, action) | 1 (1, env) |
| 7 | 653 | 25484 | 531 | 409 | 24331 | 6161143 | 2 (8, action) | 1 (4, action) | 0 (0) |
| 8 | 642 | 26130 | 523 | 431 | 24996 | 6316665 | 1 (1, action) | 2 (7, action) | 0 (0) |
| 9 | 633 | 23906 | 535 | 421 | 22769 | 5779050 | 3 (9, action) | 1 (4, action) | 0 (0) |
| 10 | 629 | 24364 | 515 | 402 | 23251 | 5914337 | 1 (1, action) | 0 (0) | 0 (0) |
| 11 | 706 | 34445 | 511 | 405 | 33259 | 8360756 | 2 (30, action) | 1 (20, action) | 1 (1, action) |

**Changed `val` per world** (disjoint worlds 12-17 x seed 0, 6 independent worlds; A/B/A2
120/120/160, learn 32, changed=2; false alarms are events before the first change; sensitivity =
detected relevant signals / 2; delay ticks or null):

| world | change ticks | stable false (events) | stable sens/delay | control false (events) | control sens/delay | PELT false (events) | PELT sens/delay |
|---|---|---|---|---|---|---|---|
| 12 | 679,1542 | 1 (3) | 0.0 / null | 1 (3) | 0.0 / null | 2 (7) | 0.0 / null |
| 13 | 638,1337 | 0 (0) | 0.0 / null | 2 (7) | 0.5 / 107 (skill) | 1 (5) | 0.0 / null |
| 14 | 825,1488 | 1 (3) | 0.0 / null | 1 (3) | 0.0 / null | 3 (7) | 0.0 / null |
| 15 | 618,1251 | 0 (1) | 0.0 / null | 1 (3) | 0.0 / null | 1 (4) | 0.0 / null |
| 16 | 636,1321 | 1 (4) | 0.0 / null | 1 (3) | 0.0 / null | 1 (3) | 0.0 / null |
| 17 | 609,1236 | 0 (0) | 0.0 / null | 2 (6) | 0.5 / 53 (skill) | 1 (3) | 0.0 / null |

Changed summary (6 worlds; means/ranges/bootstrap CIs over worlds; delays list): stable mean
sensitivity 0.0, range [0.0, 0.0], CI95 [0.0, 0.0], delays none, false alarms 3, detected worlds
0; control mean 0.167, range [0.0, 0.5], CI95 [0.0, 0.3333], delays [107, 53], mean 80, range
[53, 107], CI95 [53, 107], false alarms 8, detected worlds 2 (`skill_success` only);
offline PELT mean 0.0, range [0.0, 0.0], CI95 [0.0, 0.0], delays none, false alarms 9, detected
worlds 0. `prediction_quality` was detected in 0/6 worlds by all three; PELT changepoints were
only `environment`/`action_distribution`, never the direct-change signals; control's 2 detections
are below the practical +0.2 threshold (0.167 vs 0.0 = +0.167 < 0.2) and its CI includes 0, so
the difference is inconclusive, while its 8 false alarms vs PELT 9 are not an improvement claim.
PELT's false-alarm difference -0.780/1000 vs online (1.039 vs 1.819) is larger than 0.2 but the
CIs overlap and the changed-world sensitivity result is 0/6 vs 2/6: the practical target is not
met and statistical uncertainty (`n=6` disjoint changed worlds, intervals include 0) remains.
No `test` or new parameter tuning was used.

**Experiences, updates, CPU and memory apart.** All change-free/val/changed rows: replays 0,
delivered=lived (val lived 511-535, changed lived 1664-1759), updates from the real I0 trace
(changed 1044-1071); PELT/online analysis adds 0 experiences, 0 replays and 0 updates. Detector
CPU on extracted evidence is reported per row (`stable` ~2.2-10.7 ms, `control` ~2.5-10.5 ms,
PELT ~0.2-2.75 s per run; `extract_evidence` ~0.23-1.03 s per row) and trace generation/bytes are
per row in the manifest; shared-host timings are not citable, peak RSS is a shared high-water
mark. Train rows (worlds 0-1 x seeds 0,1): ticks 788/785/651/623, records 35677/35924/27348/24021,
lived 583/579/520/516, updates 418/420/425/415, all duplicate_of null.

**Decision (per registered rules).** PELT val false-alarm rate 1.039/1000 is `<= 2.0`, but its
changed-world sensitivity 0.0 is not `>= online + 0.2`; therefore PELT is recorded as a
negative/inconclusive offline diagnostic on these real traces, kept only as a historical tool,
never online, with no further tuning on `val`. The online/offline interface split is kept
(mechanism tests pass). Next smallest test: one held-out changed task family or more disjoint
changed worlds (not tuning the penalty on `val`).

## Research validity (after) — ob3

| # | Check |
|---|---|
| 0-1 | New knowledge: first real-trace PELT evaluation and explicit online/offline split; PELT selected penalty 128 on train gives lower pooled val false-alarm rate 1.039/1000 (CI [0.520, 1.576]) than online 1.819 ([1.055, 2.601]/[1.316, 2.339]) but 0/6 changed-world sensitivity vs control 2/6 (`skill_success`, delays 107/53) and 8-9 false alarms; negative/inconclusive for detection gain. Does not show superiority, causality or general intelligence. |
| 2-3 | Leakage/controls: detectors read resident events only; evaluator ignored; thresholds/penalty train-only or pre-registered; two strong online controls on same evidence/window/aggregation; each run/signal fresh, no state transferred; `test` refused and tested. |
| 4-5 | Difficulty/fairness: 12 change-free and 6 disjoint changed val worlds are small; `prediction_quality` 0/6 all methods, direct-change sensitivity floor/low; differences `< 0.2` (control sensitivity +0.167) and overlapping CIs called inconclusive; same evidence/settings; experiences/updates/replays/CPU/memory reported apart; timings not citable. |
| 6-8 | Generalization/uncertainty/lifelong: val only (12+6 worlds; train 4), one task family/one resident type; per-world rows and ranges, bootstrap CIs; no `test`; analysis adds 0 experiences/replays/updates; peak RSS shared. |
| 9 | Next: one held-out changed task family or more disjoint changed worlds with fixed penalty 128; do not tune penalty on val; keep PELT offline-only until a positive, discriminating result exists. |

## OBS ob3 r2: do the analyzed signals correspond to the changes? (design before run)

New section; all ob3 r1/ob2 numbers, thresholds, commands and manifests above are unchanged.
Feedback r2: keep PELT **offline**, do not tune CUSUM/PELT further on `val`; instead check
whether the signals we analyze actually correspond to the studied change: prediction errors,
failed plans, effectiveness of specific skills, and unmet predicted consequences. Only `val`
is used; `test`/`train` are refused by the new path. Code: `lab/obs_analyst.py`
(`_semantic_signal_samples`, `_compare_signal_window`, `signal_alignment_report`,
`--signals`, `--workers`); tests: `lab/tests/test_obs_pelt.py`.

**Registered signal <-> change mapping (before run).** The studied change is the first
A -> B partial rule change (`change_ticks[0]` from the existing long `val` trace protocol).
All four semantic signals are resident-only (evaluator records ignored) and compared as the
mean of all samples strictly before the boundary versus at/after the boundary:

| semantic signal | resident source | expected response to A -> B |
|---|---|---|
| `prediction_error` | `1 - prediction_quality` score (logged model prediction vs actual result) | increase |
| `failed_plan` | planner decision: `1` for `unavailable` action (no op), `0` for an action event | increase |
| `skill_success` | `skill_success` outcome success of the currently practiced task skill | decrease |
| `unmet_predicted_consequence` | executed action (`action` event op) whose logged prediction differs from its result | increase |

**Pre-registered controls, sizes, criteria and decisions.** Changed `val` worlds 12-17 x seed
0 = 6 independent worlds (existing `write_i0_long_trace`); change-free `val` control worlds
18-23 x seed 0 = 6 disjoint independent worlds (existing `write_i0_change_free_trace`); control
uses the registered pseudo-boundary `ticks // 2` with the same comparison. Worlds run as
independent worker processes (`workers=4`, one process per world, no shared state, unique
output filenames) per the parallel-compute rule. Practical threshold: `|diff| >= 0.2` in the
registered direction (differences `< 0.2` inconclusive); a signal is called responding only if
expected direction and `|diff| >= 0.2` hold in at least half of changed worlds and in fewer
than half of change-free control worlds. Decision rules fixed before the run: (a) if a signal
responds as registered, the detector signal mapping is supported for that change; if not, it
is recorded as not established/mismatched for this change and no CUSUM/PELT threshold or
penalty is tuned on `val`; (b) PELT stays offline-only regardless; (c) negative or mixed
results are valid and the next test is restricted to aligned signals/another held-out task
family. Per-world rows, sample counts, before/after means, diff, direction/threshold flags,
experiences/delivered/replays/updates/predictions, trace bytes/CPU and shared peak RSS are
reported separately; timings are not citable under parallel load.

## Results on `val` (ob3 r2, 2026-12-16 run)

Run in Docker `python:3.13.18-slim` through `signal_alignment_report(..., workers=4)` in the lab
test process (temporary test removed before final tree; dirty worktree commit 29672f5 + r2
changes, pilot not final proof). Canonical CLI:
`python -m lab.obs_analyst --signals --workers 4 --out lab/runs/obs-signals.json`. JSON 37 025
bytes, sha256 `b9b15d36292ef811ad447066d25b8710127b63b85adbe40ab0574c784fd09c85`; all numbers
below are from that JSON (rendered by a small script), full per-world rows/CPU/trace bytes are in
[obs-pelt-manifest.txt](../results/obs-pelt-manifest.txt). PELT/CUSUM thresholds and penalties
were **not** changed or tuned; PELT stays offline-only. `test` was never used; timings are under
parallel load and not citable; peak RSS is a shared high-water mark. All rows: replays 0,
delivered=lived, own experiences/updates/predictions reported per row.

**Registered expectation check (changed worlds 12-17 x seed 0, 6 independent worlds; control
worlds 18-23 x seed 0, 6 disjoint worlds, pseudo-boundary ticks//2).**

| signal | expected | changed mean diff | changed range | CI95 | dir ok / meets 0.2 (of 6) | control mean / range | control meets 0.2 | responds? |
|---|---|---|---|---|---|---|---|---|
| `failed_plan` | increase | -0.0289 | [-0.2427, 0.0371] | [-0.1166, 0.0206] | 4 / 0 | -0.0487 [-0.1536, 0.0198] | 0 | no |
| `prediction_error` | increase | 0.0 | [-0.0003, 0.0004] | [-0.0002, 0.0002] | 2 / 0 | -0.0015 [-0.0023, -0.0006] | 0 | no |
| `skill_success` | decrease | 0.0032 | [-0.0101, 0.0197] | [-0.0037, 0.0110] | 3 / 0 | 0.0216 [0.0022, 0.0345] | 0 | no |
| `unmet_predicted_consequence` | increase | 0.0 | [-0.0023, 0.0036] | [-0.0017, 0.0019] | 2 / 0 | -0.0120 [-0.0184, -0.0045] | 0 | no |

Per-world changed rows (change_tick, ticks, resident records, lived=delivered, updates,
predictions, trace bytes; signal sample counts failed_plan/prediction_error/skill_success/
unmet; before -> after means for each signal):

| world | ch tick | ticks | records | lived | upd | pred | trace bytes | failed (n, before->after) | pred_err (n, b->a) | skill (n, b->a) | unmet (n, b->a) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12 | 679 | 2357 | 108349 | 1759 | 1046 | 104326 | 25648506 | 2261, 0.2581->0.2670 | 1636, 0.0008->0.0005 | 1663, 0.2417->0.2316 | 1636, 0.0064->0.0043 |
| 13 | 638 | 2180 | 93784 | 1709 | 1044 | 89988 | 22194104 | 2084, 0.1997->0.2368 | 1585, 0.0005->0.0002 | 1613, 0.2454->0.2438 | 1585, 0.0041->0.0018 |
| 14 | 825 | 2286 | 110656 | 1664 | 1049 | 106799 | 26184612 | 2190, 0.4388->0.1961 | 1525, 0.0000->0.0004 | 1568, 0.2270->0.2467 | 1525, 0.0000->0.0036 |
| 15 | 618 | 2049 | 77850 | 1718 | 1050 | 74176 | 18422025 | 1953, 0.1706->0.1690 | 1603, 0.0005->0.0009 | 1622, 0.2449->0.2438 | 1603, 0.0042->0.0071 |
| 16 | 636 | 2126 | 82704 | 1741 | 1064 | 78930 | 19572977 | 2030, 0.1821->0.1928 | 1644, 0.0008->0.0005 | 1645, 0.2389->0.2415 | 1644, 0.0061->0.0043 |
| 17 | 609 | 2013 | 72653 | 1715 | 1071 | 69018 | 17193321 | 1917, 0.1456->0.1597 | 1606, 0.0003->0.0002 | 1619, 0.2394->0.2487 | 1606, 0.0021->0.0018 |

Per-world control rows (change_free pseudo-boundary; same signal diffs): world 18 (tick 323,
646 ticks, 24676 records, 532 lived, 397 updates, 23529 predictions, 5990761 bytes): failed
-0.0455, pred_err -0.0006, skill +0.0345, unmet -0.0045; world 19 (324, 649, 25306, 525, 417,
24163, 6142687): -0.0476, -0.0017, +0.0208, -0.0133; world 20 (319, 638, 24928, 528, 419,
23793, 6049993): -0.0722, -0.0023, +0.0312, -0.0184; world 21 (351, 702, 32883, 519, 387,
31693, 7983781): +0.0068, -0.0016, +0.0159, -0.0129; world 22 (344, 689, 31434, 523, 408,
30253, 7631938): -0.1536, -0.0018, +0.0249, -0.0144; world 23 (303, 607, 21888, 514, 409,
20798, 5312713): +0.0198, -0.0011, +0.0022, -0.0087.

**What the result shows.** None of the four semantic signals responds to the A -> B change as
registered: all have `meets 0.2` in 0/6 changed worlds and all are far below the practical 0.2
threshold; `prediction_error` is also near zero before and after in every world (0.0000-0.0009),
`unmet_predicted_consequence` is 0.0000-0.0071, `skill_success` is ~0.22-0.25 both sides, and
`failed_plan` has mixed signs (only world 14 has a large -0.2427 drop, opposite to expected).
The change-free controls do not exceed the threshold either (0/6), but `skill_success` rises
slightly in all controls (+0.0022..+0.0345, mean +0.0216) and `failed_plan` drifts negative
(mean -0.0487); both are tiny (<0.2). Practical non-fulfilment (all diffs <0.2) is definite; the
small samples (6 changed worlds, per-world ranges/CI) also leave the near-zero signals
statistically unresolved. `skill_success` (decrease) and `failed_plan` (increase) have the
registered sign in only 3/6 and 4/6 worlds.

**Decision (registered).** All four signals are recorded as **not established/mismatched** for
the A -> B change on this real I1 trace: do not use them as change evidence yet, do not tune
CUSUM/PELT on `val`, keep PELT offline-only. The next smallest test is to check signal
extraction/instrumentation (e.g., why prediction errors and unmet consequences are near zero
while the rule change should affect them) on a small controlled trace before any detector work,
or use only aligned signals in a future held-out family.

## Research validity (after) — ob3 r2

| # | Check |
|---|---|
| 0-1 | Value: tested whether four semantically mapped resident-only signals actually respond to the real A->B change; result is negative/mismatched (0/6 worlds meet 0.2 for every signal), so detector signal interpretation is not supported yet; does not show capability/architecture effects. |
| 2-3 | Leakage/controls: semantic extraction reads resident events only and ignores evaluator; mapping/expectations and sizes (6 changed + 6 disjoint control worlds) registered before run; control pseudo-boundary same comparison; no CUSUM/PELT tuning; `test`/`train` refused and tested. |
| 4-5 | Difficulty/fairness: per-world rows, 6 worlds small; practical threshold 0.2 not met; per-world ranges and CIs reported; differences <0.2 inconclusive; same trace generator/budgets; experiences/updates/replays/CPU/memory separate; timings not citable; parallel world workers (4) with fresh state. |
| 6-8 | Generalization/uncertainty/lifelong: val only, one task family; per-world rows, ranges, CIs; no `test`; analysis adds 0 experiences/replays/updates; peak RSS shared. |
| 9 | Next: verify signal extraction on one controlled trace and inspect why prediction_error/unmet_consequence are near zero; then decide whether only aligned signals can support a new held-out change test. |
