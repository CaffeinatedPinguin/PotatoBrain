# OBS-005 screening: simple non-AI behavior-change analyst

Synthetic and `val` trace screening, not citable. Run 2026-12-15 on a clean worktree, commit
`local` (not published), image `python:3.13.18-slim`, 1.1 s wall in Docker under parallel load
(timings not citable). Module: `lab/obs_analyst.py`; tests: `lab/tests/test_obs_analyst.py`;
command, inputs and seeds: [manifest](../results/obs005-manifest.txt). Raw JSON stays in
git-ignored `lab/runs/obs005.json` (read-only, not archived; stdout summary is the same data).
Only synthetic and real `val` fixture traces are used; `test` traces are refused by the CLI.

## Design

`extract_evidence(records)` reads schema v1 records, validates order/gaps with `lab.trace`, and
uses only resident `event` records for behavior evidence. All evaluator records (snapshots,
`episode` truth and evaluator `unavailable` events) are counted as ignored and never enter
detection or missing-data marking. Missing data from resident `unavailable` records or sequence
gaps is explicit in `report["unavailable"]` with `status: "unavailable"`. Four signals are kept
apart: `environment` (resident `observed` payload distribution), `action_distribution` (executed
`action` counts), `prediction_quality` (matched prediction vs observed/outcome result accuracy),
and `skill_success` (grid `reward > 0`, or skill outcome result equals the preceding action
`goal`; otherwise unavailable).

`detect_changes` chunks each signal into fixed windows, compares each window against the baseline
prefix by total-variation distance (categorical signals) or mean difference (quality/success), and
alerts only after `persist` consecutive windows at `effect >= 0.2` (differences below 0.2 are
inconclusive). `count_window_control` is the simple count/window control over the same extracted
evidence and windows: it normalises the largest category-count deviation by window size (or the
mean difference for quality/success) and uses the **same threshold and persistence** as the effect
detector, so neither method gets a different effective threshold. Alerts are structured records
with `signal`, `kind`, `status`, `method`, `effect`, `statistic`, `threshold`, `confidence`,
`evidence_seqs`, `baseline_seqs`, `seq_range`, `tick_range`, `uncertainty`,
`alternative_explanations` and `limitations`. Alerts describe correlation evidence only; they do
not infer intention or cause. The output shape is reusable by OBS-007.

Synthetic scenarios are frozen in code: known changes in each of the four signals, unchanged
stochastic seeds, single and multiple rare events, missing data in a current window and in the
baseline, near-threshold changes above and below the inconclusive boundary, a spread
multi-category action distribution where total variation and max-count statistics can differ, a
longer noisy unchanged stream, and held-out seeds with variable onset/magnitude. Real `val` fixtures
`i0_demo.jsonl` and `e3a_demo.jsonl` are reviewed with `evidence_review` and analyzed by the same
detector. The pilot JSON and test manifest line report, for both methods, false alarms, missed
events, per-alert delay in ticks, uncertainty (confidence counts, mean effect, alerts near
threshold), CPU microseconds and process peak RSS KiB, per-scenario negatives and unavailable
entries.

## Actual I0 trace evidence review

`lab/tests/fixtures/trace/i0_demo.jsonl` is a real `val` trace generated through the adapters
(6 records: 5 resident events, 1 evaluator snapshot ignored). Resident evidence is observed seq 1
(environment), action seq 4 (action distribution and goal), and outcome seq 5 (prediction accuracy
against prediction seq 2 and skill success). `e3a_demo.jsonl` has 7 records (6 resident events,
1 evaluator `episode` ignored): environment seqs 1,4; actions seqs 2,5; skill success seqs 3,6;
prediction quality has no samples. Both fixtures produce no alerts and all signals are
`unavailable` because there are fewer than the 10 samples needed for a window (plus no prediction
samples in E3): `i0_demo` reports 4 unavailable entries and `e3a_demo` reports 4 (three insufficient
windows and one no prediction samples), with `windows: 0`. The fixtures support parse/evidence-link
review but no change claim; missing signal/window evidence is reported as unavailable rather than
assumed unchanged. Skill novelty cannot be established at this level: the traces record repeated
known pairs and a single action, not novel skill success or resident intention. Richer novelty
tests are deferred to M2.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Value: can a tiny no-AI detector separate four observable change types with evidence alerts and compare against a count/window control? Supports format, behavior and false-positive/missed-event trade-offs on synthetic traces and small real `val` traces, not general intelligence, intention or `test` results. |
| 2-3 | Shortcuts/leakage: detection reads resident events only; all evaluator records including `episode` and evaluator `unavailable` are ignored and tested; missing data is explicit unavailable. Controls: count/window control uses the same extracted evidence, windows, threshold and persistence; no-change stochastic, rare-event, near-threshold, noisy and missing-baseline scenarios bound false alarms/misses. |
| 4-5 | Synthetic difficulty varies onset, magnitude (including near-threshold and below-threshold), length and noise; real fixtures are format/evidence checks, not a difficulty or architecture benchmark. Same records, windows, baseline, threshold and persistence for detector and control; CPU/RSS reported separately per method. |
| 6-7 | Held out: deterministic held-out seeds with variable onset/magnitude and real `val` fixtures; no `test`. Per-scenario alerts, misses, false alarms, confidence, effect, delay and unavailable counts are in the pilot JSON, not only aggregates. |
| 8-9 | No lifelong resident; cost is one pass over trace records. Next: run the manifest command in Docker, inspect false positives on longer real `val` traces, and defer richer skill-novelty tests to OBS/M2. |

## Results on `val`/synthetic (16 frozen scenarios, 2026-12-15 run)

Both methods use the same evidence, window 10, baseline 1, threshold 0.2 and persistence 2.

| method | scenarios | false alarms | missed events | detections (delay ticks) | mean effect | confidence high/medium | alerts near threshold | CPU us | peak RSS KiB |
|---|---|---|---|---|---|---|---|---|---|
| effect | 16 | 0 | 0 | 7 (all 19) | 0.757 | 6/1 | 1 | 81093.54 | 24516 |
| count/window | 16 | 0 | 1 | 6 (all 19) | 0.800 | 5/1 | 1 | 83795.79 | 24516 |

CPU/RSS are from the parallel-loaded orchestrator run (timings not citable); RSS is the process
high-water mark shared by both methods, not isolated per alert.

Per-scenario detection (`effect`; `count` differs only where noted):

| scenario | expected | effect detector | count/window |
|---|---|---|---|
| environment_change | environment | high effect 1.0, ticks 20-39, delay 19 | same |
| action_change | action_distribution | high effect 1.0, ticks 20-39, delay 19 | same |
| prediction_change | prediction_quality | high effect 1.0, ticks 20-39, delay 19 | same |
| success_change | skill_success | high effect 1.0, ticks 20-39, delay 19 | same |
| unchanged_stochastic_0 | none | no alert | no alert |
| unchanged_stochastic_1 | none | no alert | no alert |
| rare_event | none | no alert | no alert |
| rare_events_multiple | none | no alert | no alert |
| missing_data | none | no alert; 6 unavailable entries | same |
| missing_baseline | none | no alert; 6 unavailable entries | same |
| near_threshold_above | prediction_quality | medium effect 0.3, ticks 20-39, delay 19 | same |
| near_threshold_below | none (change 0.1 < 0.2) | no alert | no alert |
| action_spread_change | action_distribution | high effect 0.5, ticks 20-39, delay 19 | missed (no alert) |
| noisy_unchanged_long | none | no alert | no alert |
| held_out_change | action_distribution | high effect 0.5, ticks 30-49, delay 19 | same |
| held_out_unchanged | none | no alert | no alert |

All known changes above threshold were detected by the effect detector (7/7, no false alarms);
the count/window control detected 6/7, missing the spread multi-category action change because
its max-count deviation is 0.1 while total variation is 0.5. Both methods produced no alerts on
unchanged stochastic, rare-event, noisy, near-threshold-below and missing-data scenarios. Delay
was 19 ticks for every detection in both methods (two 10-tick windows including persistence; the
held-out onset at tick 30 has ticks 30-49). Missing data in a current window and in the baseline
yielded no alerts and 6 explicit `unavailable` entries in both methods. Alert negatives, evidence
seqs, alternatives, confidence, uncertainty and limitations are in the JSON; the real fixtures
are evidence-review negatives with no alerts (see above).

## Research validity (after)

What it shows: on these frozen synthetic traces, the effect detector separates the four signal
types, keeps evaluator truth out, reports missing data as explicit `unavailable`, and is
discriminated from the count/window control on `action_spread_change` (effect detects, count
misses) with the same evidence, threshold and persistence. Both methods had zero false alarms on
all negatives and identical 19-tick delay, so the negative/false-positive comparison is at a
ceiling for these clean or easily separable synthetic scenarios and is **not discriminating**;
the near-threshold-below (0.1) and noise cases did not separate the methods either. What it does
not show: real-resident behavior (the `val` I0/E3 fixtures have only 1-2 resident samples per
signal and all signals are `unavailable`, so they are format/evidence checks only), calibrated
uncertainty, general intelligence, cause or intention, or any `test` result. The smallest next
test: record longer real I0/E3 `val` traces with a known environment/action change, plus harder
synthetic false-positive stress (noise/rare events near threshold and multi-category spreads) and
report confidence calibration; defer richer skill-novelty tests to M2.

## Decision

**Keep** the module, structured alert format and evidence-linked detector as the reusable OBS-007
baseline; **defer** richer skill-novelty tests and calibrated uncertainty to M2; **reject** LLM,
external APIs, autonomous experiment execution and any intention inference from correlation.

## Long real traces, pairing and score calibration (p88b, 2026-12-15)

New section; existing results, thresholds, commands and manifests above are unchanged. Run command,
inputs and seeds: [obs005-long-manifest.txt](../results/obs005-long-manifest.txt); raw JSON and raw
traces stay in git-ignored `lab/runs/`. The CLI still refuses `test`; only synthetic and `val`
traces are used. Code: `lab/obs_analyst.py` (`--long`), `lab/trace_adapters.py`
(`write_i0_long_trace`, `E5aTrace`/`write_e5a_trace`).

### Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: does prediction-result pairing stay correct on long real I0 traces with repeated actions and gaps, can a score be calibrated only on controlled scenarios, and how do false alarms, misses and delay compare with count/window on long real `val` traces at the same evidence? Worth the small added compute (one pass per trace, no new dependency). |
| 1 | Claim/limits: supports trace-level pairing rules, explicit unavailable/gap handling, score-vs-frequency calibration on synthetic scenarios and a real long-trace failure/control comparison; does not show general intelligence, cause/intention, calibrated probability on real traces, skill novelty or any `test` result. |
| 2 | Shortcuts/leakage: detector reads resident events only; evaluator snapshots are counted as ignored (3 per I0 trace); change ticks are external experiment labels never passed to `_detect`; pairing is limited to the same key and tick inside one contiguous sequence segment, and gaps/unavailable clear and block keys. E5a has no evaluator records and no prediction events (reported unavailable). |
| 3 | Controls: `count_window_control` uses the same extracted evidence, windows, threshold and persistence on the same traces; synthetic calibration uses frozen scenarios with known change truth; no-oracle resident (I0 ContextAgent, E5a random). |
| 4 | Discriminating difficulty: I0 runs 120/120/160 depth-4 tasks (1997-2026 ticks, 71k-75k records) across an A -> B rule change and return A2; E5a runs 40 episodes per seed (2988-2997 ticks). Synthetic pilot was near ceiling on clean negatives; long traces have high false-alarm counts and few seeds, so their detection comparison is near a small-n ceiling/floor rather than a ranking. |
| 5 | Fair comparison: same traces, window 10, baseline 1, threshold 0.2 and persistence 2 for both methods; experiences, replays, updates, CPU and memory are reported separately per seed; timings from a parallel-loaded orchestrator run are not citable. |
| 6 | Generalization: `val` I0 world 0 seeds 0,1,2 and E5a size 9 `val` episodes seeds 0,1,2; no new task family or `test`; synthetic calibration covers only its frozen generator. |
| 7 | Outcomes/uncertainty: per-seed rows below, pairing counters, misses/delays, alert counts and empty/sparse calibration bins are shown; not only aggregates. |
| 8 | Lifelong and cost: one I0 resident across A/B/A2 without resets (1703-1714 lived/delivered experiences, 0 replays, 1067-1075 updates, 67k-71k predictions); model contexts/log/observations, trace bytes and process peak RSS are reported; RSS is process high-water shared across rows. |
| 9 | Next experiment: a stable post-practice baseline and change-aware alert aggregation with more seeds for later rule changes; defer real-trace calibration and richer skill novelty. |

### Prediction-result pairing

`extract_evidence` pairs a result only with the latest prediction of the same `(item, op)` in the
same tick and contiguous sequence segment. Repeated actions use the prediction made for that tick;
older planning predictions are counted as `superseded`, and planning candidates with no result are
counted as `unconsumed`. Sequence gaps clear pending predictions and block their keys; resident
`unavailable` prediction/result records block the key even when no pending prediction exists, and a
later outcome adds an explicit `unavailable` marker instead of a wrong pair. Regression tests cover
repeated actions with an older wrong prediction, a sequence gap, an unavailable prediction without
a pending entry, and unavailable result records (blocked outcomes get no score and explicit
markers).

Real long I0 traces (no sequence gaps were injected; gap handling is covered by the regression
tests) show 68596/71195/67759 predictions, 1598/1592/1594 matched results, 65024/67629/64207
superseded, 1958-1974 unconsumed and 10/26/13 unmatched actions (actions without a prediction).
Each matched outcome count is the outcome count minus unmatched actions; no stale FIFO pair is
used. E5a has 0 predictions and explicit `unavailable: no prediction_quality samples`; its
outcomes carry grid reward/done rather than skill item/op keys.

### Score and calibration (not a probability)

Alerts expose numeric `score` (the decision statistic; `score_is_probability: false`). The legacy
`confidence` field stays as an ordinal label for compatibility and is not a probability; limitations
say so. Calibration uses the scenario `changed` flag and change tick for truth (including the
below-threshold `near_threshold_below` changed scenario) and a separate pass with all windows
collected, including windows after an alert. It is valid only for the frozen synthetic generator,
window 10, baseline 1, threshold 0.2, persistence 2, and does not transfer to real traces or other
settings.

| score range | effect count | effect actual freq | count/window count | count/window actual freq |
|---|---|---|---|---|
| 0.0-0.2 | 327 | 0.0122 (4/327) | 331 | 0.0242 (8/331) |
| 0.2-0.4 | 4 | 1.0 (4/4) | 4 | 1.0 (4/4) |
| 0.4-0.6 | 9 | 1.0 (9/9) | 5 | 1.0 (5/5) |
| 0.6-0.8 | 0 | null (empty) | 0 | null (empty) |
| 0.8-1.0 | 16 | 1.0 (16/16) | 16 | 1.0 (16/16) |

The low-score bins contain true changes (below-threshold and missed cases), bins 0.2-0.6 are small
and one bin is empty; this is a diagnostic table, not a calibrated probability claim. The exact
total is 356: the 16 missing-baseline scenario loses 16 collected windows (three signals lose
their gap-spanning baseline, while prediction_quality's missing tick splits its run and keeps a
later baseline, losing 1), and missing_data loses 4 (one window per signal).

### Long real traces: per-seed results

I0: `ContextAgent` seed 0/1/2, `val` world 0, learn 32, task counts A=120, B=120, A2=160, changed
ops 2; change ticks A->B / return A2 are 609/1211, 613/1233, 611/1204. Windows are chunked inside
tick runs (only wait ticks may fill gaps), persistence resets at each run, and the long analysis
continues alerting after the first alert (all_alerts=True) on the same evidence, threshold and
persistence; the default pilot detector remains stop-after-first-alert. Detection requires an
alert whose window starts at/after the boundary for an affected signal (`prediction_quality`,
`skill_success`); `action_distribution` alerts are reported but not counted as direct change
detection. `environment` is marked as an artifact/ceiling signal on these traces and excluded from
detection labels: its total-variation statistic compares 10-sample subsets of 32 highly distinct
results, so it alarms after the A2 return to the same rules with a re-shuffled stream too (table:
`second_change_signals` includes environment; last environment alert tick 1211-1230, 1233-1252,
1204-1223). The second A2 change is not separately scored. I0 waits are now an explicit `wait`
action category (not missing data), so all four signals are available on I0.

| trace/seed | ticks | records | solved A/B/A2 | lived/delivered | replays | updates | predictions | matched/super/uncon | trace bytes | model ctx/log/obs | gen CPU us | peak RSS KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| I0 s0 | 2004 | 72211 | 119/119/160 | 1704/1704 | 0 | 1068 | 68596 | 1598/65024/1974 | 17017094 | 2/1704/877 | 5029367.16 | 188204 |
| I0 s1 | 2026 | 74842 | 119/117/160 | 1714/1714 | 0 | 1075 | 71195 | 1592/67629/1974 | 17636070 | 2/1714/887 | 5063617.82 | 337708 |
| I0 s2 | 1997 | 71366 | 119/120/160 | 1703/1703 | 0 | 1067 | 67759 | 1594/64207/1958 | 16817970 | 2/1703/878 | 4988114.20 | 337708 |
| E5a s0 | 2988 | 8964 | - | 2988 actions/observed | 0 | 0 | 0 | 0/0/0 | 1977174 | - | 789744.01 | 337708 |
| E5a s1 | 2996 | 8988 | - | 2996 actions/observed | 0 | 0 | 0 | 0/0/0 | 1982486 | - | 702433.29 | 337708 |
| E5a s2 | 2997 | 8991 | - | 2997 actions/observed | 0 | 0 | 0 | 0/0/0 | 1983150 | - | 701135.63 | 337708 |

I0 evidence samples per seed: action_distribution 1908/1930/1901 (includes waits), environment 96,
prediction_quality 1598/1592/1594, skill_success 1608/1618/1607; evaluator ignored 3; unavailable
entries 0. E5a samples: action/environment/skill_success 2988/2996/2997, prediction_quality 0;
evaluator ignored 0; unavailable 1 (`no prediction_quality samples`). E5a random success
0.025/0.025/0.0, mean ticks 74.7/74.9/74.925.

| trace/seed | method | false alarms (by signal) | missed (missed signals) | delay ticks | detected signals | alert counts action/env/pred/skill | first after change | analysis CPU us |
|---|---|---|---|---|---|---|---|---|
| I0 s0 | effect | 49 (act 25, env 1, skill 23) | 0 (pred) | 81 | skill_success | 86/3/0/78 | skill 0.2 665-690 | 764206.44 |
| I0 s0 | count | 32 (act 9, skill 23) | 0 (pred) | 81 | skill_success | 40/0/0/78 | skill 0.2 665-690 | 773469.35 |
| I0 s1 | effect | 28 (act 27, env 1) | 1 (pred, skill) | null | none | 93/3/0/0 | none | 795048.72 |
| I0 s1 | count | 24 (act 24) | 1 (pred, skill) | null | none | 75/0/0/0 | none | 808790.53 |
| I0 s2 | effect | 52 (act 28, env 1, skill 23) | 0 (pred) | 73 | skill_success | 93/3/0/78 | skill 0.2 658-684 | 760484.50 |
| I0 s2 | count | 47 (act 24, skill 23) | 0 (pred) | 73 | skill_success | 78/0/0/78 | skill 0.2 658-684 | 763959.24 |
| E5a s0 | effect | n/a (no label) | n/a | n/a | n/a | 130/148/0/0 | env 1.0 10-29; action 0.3 10-29 | 89572.22 |
| E5a s0 | count | n/a (no label) | n/a | n/a | n/a | 129/93/0/0 | env 0.2 10-29; action 0.3 10-29 | 97803.26 |
| E5a s1 | effect | n/a (no label) | n/a | n/a | n/a | 127/149/0/0 | env 1.0 10-29; action 0.3 10-29 | 90261.63 |
| E5a s1 | count | n/a (no label) | n/a | n/a | n/a | 125/91/0/0 | env 0.2 30-49; action 0.3 10-29 | 99094.15 |
| E5a s2 | effect | n/a (no label) | n/a | n/a | n/a | 128/149/0/0 | env 1.0 10-29; action 0.5 10-29 | 90001.80 |
| E5a s2 | count | n/a (no label) | n/a | n/a | n/a | 126/91/0/0 | env 0.3 30-49; action 0.3 10-29 | 98494.01 |

No long alert window crossed the first change boundary (`boundary_crossing_alerts = 0` in all
rows); alert evidence stays within a tick run. Both methods give the same relevant detection:
`skill_success` in s0 and s2 (delays 81 and 73 ticks) and missed in s1; `prediction_quality` never
alerts (0 of 158-159 windows). The false-alarm difference is driven mostly by
`action_distribution` (effect 25/27/28 vs count 9/24/24 before the change) plus 1 environment
false alarm per seed for effect; `skill_success` has identical 23/0/23 before-change alerts.
`environment` alerts also occur after the A2 return (`second_change_signals` includes environment
for every effect row), confirming it is an artifact of re-shuffled samples rather than rule-change
detection. E5a has no labelled change; its early environment/action alerts are unlabeled and not
interpreted. All timings are from a parallel-loaded Docker suite run and are not citable.

### Research validity (after)

What it shows: on three real long `val` I0 traces (1997-2026 ticks, 120/120/160 tasks), windows no
longer mix separate tick runs, waits are a normal action category, and all four signals are
available; pairing matches each outcome to the latest same-tick prediction (1592-1598 matched;
10-26 actions without prediction) and keeps evaluator snapshots out. Excluding the `environment`
sampling artifact and scoring only affected signals (`prediction_quality`, `skill_success`), both
detectors behave identically: they detect `skill_success` in 2/3 seeds (s0, s2; delays 81 and 73
ticks), miss s1 (both signals), and never detect `prediction_quality` (0/3). `action_distribution`
alerts are frequent but not direct rule-change detection. False-alarm alert counts before the
change are effect 49/28/52 vs count 32/24/47; the difference comes mainly from
`action_distribution` (25/27/28 vs 9/24/24) plus one environment alert per effect seed, while
`skill_success` counts match (23/0/23). With three seeds and high alert counts this is a small-n
ceiling/floor observation, not a method ranking. The environment alerts after A2 confirm the
baseline-subset artifact and are excluded from detection labels. E5a alerts are unlabeled; its
only unavailable entry is `no prediction_quality samples`. The synthetic calibration table
includes true changes in the low-score bins (4/327 effect, 8/331 count) and has small bins and one
empty bin; exact totals are 356, timings are not citable.

What it does not show: a calibrated probability on real traces, a stable low false-alarm rate, any
effect-vs-count advantage, a ranking between methods at n=3 seeds, causal or intentional
explanation, general intelligence, skill novelty, or any `test` result. The smallest next test:
matched-pair sampling or a change-free A2 control in the detection labels, per-signal delay/miss
with more seeds, and alert aggregation; defer real-trace calibration to later OBS/M2.

## Detector comparison: CUSUM, G-test, natural variability and aggregation (p126b, 2026-12-15)

New section; all results, thresholds, commands and manifests above are unchanged. Screening on
`train`/`val` only, not citable; timings were measured while the Docker suite ran in parallel
(not citable). Image `python:3.13.18-slim`, stdlib only, no new dependency and no Web Search.
Command, inputs and seeds: [manifest](../results/obs005-detectors-manifest.txt); raw JSON stays
in git-ignored `lab/runs/obs005-detectors.json` (not archived). Module: `lab/obs_analyst.py`
(`--detectors`, `write_i0_change_free_trace`, `cusum_detect`, `gtest_control`,
`aggregate_alerts`, `bootstrap_rate_per_1000`).

### Sources read for this section (no Web Search)

- Page, E. S. (1954), "Continuous Inspection Schemes", *Biometrika* 41(1-2), 100-115,
  [DOI](https://doi.org/10.1093/biomet/41.1-2.100): bibliographic metadata read through
  [Crossref](https://api.crossref.org/works/10.1093/biomet/41.1-2.100); the publisher full text
  returned HTTP 403. The tabular CUSUM equations and the rule of thumb `k` = half the shift were
  read from the [NIST/SEMATECH e-Handbook 6.3.2.3, CUSUM Control Charts](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc323.htm):
  `S_hi(i)=max(0,S_hi(i-1)+x_i-mu0-k)`, `S_lo(i)=max(0,S_lo(i-1)+mu0-k-x_i)`, alarm above `h`.
- G-test / log-likelihood ratio: [McDonald, *Handbook of Biological Statistics*, G-test of
  goodness-of-fit](https://www.biostathandbook.com/gtestgof.html) and
  [Wikipedia G-test](https://en.wikipedia.org/wiki/G-test): `G=2 sum O_i ln(O_i/E_i)`, additive
  LLR; both warn that expected counts below 5 / small totals make the chi-square reference
  inaccurate, so no chi-square p-value is claimed here.
- Killick, Fearnhead and Eckley (2012), "Optimal detection of changepoints with a linear
  computational cost", [arXiv abs](https://arxiv.org/abs/1101.1438), full text read at
  [ar5iv](https://ar5iv.labs.arxiv.org/html/1101.1438): PELT is an exact offline minimisation of a
  penalised segment-cost function; expected linear cost needs a linear penalty, independent
  segments and a number of changepoints growing with `n`; it requires choosing a cost and penalty.

**PELT decision:** not implemented in this tool, on a narrower ground than "the baselines never
failed": on the three changed `val` traces below the calibrated online baselines did fail (effect,
count and gtest miss all direct changes; CUSUM misses s1 and `prediction_quality`), so offline
multiple-change segmentation is a reasonable next candidate. PELT is deferred here because its
target is different (offline exact multiple-change segmentation over a whole series with a chosen
penalty/cost function), not a drop-in online alert for a ~600-2000-tick independent trace; it also
requires choosing a categorical cost and penalty, and its i.i.d.-segment assumption is strained by
autocorrelated, task-driven resident behavior. The next test below first tries a wider CUSUM grid
and stable baseline; if those fail, an offline PELT cost/penalty comparison is justified.

### Design

Each run is parsed, extracted and analyzed independently (fresh baseline, windows and detector
state; no state crosses runs; results aggregated only afterwards). Change-free traces are real I0
`ContextAgent` runs on one fixed rule set (`write_i0_change_free_trace`: `learn=32`, 120 depth-4
tasks, no B/return phase): 12 `train` runs (worlds 0-3 x seeds 0,1,2; all 12 behavioral
signatures distinct) and 12 `val` rows (worlds 1-4 x seeds 0,1,2) containing 10 distinct
trajectories: world 4 seeds 0,1,2 are identical, so seeds 1 and 2 are marked `duplicate_of
[4,0]` and excluded from rate sums/intervals (ranked/weighted once, not triple-counted). Changed
traces are the registered long `val` I0 protocol (world 0, seeds 0,1,2, A/B/A2 120/120/160;
change ticks 609/613/611 and 1211/1233/1204).

Four methods share the extracted resident evidence, window 10, baseline 1, persistence 2 and the
same alert aggregation rule: `effect` (total-variation/mean distance), `count` (max count
deviation), `gtest` (two-sample homogeneity G on baseline vs window category counts; discrete
signal values are categories) and `cusum` (two-sided standardized tabular CUSUM on per-sample
numeric value or categorical surprise `-ln p_base`, baseline mean/std with floor 0.1, allowance
`k=0.5` sigma; resets at tick runs/gaps and after an alert). **Aggregation rule fixed before the
run:** alerts of the same signal merge into one event when the next alert starts within 20 ticks
(2 windows) of the current merged event's end; raw alerts and merged events are reported
separately. Thresholds were chosen only on the 12 train change-free runs: for each method take the
smallest grid threshold with pooled aggregated events <= 2.0 per 1000 ticks (grids: effect/count
0.2..1.0 by 0.1; gtest 1,2,3,4,5,6,8,10,12,16,20,24,26; cusum 1,2,3,4,5,6,8,10,12,16,20,30); the
validation runs never enter selection. Rates use unique-trajectory totals and a run-level
bootstrap 95% percentile interval (2000 resamples, seed 0) to respect run/event clustering; the
kept `rate_per_1000` Wilson helper is explicitly approximate for independent trials and is not
used for the clustered summary. CPU timing covers `extract_evidence(records) + detector` (same
scope as `_long_analysis`, excluding JSON disk parsing and trace generation).

### Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: does aggregation plus thresholds calibrated on many independent change-free runs reduce the real I0 false-alarm problem, and do CUSUM/G-test beat the simple effect/count controls at the same false-alarm budget? Small compute (one pass per run, stdlib only). |
| 1 | Claim/limits: supports detector behavior on these fixed I0 `train`/`val` change-free runs and three changed `val` long traces; does not show general intelligence, intention/cause, transfer to other residents/families, calibrated probability, or any `test` result. |
| 2 | Shortcuts/leakage: detectors read resident events only (evaluator snapshots ignored); change ticks and `affected_signals` are used only after detection to score misses/delay; thresholds use `train` change-free runs only; each run has fresh baseline/state; aggregation rule and target rate fixed before the val run; no oracle in the agent. |
| 3 | Controls: existing `effect` and `count` window detectors on identical evidence/window/baseline/persistence; G-test LLR on categorical counts; two-sided CUSUM with fixed standardized allowance; same aggregation and same train-calibrated false-alarm budget; `environment` is reported and flagged as a resampling artifact, not silently dropped. |
| 4 | Discriminating difficulty: thresholds span sensitivity vs false alarms; natural variability is sampled across 4 worlds x 3 seeds; changed traces have only 3 seeds and maybe a floor; CUSUM hit its upper grid bound on train (2.23 > 2.0 target), so its budget is imperfect; differences < 0.2 are inconclusive. |
| 5 | Fair comparison: same evidence, window, baseline, persistence and aggregation; each method's threshold is the smallest meeting the same 2/1000 target on train; experiences, updates, predictions, CPU and memory reported separately; shared-suite timings are not citable. |
| 6 | Generalization: held-out `val` worlds 1-4 and seeds 0,1,2 for change-free rates; changed `val` world 0 seeds 0,1,2; `test` refused; no new task family. |
| 7 | Outcomes/uncertainty: per-run rows (world, seed, duplicate flag), per-signal event counts, raw vs aggregated counts, run-level bootstrap intervals over unique trajectories, per-seed changed rows with missed signals, delays and CPU/memory fields; not only aggregates. |
| 8 | Lifelong and cost: one I0 resident per run, no reset; change-free rows have 518-537 lived/delivered experiences, 0 replays, 397-425 updates, 21887-31281 predictions, 397-425 model observations, 5.7-7.8 MB traces; changed rows 1703-1714 lived, 0 replays, 1067-1075 updates, 67.8k-71.2k predictions; process peak RSS is a shared high-water mark. |
| 9 | Next experiment: since the online baselines failed on the changed traces, widen the CUSUM grid and test a stable post-practice baseline / per-task normalization with more worlds; if those still fail, compare an offline PELT cost/penalty segmentation on the same traces. |

### Results: thresholds selected on train change-free runs

12 distinct `train` runs, 8070 ticks. Target 2.0 aggregated events per 1000 ticks (pooled
over the four signals). Selected threshold is the first grid point meeting the target, else the
last grid point (by rule).

| method | grid | selected | train events | train rate/1000 | events by signal |
|---|---|---|---|---|---|
| effect | 0.2..1.0 | 0.8 | 15 | 1.859 | action 3, environment 12 |
| count | 0.2..1.0 | 0.5 | 14 | 1.735 | action 14 |
| gtest | 1..26 | 16.0 | 15 | 1.859 | action 3, environment 12 |
| cusum | 1..30 | 30.0 (cap) | 18 | 2.230 | action 8, skill 10 |

CUSUM did not reach the target within its grid (upper cap 30 chosen); this is a recorded
limitation, not hidden by retuning on val.

### Results: val change-free runs (12 rows, 10 unique trajectories, 6472 unique ticks)

Rates, raw alerts and events below use the 10 unique behavioral trajectories (world 4 seeds 1,2
are exact duplicates of world 4 seed 0 and are not triple-weighted); the per-run table still
shows all 12 rows with duplicate flags. Intervals are 2000-resample run-level bootstrap 95%
percentile intervals (seed 0), not binomial/Wilson intervals.

| method | threshold | raw alerts | aggregated events | rate/1000 | bootstrap 95% interval | action / env / pred / skill events |
|---|---|---|---|---|---|---|
| count | 0.5 | 88 | 14 | 2.163 | [0.615, 3.997] | 14 / 0 / 0 / 0 |
| effect | 0.8 | 45 | 23 | 3.554 | [1.983, 5.538] | 13 / 10 / 0 / 0 |
| gtest | 16.0 | 46 | 24 | 3.708 | [2.144, 5.680] | 14 / 10 / 0 / 0 |
| cusum | 30.0 | 332 | 17 | 2.627 | [2.001, 3.282] | 10 / 0 / 0 / 7 |

The last column is action / environment / prediction_quality / skill_success. Aggregation collapses
many repeated alarms (count 88->14, effect 45->23, gtest 46->24, cusum 332->17). Every unique
effect/gtest trajectory has one environment event (10 total): the environment baseline window is
a 10-sample subset of 32 distinct results, so later re-shuffled samples alarm even with fixed
rules. CUSUM alarms on action and success; prediction_quality is never flagged. Per-run rows
(replays 0 in all; model 1 context; CPU is analysis `extract_evidence(records)+detector` in us,
same scope as `_long_analysis`, excluding JSON load/generation; peak RSS is the process
high-water mark shared across rows, not isolated per seed/method; timings under parallel suite
load are not citable):

| world/seed | duplicate_of | ticks | lived/delivered | updates | predictions | trace bytes | model obs/log | peak RSS KiB | CPU us count/effect/gtest/cusum | events count/effect/gtest/cusum |
|---|---|---|---|---|---|---|---|---|---|---|
| w1/s0 | - | 626 | 520/520 | 403 | 22364 | 5673263 | 403/520 | 189136 | 308521/246638/310466/255535 | 1/4/4/2 |
| w1/s1 | - | 664 | 537/537 | 411 | 25746 | 6505201 | 411/537 | 189136 | 289451/286361/293389/289527 | 4/7/7/2 |
| w1/s2 | - | 638 | 525/525 | 414 | 23522 | 5957798 | 414/525 | 189136 | 263614/262029/269360/268791 | 3/4/4/2 |
| w2/s0 | - | 650 | 520/520 | 397 | 25379 | 6410022 | 397/520 | 189136 | 287161/285894/297435/285019 | 0/1/2/1 |
| w2/s1 | - | 689 | 518/518 | 398 | 31281 | 7846938 | 398/518 | 189136 | 353674/354887/360144/349208 | 0/1/1/1 |
| w2/s2 | - | 641 | 520/520 | 403 | 24886 | 6288706 | 403/520 | 189136 | 283385/275724/282979/278942 | 0/1/1/1 |
| w3/s0 | - | 629 | 519/519 | 422 | 22512 | 5711032 | 422/519 | 189136 | 258339/259964/261373/289719 | 0/1/1/3 |
| w3/s1 | - | 650 | 525/525 | 425 | 24900 | 6294121 | 425/525 | 189136 | 277694/292505/285315/276311 | 5/1/1/2 |
| w3/s2 | - | 647 | 519/519 | 420 | 25017 | 6320060 | 420/519 | 189136 | 279700/277986/285784/279289 | 1/1/1/2 |
| w4/s0 | - | 638 | 522/522 | 400 | 24711 | 6245739 | 400/522 | 189136 | 274828/273919/276283/275188 | 0/2/2/1 |
| w4/s1 | [4,0] | 638 | 522/522 | 400 | 24711 | 6245739 | 400/522 | 189136 | 277539/279557/279006/277776 | 0/2/2/1 |
| w4/s2 | [4,0] | 638 | 522/522 | 400 | 24711 | 6245739 | 400/522 | 189136 | 274443/273958/274425/274179 | 0/2/2/1 |

World 4 seeds 0,1,2 produced identical behavioral traces (same events/activities despite different
agent seeds); the reviewer-flagged duplicate is now explicit in the JSON `duplicate_of` field and
excluded from the summary rates/intervals.

### Results: changed val I0 long traces (world 0, 3 seeds)

Detection labels are the same as the long section: relevant signals `prediction_quality` and
`skill_success`; `environment` is an artifact/ceiling signal excluded from detection labels;
`action_distribution` is reported but not counted as direct change detection. Boundary-crossing
events are 0 in every row. False alarms are aggregated events before the first change tick; raw
alerts are in parentheses.

| seed | method | false alarms | missed / missed signals | delay ticks | events (raw) | detected signals |
|---|---|---|---|---|---|---|
| 0 | effect | 1 env (1) | 1 / pred, skill | null | 1 (1) | none |
| 0 | count | 0 (0) | 1 / pred, skill | null | 0 (0) | none |
| 0 | gtest | 1 env (1) | 1 / pred, skill | null | 3 (3) | none (2 env after change) |
| 0 | cusum | 1 skill (29) | 0 / pred | 68 | 3 (98) | skill_success |
| 1 | effect | 1 env (1) | 1 / pred, skill | null | 1 (1) | none |
| 1 | count | 0 (0) | 1 / pred, skill | null | 0 (0) | none |
| 1 | gtest | 1 env (1) | 1 / pred, skill | null | 3 (3) | none (2 env after change) |
| 1 | cusum | 1 action (4) | 1 / pred, skill | null | 3 (11) | none |
| 2 | effect | 1 env (1) | 1 / pred, skill | null | 1 (1) | none |
| 2 | count | 0 (0) | 1 / pred, skill | null | 0 (0) | none |
| 2 | gtest | 1 env (1) | 1 / pred, skill | null | 3 (3) | none (2 env after change) |
| 2 | cusum | 1 skill (29) | 0 / pred | 59 | 4 (99) | skill_success |

Per-seed changed-trace rows (experiences/replays/updates/CPU/memory separate; traces generated
by `write_i0_long_trace`; CPU scope now matches `_long_analysis`: `extract_evidence + detector`,
so ~0.77-0.89 s rather than the earlier detector-only ~8-13 ms; timings under parallel suite
load are not citable):

| seed | ticks | records | solved A/B/A2 | lived/delivered | replays | updates | predictions | model ctx/log/obs | trace bytes | gen CPU us | analysis CPU us effect/count/gtest/cusum | peak RSS KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2004 | 72211 | 119/119/160 | 1704/1704 | 0 | 1068 | 68596 | 2/1704/877 | 17017094 | 5033174.52 | 774296/778216/779451/770059 | 248832 |
| 1 | 2026 | 74842 | 119/117/160 | 1714/1714 | 0 | 1075 | 71195 | 2/1714/887 | 17636070 | 5164316.18 | 795365/890376/867614/800381 | 350208 |
| 2 | 1997 | 71366 | 119/120/160 | 1703/1703 | 0 | 1067 | 67759 | 2/1703/878 | 16817970 | 5102169.27 | 765767/792914/774980/799524 | 350208 |

Change ticks are 609/1211 (s0), 613/1233 (s1), 611/1204 (s2); evidence samples per seed are
action 1908/1930/1901, environment 96, prediction_quality 1598/1592/1594, skill_success
1608/1618/1607. CUSUM raw skill alerts (98/99) collapse to few events via aggregation (3/4),
showing the aggregation rule matters; effect/gtest miss all direct changes at their calibrated
thresholds and spend their budget on the environment resampling artifact.

### Research validity (after)

What it shows: on 12 change-free `val` rows with only 10 unique trajectories (world 4 duplicate
not triple-weighted), aggregation plus train-calibrated thresholds gives 2.16-3.71 aggregated
false-alarm events per 1000 unique ticks with run-level bootstrap intervals (raw alerts 45-332 on
unique trajectories before aggregation), with overlapping intervals and a small-n ceiling;
`count` is the quietest control (2.163 [0.615,3.997], action windows only) yet detects 0/3 changed
runs at its calibrated threshold. `effect` and `gtest` give nearly identical rates (3.554 vs
3.708; difference 0.154 < 0.2 inconclusive) and both include one environment resampling event per
unique trajectory (10 total), confirming natural variability between tasks/windows is a main
false-alarm source. CUSUM is the only detector that finds `skill_success` in 2/3 changed seeds
(delays 68 and 59 ticks; s1 missed), with 2.627 [2.001,3.282] false-alarm events/1000 on val,
but it hit its 30-sigma grid cap on train (2.23 vs 2.0 target) and produced 332 raw alarms on
unique val trajectories that aggregation reduced to 17 events. No method detects
`prediction_quality` (0/3); all miss s1. The online baselines did fail on the changed traces, but
PELT is still not implemented here because it is an offline multiple-change penalized segmentation
with a chosen categorical cost/penalty, not an online replacement; the next test below widens
CUSUM/baseline first and only then justifies PELT. What it does not show: a method ranking at 10
unique change-free trajectories/3 changed seeds, transfer beyond I0 world 0/val worlds 1-4,
calibrated probabilities, a stable low-rate detector without aggregation, cause/intention,
general intelligence, or any `test` result. Process peak RSS is shared; timings are not citable.
The smallest next test: widen the CUSUM threshold grid and add a stable post-practice baseline
(or per-task normalization) with more independent worlds; if those still fail, compare an
offline PELT cost/penalty segmentation on the same traces.

## After merge with #139 (m140, 2026-12-15)

New section; all p126b numbers above are unchanged. Re-ran the manifest command
`python -m lab.obs_analyst --detectors --out lab/runs/obs005-detectors.json` on the merged tree
(#140 detector comparison + #139 per-run analysis + main #114), in Docker
`python:3.13.18-slim` (`--network none`, `PYTHONDONTWRITEBYTECODE=1`), `train`/`val` only,
`test` refused; timings are under parallel suite load (not citable). Results below are read
from the JSON output, not memory. The merge keeps one CUSUM and one G-test implementation and
applies #139's `(run, world, resident)` separation to `effect`, `count`, `gtest` and `cusum`
(including run-scoped alert aggregation); the regression tests compare a run alone with the
same run combined with another in both orders.

**Discrepancy with p126b:** main #114's shared planning budget changes the generated I0
traces, so the rerun is not a numeric reproduction of the pre-merge pilot. Train change-free
ticks are 8337 (was 8070); val unique ticks 6509 (was 6472). Selected thresholds changed for
count 0.5 -> 0.6 and gtest 16.0 -> 20.0; effect stayed 0.8 and CUSUM stayed at its 30.0 grid
cap. Train selection:

| method | threshold | train events | rate/1000 | by signal |
|---|---|---|---|---|
| effect | 0.8 | 14 | 1.679 | action 2, environment 12 |
| count | 0.6 | 9 | 1.080 | action 9 |
| gtest | 20.0 | 12 | 1.439 | environment 12 |
| cusum | 30.0 (cap) | 22 | 2.639 | action 9, skill 13 |

Val change-free summary (12 rows, 10 unique trajectories, 6509 unique ticks; run-level
bootstrap 95% over unique trajectories):

| method | threshold | raw alerts | events | rate/1000 | CI95 | action / env / pred / skill events |
|---|---|---|---|---|---|---|
| count | 0.6 | 72 | 9 | 1.383 | [0.0, 2.781] | 9 / 0 / 0 / 0 |
| effect | 0.8 | 47 | 27 | 4.148 | [2.432, 6.446] | 17 / 10 / 0 / 0 |
| gtest | 20.0 | 19 | 19 | 2.919 | [1.983, 4.117] | 9 / 10 / 0 / 0 |
| cusum | 30.0 | 339 | 16 | 2.458 | [1.975, 2.937] | 9 / 0 / 0 / 7 |

The old p126b val rates were count 2.163/14 events, effect 3.554/23, gtest 3.708/24 and cusum
2.627/17; the change is consistent with new traces rather than method changes, and no new
method ranking is claimed (`effect` vs `gtest` now differ by 1.229 > 0.2, but on a different
generated trace with small n=10 unique trajectories and overlapping intervals; differences
<0.2 such as cusum 2.458 vs old 2.627 = 0.169 remain inconclusive). Per-row table (all rows:
replays 0, model contexts 1, shared process peak RSS 381172 KiB, not isolated per row; CPU is
analysis `extract_evidence + detector` us, not citable):

| world/seed | duplicate_of | ticks | lived/delivered | updates | predictions | obs/log | trace bytes | events count/effect/gtest/cusum | CPU us count/effect/gtest/cusum |
|---|---|---|---|---|---|---|---|---|---|
| w1/s0 | - | 638 | 525/525 | 407 | 23861 | 407/525 | 6039734 | 2/5/4/2 | 267439.62/265055.76/270264.50/269558.63 |
| w1/s1 | - | 671 | 533/533 | 409 | 26360 | 409/533 | 6654774 | 4/8/4/2 | 298078.27/293934.28/297756.92/293734.83 |
| w1/s2 | - | 640 | 524/524 | 413 | 24058 | 413/524 | 6087865 | 3/3/2/2 | 269481.20/268352.03/267309.09/265952.66 |
| w2/s0 | - | 653 | 520/520 | 397 | 26103 | 397/520 | 6585907 | 0/1/1/1 | 300320.84/288132.70/305683.59/288152.43 |
| w2/s1 | - | 693 | 518/518 | 398 | 31570 | 398/518 | 7917899 | 0/1/1/1 | 350713.29/344707.65/345634.95/349568.06 |
| w2/s2 | - | 644 | 520/520 | 403 | 25600 | 403/520 | 6462174 | 0/1/1/1 | 283492.48/284193.55/289702.45/283935.17 |
| w3/s0 | - | 630 | 519/519 | 422 | 23212 | 422/519 | 5880768 | 0/1/1/2 | 256549.80/257187.64/259948.02/256808.38 |
| w3/s1 | - | 650 | 525/525 | 425 | 25489 | 425/525 | 6436754 | 0/1/1/2 | 284190.92/283393.98/284465.55/283699.12 |
| w3/s2 | - | 647 | 519/519 | 420 | 25331 | 420/519 | 6396413 | 0/3/2/2 | 279155.84/278543.81/282028.05/281507.03 |
| w4/s0 | - | 643 | 522/522 | 400 | 25355 | 400/522 | 6402842 | 0/3/2/1 | 282532.44/279848.57/282979.64/280537.72 |
| w4/s1 | [4,0] | 643 | 522/522 | 400 | 25355 | 400/522 | 6402842 | 0/3/2/1 | 287322.18/283340.03/284109.12/280492.03 |
| w4/s2 | [4,0] | 643 | 522/522 | 400 | 25355 | 400/522 | 6402842 | 0/3/2/1 | 281929.52/280736.55/281315.74/280619.30 |

Changed val rows (world 0 seeds 0/1/2; experiences/replays/updates/CPU/memory separate; peak
RSS 381172 KiB is the shared process high-water mark):

| seed | ticks | records | solved A/B/A2 | lived/delivered | replays | updates | predictions | ctx/log/obs | trace bytes | change ticks | gen CPU us | analysis CPU us effect/count/gtest/cusum |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2018 | 74463 | 119/119/160 | 1702/1702 | 0 | 1068 | 70836 | 2/1702/877 | 17547792 | 612/1220 | 5126222.15 | 795425.94/790673.17/804529.76/791199.15 |
| 1 | 2046 | 76610 | 119/117/160 | 1713/1713 | 0 | 1076 | 72944 | 2/1713/887 | 18053299 | 616/1248 | 5163306.53 | 823384.95/811944.89/813837.12/809327.03 |
| 2 | 2013 | 73771 | 119/120/160 | 1703/1703 | 0 | 1067 | 70148 | 2/1703/878 | 17384866 | 614/1215 | 5061923.76 | 788707.90/783471.00/787221.23/781247.95 |

Changed detection results: `environment` remains an artefact/ceiling signal excluded from
direct-change labels; `prediction_quality` is never detected. Effect/gtest each report 1
environment false alarm per seed and miss both relevant signals on all seeds; count reports 0
false alarms and misses on all seeds. CUSUM detects `skill_success` on seed 0 (delay 68, 1
skill false alarm, 29 raw false alarms, 98 raw alerts total, 3 events) and seed 2 (delay 61,
1 skill false alarm, 29 raw false alarms, 99 raw alerts total, 4 events), and misses on seed 1
(1 action false alarm, 3 raw false alarms, 10 raw alerts total, 3 events); all boundary
crossings are 0. Old p126b delays were 68/59; the seed-2 59 -> 61 change (2 ticks) is not
interpreted beyond the trace change.

### Research validity (before rerun)

- 0 Information value: does merging #140 with #139 preserve both per-run analysis and the
  detector comparison, and do the recorded pilot numbers still hold? Small compute on existing
  `train`/`val` traces; worth it because a hidden change (main #114) would otherwise be
  misreported as a detector regression.
- 1 Claim/limits: supports detector behavior on these generated I0 `train`/`val` traces and
  per-run isolation; does not show general intelligence, causality/intention, calibrated
  probabilities, transfer to other families, or any `test` result.
- 2 Shortcuts/leakage: detectors read resident events only; evaluator snapshots ignored;
  thresholds chosen only on `train` change-free runs; change ticks used only after detection;
  no oracle in the agent; `test` refused by CLI and trace generator.
- 3 Controls: existing `effect` and `count` window detectors on identical evidence/window/
  baseline/persistence; G-test categorical LLR; two-sided standardized CUSUM; same aggregation
  and train-calibrated false-alarm budget; unchanged old random/ceiling controls remain
  untouched in earlier pilot docs. Ceiling is not applicable to this detector metric beyond
  the marked `environment` artefact/ceiling signal; no capability ceiling is claimed.
- 4 Difficulty: small n (10 unique change-free trajectories, 3 changed seeds), CUSUM still at
  its 30 grid cap (2.639 > 2.0 target), no saturation claim; differences <0.2 inconclusive.
- 5 Fair comparison: same evidence/window/baseline/persistence/aggregation and same train-only
  selection target; experiences, updates, predictions, CPU and shared RSS reported apart.
- 6 Generalization: held-out `val` worlds 1-4 seeds 0-2 and changed `val` world 0 seeds 0-2;
  `test` refused; no new task family.
- 7 Outcomes/uncertainty: per-row and per-seed tables, duplicate flags, per-method events and
  raw alerts, bootstrap 95% intervals over unique trajectories, misses/delays and explicit
  unavailable/limitations.
- 8 Lifelong/cost: one I0 resident per run without reset; change-free rows 518-533 lived/
  delivered experiences, 0 replays, 397-425 updates, 23212-31570 predictions, 5.88-7.92 MB
  traces; changed rows 1702-1713 lived, 0 replays, 1067-1076 updates, 70148-72944 predictions.
- 9 Next test: unchanged p126b next step (wider CUSUM grid/stable baseline with more worlds,
  then offline PELT only if needed); no new experiment added by this merge.

### Research validity (after merge)

What the rerun shows: the merged tree keeps one G-test/CUSUM implementation and applies the
same per-run isolation to all four public detectors, with order/presence-invariance and
run-scoped aggregation covered by tests; the real `train`/`val` rerun gives the numbers above
and explicitly explains the discrepancy from p126b as the main #114 behavior change (train
8070->8337 ticks, val 6472->6509 unique ticks, thresholds count/gtest shifted). What it does
not show: any method ranking on the old traces (they were regenerated), calibrated probability,
causal/intention claims, general intelligence, transfer beyond these `val` worlds/seeds, or any
`test` result; `environment` alerts remain resampling artefacts excluded from labels, and the
p126b rules (`<0.2` inconclusive, CUSUM cap, PELT deferral) are preserved. The smallest
next test stays the p126b one: widen CUSUM/baseline with more independent worlds, then compare
an offline PELT cost/penalty only if those still fail.
