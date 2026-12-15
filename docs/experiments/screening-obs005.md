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
