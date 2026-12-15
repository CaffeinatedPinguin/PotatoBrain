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
