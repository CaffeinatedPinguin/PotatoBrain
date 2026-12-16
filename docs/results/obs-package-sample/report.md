# Observation export report

## Goal
Deterministic read-only export of a schema v1 observation trace for analysis by a human or an external AI; no local model, API, network or autonomous experiment execution.

## Method
- Validated trace schema v1: 4284 records (4284 events, 0 snapshots).
- Resident records and evaluator-only truth are kept in separate marked sections; evaluator records are never resident evidence.
- Independent runs are grouped by (run, world, resident) and analysed separately; windows, baselines and detector state never cross runs.
- Non-AI analyst (`effect`) read resident events only and produced 1 alert(s).
- Evidence is cut around alerts in bounded fragments (max 1 fragments, 2 records each, 1024 bytes) with event ids and refs; bounds also cap evaluator truth records, metric lists, result payloads and listed alerts.
- Missing records, `unavailable` events and sequence gaps are explicit; absence of evidence is not evidence of no change.

## Results
- Records: 4284 total; resident=4284, evaluator=0; evaluator truth exported separately: 0.
- Alerts: 1 listed, 2 total; unavailable markers: resident=0 (+28 omitted), evaluator=0 (+0 omitted), sequence gaps=0 (+0 omitted).
- Evidence fragments: 0 (records=0, truncated=true, bytes=904).
- Selected evidence (`selected_evidence.json`): 2 record(s) from 4284 matched, truncated=true, bytes=2221; global report and evidence limits are unchanged.
- alert-001: signal=environment, seq_range=[2792, 2811], tick_range=[98, 117], effect=1.0, confidence='high' (uncalibrated label, not a probability), evidence_seqs=1.
- ... 1 alert(s) omitted by max_alerts=1; see manifest limits.
- Experiment result JSON input omitted by max_results_bytes=64 (see metrics.json and manifest hash).

## Runs
- 1 independent run(s) analysed separately (run/world/resident); aggregate built from finished per-run results only.
- Aggregate: 2 alert(s), 2 unavailable entry(ies), 4284 records.

| run | world | resident | resident records | alerts | unavailable |
|---|---|---|---|---|---|
| i1-stage6-self-val-w00-s0 | val:0 | i1-stage6-self-s0 | 4284 | 2 | 2 |

## Limitations
- Alerts are window-statistic correlation evidence; they do not establish cause, intention, skill novelty or general intelligence.
- Analyst confidence is an uncalibrated heuristic label, not a probability.
- Fragments are a bounded sample around alerts, not full history; truncation is flagged. All evidence lists, metric lists, results payloads and report alert lines are bounded.
- Only the supplied trace is analysed; no `test` split is accepted and no resident experiences, learning updates or replays are added by this read-only export.
- Evaluator truth is separated and marked; it is not resident evidence and cannot be fed back to a resident.

## Questions for reviewer
See questions.md for what these data do not settle.
