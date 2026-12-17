# OBS semantic signal verification (ob4, not citable)

Checks whether the two corrected semantic signals correspond to the phenomena they name.
Implementation: `lab/obs_analyst.py` (`_semantic_signal_samples`, `semantic_signal_audit`);
tests: `lab/tests/test_obs_package.py` (`Ob4Test`). Existing OBS results, thresholds and detector
settings are unchanged; CUSUM/PELT tuning is paused until the signals are confirmed on a
controlled trace. Only `val`/synthetic traces are read; `test` is refused.

## Definitions checked

- `prediction_error`: `1 - matched_fraction(prediction, result)` for a resident logged
  prediction of `(item, op)` paired with the same-tick `observed`/`outcome` result in the same
  run and contiguous sequence segment. Predictions for unknown transitions are logged as
  `unavailable`, not as errors. Bit-vector score is the fraction of equal entries; length
  mismatch scores 0 (error 1.0).
- `unmet_predicted_consequence`: `1` when the executed action `(item, op)` has a logged
  prediction at the same tick and that prediction precedes the action, and the outcome result
  differs from the predicted vector; `0` when it matches. No action event, no prediction, a
  prediction after the action, a sequence gap, or another run yields no sample (abstention, not
  0/1). Predictions and actions are scoped by `(run, world, resident)` and cleared across
  sequence gaps.

## Known-case audit (unit cases)

| case | prediction_error | unmet_predicted_consequence | note |
|---|---|---|---|
| exact match | 0.0 | 0 | prediction matches result |
| one-bit mismatch | 0.5 | 1 | bit-fraction error, unmet consequence |
| prediction after action | 0.5 | [] | prediction does not justify the action |
| missing prediction | [] | [] | no logged prediction: unavailable, not an error |
| unavailable prediction | [] | [] | `what=prediction` marker, not an error |
| observed without action | 0.5 | [] | observation error has no consequence claim |
| sequence gap | [] | [] | gap breaks pairing |

## Discrepancies and limits

1. `prediction_error` conditions on trace pairs where a prediction record exists; unknown or
   missing predictions are marked `unavailable` and do not enter the mean. A rule change that
   makes the model return `None` therefore lowers/changes sample count instead of producing an
   error sample; compare sample counts and `unavailable` markers before reading a diff.
2. `prediction_error` is bit-fraction error over the 8-bit transition result, not a binary
   all-or-nothing error; a one-bit change contributes `0.125` (two-bit test `[1,0]` vs `[0,0]`
   is `0.5` in the audit because the test uses 2-bit vectors).
3. `unmet_predicted_consequence` only exists for executed actions with an action event and a
   same-tick prediction logged before the action. Plans reused on a later tick without a fresh
   prediction, direct observations without an action event, and frozen task plays whose
   environment outcome is not observed by the resident are absent rather than counted as
   unmet. Detector-based tuning on these signals remains paused.
4. `failed_plan` and `skill_success` are reported alongside but are not redefined here; their
   existing definition is unchanged.

## Results (ob4 gate JSON)

`semantic_signal_audit()` printed from the `Ob4Test` gate run: `all_match: true` for all seven
known cases; observed values: exact match `prediction_error [0.0]`, `unmet [0]`; one-bit
mismatch `[0.5]`, `[1]`; prediction after action `[0.5]`, `[]`; missing prediction `[]`, `[]`;
unavailable prediction `[]`, `[]`; observed without action `[0.5]`, `[]`; gap breaks pair `[]`,
`[]`. The real I1d pilot trace selected evidence had record types action, hypothesis, observed,
outcome and prediction with 83 bounded records (tick range 0-164) and resident-only view; see
[obs-package.md](obs-package.md) and
[obs-i1d-package-manifest.txt](../results/obs-i1d-package-manifest.txt). Timings are not
citable; no detector thresholds were changed.

## ob4 r2 note: separate context identity from knowledge updates

The round-1 trace fields `memory_updated`/`context_changed` are now derived from two distinct
facts: `knowledge_updated` (stored pair result changed/added; `knowledge_result_before/after`)
and `context_identity_changed` (active context/cause identity changed; `context_before/after`).
Selected evidence emits separate derived event types `knowledge_update` and `context_change`
(`parent_event_id`, `derived: true`) instead of one combined observed/outcome flag; old field
names remain as compatible aliases. The new `val` pilot trace reports 120 `knowledge_updated`
and 0 `context_identity_changed` over 318 processed observed/outcome events, which explains
why the earlier version had mislabeled knowledge/version updates as context changes. All
known-case semantic audit results above stay unchanged and green; detector tuning remains
paused. See the r2 section of [obs-package.md](obs-package.md) and
[obs-i1d-package-manifest.txt](../results/obs-i1d-package-manifest.txt).

## Research validity (before/after)

Value: verifies on controlled known cases that the two signals mean what their names claim and
records the remaining discrepancies before any further detector work. Claim/limits: supports
the definitions and per-run/gap/ordering isolation on synthetic known cases; does not prove
causal alert calibration or resident capability. Controls: exact match, one-bit mismatch,
ordering, unavailable/missing prediction, observation-only and gap cases; existing tests remain.
Shortcuts/leakage: only resident events are read; evaluator records are ignored; no oracle in a
resident; `test` refused in the package/selection paths. Generalization: only unit/synthetic
known cases plus the small `val` pilot package; no `test`, no new mechanism. Outcomes: per-case
observed values are printed from the `ob4` gate test JSON (table above), deterministic repeat
checked by tests. Decision: keep the corrected scoping/ordering; document the discrepancies;
pause CUSUM/PELT tuning.
