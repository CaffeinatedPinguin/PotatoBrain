# Questions for reviewer

Questions these data do not settle (answer with evidence ids or abstain):

1. Evidence was truncated by export limits (fragments, evaluator truth or unavailable lists); which omitted records would a reviewer need to test the alert explanation?
2. Which alert(s), if any, reflect a real behavior change rather than sampling noise, a rare event, missing data or an environment/task change? Alerts are correlation only.
3. Analyst confidence labels are not calibrated probabilities; what evidence would be needed to calibrate them, and which claims require abstention?
4. Evaluator truth is separated and marked; can it explain a resident change only as a hypothesis that still needs a resident-visible test?
5. Missing records and `unavailable` entries are explicit; the data do not show whether absence of an alert means no change or insufficient/missing samples.
6. Fragments are bounded around alerts, not full history; what records outside the fragments would change the conclusion?
7. Generalization beyond the supplied trace/split is untested; no `test` split is used.
8. This export is read-only instrumentation: it measures no resident learning, replay, memory update or general intelligence.
9. Independent runs are analysed separately by (run, world, resident); do the per-run table and summary support the conclusion, and does any alert depend on run order?
