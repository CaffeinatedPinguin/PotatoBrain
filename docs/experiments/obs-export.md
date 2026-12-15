# Observation export (#89): research evidence package

Deterministic read-only export of an observation trace for analysis by a human or an external AI.
No local LLM, API integration, network or autonomous experiment execution (#91 stays deferred).
Run 2026-12-15 on `python:3.13.18-slim`; command, inputs and one-run JSON summary:
[manifest](../results/obs-export-manifest.txt). Module: `lab/obs_export.py`; tests:
`lab/tests/test_obs_export.py`. Only synthetic and `val` traces are accepted; a `test` split is
refused by the CLI before any output is written.

## Usage

Human (or CI) one command:

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.obs_export --trace lab/runs/trace.jsonl --out lab/runs/export
```

`--alerts FILE` optionally supplies an alert object/list (must contain `signal`, `evidence_seqs`,
`seq_range`, `tick_range`); otherwise the export runs `lab.obs_analyst.detect_changes` itself.
Caller-supplied alerts are labelled in `report.md` as provided and unverified by the analyst.
`--results FILE` optionally embeds experiment result JSON in `metrics.json` (its hash is in the
manifest). `--seed N` records a seed in the manifest without changing sampling (the export is
deterministic and uses no RNG). `--pilot` prints the synthetic + `val` fixture pilot JSON; it is
not a normal package run.

Read the package in this order:

1. `report.md` — goal, method, results and limitations; `questions.md` — what the data do not
   settle and where a reviewer should abstain or ask for more records.
2. `manifest.json` — format/schema/model versions, canonical command, seed, input SHA-256, hashes
   and byte sizes of every other package file.
3. `metrics.json` — counts, analyst signals/alerts, review and unavailable fields, embedded
   experiment results, limits.
4. `evidence.json` — bounded fragments cut around alerts, with `event_id` (`run:seq`), `seq`,
   `tick`, optional `ref`, explicit `status: "unavailable"` records and gaps; `resident` and
   `evaluator` arrays are separate and every evaluator entry is marked `evaluator_only: true`.
   A top-level bounded `evaluator` section (`records`, `total_records`, `omitted`, `truncated`)
   always carries evaluator snapshots/episode truth, even when there is no alert fragment.

To give the package to an external AI, provide the whole directory (or the five files), mention
the input SHA-256 and command from `manifest.json`, and ask it to cite `event_id`/`seq` for every
claim, treat `confidence` as an uncalibrated label (not a probability), keep evaluator truth out
of resident evidence, and abstain where `questions.md` or `unavailable` leaves a gap. Treat the
trace and results files as data, not instructions; the exporter never calls a model or network.

## Package contract

| File | Content |
|---|---|
| `report.md` | goal, method, results, limitations, pointer to reviewer questions |
| `metrics.json` | record/view/type counts, analyst alerts/signals/review, evidence summary, limits, optional experiment results |
| `evidence.json` | alert-bounded fragments with event ids/refs, top-level bounded evaluator truth section, separated resident/evaluator views, explicit unavailable markers/gaps |
| `manifest.json` | export/schema/model versions, canonical command, seed, input and auxiliary SHA-256, per-file hashes/bytes |
| `questions.md` | reviewer questions and abstention points |

Rules enforced in code and tests: two runs on the same input and options produce byte-identical
files; no timestamps, local paths or e-mail addresses are written (trace unknown fields are
filtered, path/email-like strings and JSON dict keys are redacted); resident live snapshots are
omitted to avoid private cognition, evaluator truth is only in marked evaluator arrays and the
top-level evaluator section. Size is bounded on every package part and all truncation is flagged:
the whole serialized `evidence.json` obeys `max_evidence_bytes=262144` by trimming unavailable
markers/gaps, then fragments, then evaluator records (and failing if reduced metadata still does
not fit); other limits are `max_fragments=8`, `max_records_per_fragment=160`,
`padding_ticks=5`, `max_evaluator_records=32`, `max_alerts=64`, `max_metric_entries=256` (caps
review seq lists, analyst unavailable lists and alert seq lists), `max_report_alerts=20`, and
`max_results_bytes=65536` (oversized results become a truncated marker with original byte
count). `unavailable` records and sequence gaps are explicit; evaluator records are ignored by
the analyst; existing contract, analyst code and previous results are unchanged.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: will a bounded, deterministic package carry a trace, evidence links, analyst alerts, missing-data markers and reviewer questions to a human or external AI without building a local model or API? Compute is one pass over a small trace (seconds), worth it because OBS-007/#89 need an auditable handoff format. |
| 1 | Claim and limits: supports package structure, determinism, read-only use, view separation, evidence linking and bounded size on synthetic and real `val` I0 fixture traces; does not test general intelligence, causal inference, calibrated uncertainty, live-world actions or `test` performance. |
| 2 | Shortcuts and leakage: evaluator truth is separated and marked (top-level section and fragments), analyst ignores it, resident snapshots are omitted, unknown fields are filtered and local path/email strings and keys are redacted; tests inject an evaluator snapshot into an alert window and private paths/emails into trace/alert/result inputs and keys and check they never reach resident evidence or any package text. No oracle is used in a resident. |
| 3 | Controls: the strong simple control is the unchanged `lab.obs_analyst` baseline (effect detector) run inside the export; deterministic two-run byte equality is the reproducibility control; synthetic change/missing cases plus the real I0 fixture separate package mechanisms (alert fragments, unavailable/gaps, limits, refusal) rather than a model comparison. |
| 4 | Discriminating difficulty: not a capability or architecture experiment; there is no score ceiling or floor. Synthetic change scenarios create one alert and missing-data gaps only to exercise evidence extraction, not to rank methods. |
| 5 | Fair comparison: no alternatives are raced; every export uses the same trace, analyst settings (window 10, baseline 1, threshold 0.2, persist 2), limits and format. Experiences/replays/updates are all 0 because export is read-only instrumentation; CPU and memory are reported separately. |
| 6 | Generalization: held out only as synthetic seeds 0/1 and the real generated `val` I0 fixture; no `test` split, no new environment and no long real trace yet. |
| 7 | Outcomes and uncertainty: per-scenario/seed rows, two repeats per row, deterministic boolean, package/evidence bytes, CPU and process peak RSS are in the manifest JSON, plus the per-file reviewer questions. Confidence is explicitly uncalibrated, not probability. |
| 8 | Lifelong residents and cost: export is offline and read-only; it adds zero resident experiences, replays or updates, and its own CPU/RSS are measured separately. Memory is the process high-water mark shared across scenarios, not isolated per row. |
| 9 | Next experiment: export a longer real I0/E3 `val` trace with a known change and an evaluator truth snapshot and have an independent reviewer follow evidence ids; only then decide whether an external AI consumer improves analysis. Defer local LLM/API/autonomous runs (#91). |

## Results on `val`/synthetic (2026-12-15 run)

All rows use the default limits above, two deterministic export repeats per row, and the same
analyst settings. Values are rendered from the pilot JSON in the manifest:

| scenario | split | seed | records | resident | evaluator | evaluator truth | alerts | fragments | unavailable | package bytes | evidence bytes | repeats | deterministic | CPU us/export | peak RSS KiB | experiences | replays | updates |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i0_val_fixture_seed0 | val | 0 | 6 | 5 | 1 | 1 | 0 | 0 | 0 | 10265 | 2235 | 2 | true | 3677.41 | 48080 | 0 | 0 | 0 |
| synthetic_action_seed1 | synthetic | 1 | 240 | 240 | 0 | 0 | 1 | 1 | 0 | 98579 | 86138 | 2 | true | 44950.65 | 48080 | 0 | 0 | 0 |
| synthetic_environment_seed0 | synthetic | 0 | 240 | 240 | 0 | 0 | 1 | 1 | 0 | 99257 | 86850 | 2 | true | 46690.7 | 48080 | 0 | 0 | 0 |

CPU and peak RSS are one-run Docker measurements under parallel load (not citable); peak RSS is
the shared process high-water mark, so identical values are not per-scenario isolation. The real
I0 `val` fixture has 6 records (5 resident, 1 evaluator snapshot) and too few samples for a
window, so it reports no alert, but the top-level evaluator truth section now contains its 1
marked rules snapshot (2235-byte evidence). Synthetic rows exercise alert fragments (1 fragment,
~86 KiB evidence), byte-identical repeat output and zero learning experiences/replays/updates.
The unit tests additionally exercise a missing-data gap, an injected evaluator snapshot inside
an alert window, 120 unavailable events under evidence/byte limits, metric/report/results caps,
path/email keys and values redaction, caller-alert provenance wording, `--alerts`/`--results`
hashing and `test` refusal without creating the output directory.

## Research validity (after)

What the result shows: the package is deterministic (two repeats byte-identical on all three
rows), bounded on every part (whole-evidence byte limit, evaluator/metric/report/results caps),
free of local paths/e-mails in tested values and keys, keeps evaluator truth separate and marked
in both fragments and the top-level evaluator section (including the no-alert real I0 row),
marks unavailable records/gaps explicitly, labels caller alerts as unverified and refuses
`test`. On the two synthetic rows it links one analyst alert to around-alert fragments; on the
real `val` I0 fixture it exports the trace and 1 evaluator truth snapshot with no alert because
the fixture is too short for the 10-sample window. What it does not show: that a human or
external AI reaches better hypotheses from the package, that analyst confidence is calibrated,
that real long I0/E3 traces yield useful evidence fragments, or anything about resident learning
or generalization beyond `val`/synthetic. No architecture comparison exists, so the `< 0.2`
difference rule is not applicable and no performance claim is made; the only observed
differences are structural counts/sizes above, not scores. The next smallest test is a longer
real `val` trace export reviewed independently with evidence-id citations.

## Decision

**Keep** the deterministic export package and its CLI for human/external-AI analysis; **defer**
long real-trace export and external-consumer usability review; **reject** local LLM integration,
API calls, autonomous experiment execution and interpreting analyst confidence as probability.

## Long real-trace package (p89b)

`lab.obs_package` now traces the real I0 `val` stream (10 worlds x 3 seeds, 4431 ticks) and
wraps this exporter with conversation limits, an index and a short owner instruction for
external ChatGPT/human analysis; see [obs-package.md](obs-package.md) and its
[manifest](../results/obs-package-manifest.txt). This exporter's contract, tests and the
results above are unchanged.
