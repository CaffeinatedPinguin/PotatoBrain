# Observation contract (OBS-001, schema v1)

Versioned read-only boundary between the lab and a future recorder/viewer/analyser: JSON Lines,
stdlib only, no transport/storage commitment. Producers are `lab/trace.py` and
`lab/trace_adapters.py`; fixtures in `lab/tests/fixtures/trace/` are generated through the adapters
from real `val` world/episode data and compared with committed files by tests. Raw traces stay out of Git.

## Envelope and payload schemas

Every record is one JSON object. Required fields: `v` (`1`), `kind` (`event` durable append-only
or `snapshot` live latest state), `run`, `world`, `resident` (non-empty identities), `tick`
(simulation tick, non-negative, non-decreasing), `seq` (per-run append sequence from 0), `type`
(event category or `snapshot`), `view` (`resident` local view or `evaluator` truth only), `data`
(object). Optional fields: `wall_ms` (monotonic wall milliseconds since writer start; omit for
deterministic fixtures), `ref` (sequence number of an earlier existing record), `model` (model or
component version). Unknown fields are ignored and preserved within v1. Named future fields
(not implemented): `sensors`, `physiology`, `learning`.

Minimal `data` schemas validated by `check_record`:
- `observed`: skill `item` (int list), `op` (int), `result` (int list), or grid `observation` (int list).
- `prediction`: `item`, `op`, `prediction` (int list); `hypothesis`: `plan` (int list; for E3 the plan before
  consumption, including the executed action; a bump invalidates the old plan before it is logged).
- `action`: `action` (int), optional `proposed` (int), `forced` (bool). I0 also carries `item`/`goal`; E3
  records the action actually executed by the session (`proposed` is the agent choice, `forced` the override).
- `outcome`: grid `reward` (int) and `done` (bool), or skill `item`/`op`/`result`.
- `unavailable`: `what` (str) or `reason` (str); gap markers may add `missing` (int).
- `episode`: durable evaluator-only event (`view: "evaluator"`) with E3a episode truth `index`, `size`,
  `walls`, `start`, `heading`, `query_pos`, `query_heading`, `tour`, `target`, `optimal`, `budget`, `seed`.
- `snapshot`: resident live snapshots are arbitrary objects; evaluator snapshots must validate as skill
  `rules` (all 8 rule records) or E3a episode truth fields above.

## Semantics
Only `observed` and `outcome` are facts; `prediction`/`hypothesis` are inference and `unavailable`
means no value. Evaluator truth uses `view: "evaluator"` in separate records and is never fed back
to a resident. Durable events are replayable history; live snapshots may be replaced and
`latest_snapshot` ignores events. Per-episode evaluator truth is the durable `episode` event, not a
replaceable snapshot, so a recorder replays every episode truth in sequence. `seq` is append order,
`tick` simulation time (async completions append later with completion tick and `ref`), `wall_ms`
wall time never orders simulation. Missing data uses `unavailable`; dropped spans set
`missing = N` leaving those numbers open. `validate()` returns open ranges `(first, last)`, rejects
bad sequence/tick/wall order and a `ref` not naming an earlier existing sequence; the writer
enforces the same rule. No viewer, broker or server.

Compatibility: `v` is major. Within `v: 1` adding optional fields is compatible; readers ignore
unknown fields. Renaming/removing required fields, changing a field type or the meaning of
`kind`, `type`, `view`, `tick`, `seq` or a payload schema requires a new `v`; readers refuse
unsupported versions with `ValueError`. New event types need a documented contract change and a
regression test; future v2 migrations ship with a regression test.

Producers: `I0Trace.wrap_model` intercepts internal I0 predictions from outside and `wrap_agent`
records observations/outcomes/actions; `trace_i0_world` writes hidden rules as an evaluator
snapshot. `wrap_grid`/`GridTrace` wraps E3 environment, session and agent, recording the executed
action (forced override explicit) and the plan before consumption (rebuilt when a bump invalidates
it); `trace_e3_episode` writes hidden maze truth and pose as durable `episode` events, and the
fixture uses the real `ContextAgent` model for I0. Environments are not edited.
`lab/tests/test_trace.py` runs I0 stateful planning and random agents on several tasks and E3a
MapMemory and random agents on several episodes on `val`, checks off/on parity (results/RNG state;
E3a `trace_sha256`), event sequences, no evaluator leakage, fixture equality with adapter output,
real walls/pose reconstruction, recovery of several durable episode truths, and bump plan
invalidation. I0 asserts its printed off/on CPU overhead ratio > 1.1; E3a checks deterministic
writer work (one JSON write per record, bytes > 0, at least observed/action/outcome per step
plus episode truth) and keeps timings informational in the printed manifest, because the
tiny-run time ratio was noisy (CI observed 1.0789 vs local 1.55-2.65). One reference full-gate
run (`python:3.13.18-slim`, 3 tasks/episodes) measured I0 off 5315.2 us / on 12656.1 us
(ratio 2.38) and E3a off 11750.6 us / on 40213.6 us (ratio 3.42). Tiny-run observations, not
a benchmark; host timing varies. Trade-offs: one readable JSON record per interaction, text
over binary framing, mandatory identity fields.

Event Recorder gap structures and restart/replay growth with gaps and history length are
described in [recorder-gaps-and-resume.md](recorder-gaps-and-resume.md), with the deterministic
pilot `python -m lab.recorder_growth` and one-run values in
[obs002-gaps-manifest.txt](../results/obs002-gaps-manifest.txt).

## Research validity (before)

0. **Information value.** Consumers get one versioned envelope, real small fixtures and adapters now; no capability hypothesis or score is tested, so compute cost is trivial.
1. **Claim and limits.** Results support round-trip, payload/ref/gap/order validation, view separation and adapter parity/tracing; not general intelligence, long-run cost or future sensors.
2. **Shortcuts and leakage.** Evaluator truth is only `view: "evaluator"`; off/on parity and a check that resident records lack truth fields expose feedback/leakage. No `test` split is used.
3. **Controls.** The same seeded agent/world/tasks/episodes with tracing off is the control; existing lab random and memory controls stay baselines.
4. **Discriminating difficulty.** Not applicable: instrumentation, not a difficulty task or score.
5. **Fair comparison.** Off/on share seed, world, tasks/episodes, budget and action set; only proxy/writer differ.
6. **Generalization.** Covered only for I0 and E3a on `val`; another environment needs its own parity test. Future optional fields are named, not implemented.
7. **Outcomes and uncertainty.** Parity is deterministic (results, RNG state, trace hash); timing is host-dependent and reported as measured cost only, with no success-rate claim.
8. **Lifelong residents and cost.** Tracing is an observer cost measured on a short run; raw traces stay out of Git; no lifelong claim is made.
9. **Next experiment.** Build recorder/viewer/analysis against fixtures; add adapter parity and separation tests for new environments instead of editing the environment.

## Research validity (after)

`lab/tests/test_trace.py` verifies contract, payloads/refs, fixtures generated by adapters from real `val` data and adapters: I0 planning/random and E3a memory/random off/on parities hold, internal predictions/hypotheses and executed actions are recorded, walls/pose reconstruct from fixtures, and overhead ratio is measured and exceeds 1 in the reference run. No `test` split, new dependency or world was used. Unresolved: multi-run overhead/format evolution for future sensors and plans (later OBS work).
