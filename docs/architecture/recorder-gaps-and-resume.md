# Event Recorder gap structures and long-history resume

Scalability note for the OBS-002 `EventRecorder` (`lab/recorder.py`) and the v1 contract
(`lab/trace.py`). It lists which structures grow with the number of gaps `G` and with the
history length `N` (records) or bytes `B`, the asymptotic memory and time, and a small
deterministic pilot (`lab/recorder_growth.py`) measuring structure sizes and resume/replay
cost for 1e3/1e4/1e5 records at 0%/10%/50% gap markers. This is not citable as a benchmark;
the one-run values and limits are in [obs002-gaps-manifest.txt](../results/obs002-gaps-manifest.txt).

## Structures that grow

| Structure | Where | Growth | Bounded? |
|---|---|---|---|
| Open missing-sequence ranges `_missing` | `lab/recorder.py:54` (init), `lab/recorder.py:143-144` (`_emit_gap` append) | `O(G)` entries (one `(first, last)` tuple per emitted gap marker/range), never pruned | no |
| Ref lookup over missing ranges | `lab/recorder.py:119-122` (`_is_written_seq`, `any` over `_missing`), called from `lab/recorder.py:195` (`_process`) | `O(G)` per event carrying a `ref`; `O(1)` per accepted non-ref event | no (with gaps) |
| Replay `gaps` list | `lab/trace.py:147` (`validate`), returned by `lab/recorder.py:287` | `O(G)` tuples | no |
| `validate()` `seen` set | `lab/trace.py:142`, `lab/trace.py:156` | `O(N)` sequence numbers (temporary peak) | no |
| Replay `loss_markers` list | `lab/recorder.py:288-291` | `O(G)` records kept in the returned result | no |
| Replay `records` list and input `lines` | `lab/recorder.py:283-286`; `lab/trace.py:160-170` | `O(N)` records/strings in memory; parse and two validations `O(N)` time | no |
| Restart `_scan_file` `records` and raw bytes | `lab/recorder.py:97-109` (`path.read_bytes()` at 98) | `O(B + N)` memory/time; second `trace.validate` at `lab/recorder.py:106` and again at `lab/recorder.py:76` | no |
| Restart recovery scan | `lab/recorder.py:63-82`: `_same_identity`, `trace.validate`, marker scan, `eid` rebuild | `O(B + N + G)` time, `O(B + N + G)` peak memory | no |
| `latest_snapshot` scan | `lab/trace.py:178-185`, called at `lab/recorder.py:292` | worst `O(N)` time when no snapshot or snapshot early | worst-case linear |
| `_eid_to_ref` | `lab/recorder.py:50`, `lab/recorder.py:92-96` | `O(W)` with `W = dedupe_window` (default 4096; oldest evicted) | yes |
| Producer queue `_queue` | `lab/recorder.py:50`, `lab/recorder.py:165-172` | `O(capacity)` | yes |
| Chunk buffer `_Target.parts` | `lab/recorder.py:19-23` | `O(chunk_size)` | yes |

Gap records themselves are `O(1)` each (`lab/recorder.py:146-148`): overflow batches cap
markers per drop batch at `max(1, capacity)` (`lab/recorder.py:219`), while each rejected
event emits one marker (`lab/recorder.py:181-185`), so `G` is bounded by `N` but can reach
`O(N)` in a gap-heavy trace. Counts like `missing_total` are scalars (`lab/recorder.py:155`);
the growth is the per-gap/range lists, not the number of missing slots. `trace.validate`
already builds `seen` to check refs (`lab/trace.py:153-156`); restart and replay both
validate twice (`_scan_file` then `__init__`, `read_jsonl` then `replay`), a constant 2x
CPU factor with the same asymptotics.

## Cost of resuming a long history

Restarting `EventRecorder` on an existing file reads the whole file into memory
(`lab/recorder.py:98`), parses and validates every line, validates the recovered list a
second time (`lab/recorder.py:76`), scans every record for gap markers (`lab/recorder.py:77-78`)
and every `eid` (`lab/recorder.py:81-82`). Time is linear in the file (`O(B + N + G)`) and
peak memory is `O(B + N + G + W + capacity)`: long history is not resumed in constant memory
or time. `recorder.replay` has the same linear shape (`O(B)` input lines, `O(N)` parsed
records and `validate` `seen` set, `O(G)` gaps/loss markers, plus a worst-case `O(N)`
`latest_snapshot` scan). On the recording path, `_missing` is append-only and each referenced
event pays `O(G)` for `_is_written_seq`, so a long gap-heavy run with refs can slow down
without a large queue.

## Deterministic pilot

`python -m lab.recorder_growth` writes deterministic synthetic v1 traces (fixed `observed`
payload, no wall clock) for 1000/10000/100000 records and gap-marker shares 0.0/0.1/0.5,
then measures for each file: written line count and bytes, `gap_markers`, `missing_total`,
`missing_ranges` (`len(EventRecorder._missing)` after restart), `replay_gaps`,
`loss_markers`, `eid_entries` (`len(_eid_to_ref)`), `resume_us` (constructor on the existing
file) and `replay_us` (`recorder.replay`). The test `lab/tests/test_recorder_growth.py`
checks deterministic trace bytes, 3 sizes, size/time fields and that three structure counts
equal the written gap markers. Measured one-run values live in
[obs002-gaps-manifest.txt](../results/obs002-gaps-manifest.txt).

In the one run, every structure count equals the written gap markers
(`missing_ranges = replay_gaps = loss_markers = gap_markers`: 0/100/500 at 1e3, 0/1000/5000
at 1e4, 0/10000/50000 at 1e5), while bytes grow linearly with records (~168 KB to 17.3 MB
from 1e3 to 1e5). Resume time grows roughly 10x per 10x records (about 23 ms at 1e3,
0.25 s at 1e4, 2.5 s at 1e5) and replay time follows (~16 ms, 0.17 s, 1.8 s); gap share
changes the `O(G)` structure counts but not the dominant full-file parse time at these sizes.

## Limits

One machine, one run, not a benchmark. Wall times are noisy and were not repeated; the
synthetic payload is minimal and constant; structure counts are exact but chunk, CPU and
disk effects are not measured; do not cite these numbers as a capacity or performance
claim. The asymptotic analysis above, not the single timing run, is the evidence for growth.

## Conclusions and proposed limit

The growth is **not bounded**: gap-related structures grow `O(G)` (up to `O(N)` for a
gap-heavy trace) and both resume and replay grow `O(N)` time and `O(B + N)` memory. For a
permanent world this makes restart/replay time and memory grow with lifetime history, so
long-term scalability is a problem to investigate before a permanent world. A simple
proposal (documented only, not implemented here): keep the append-only v1 format but
(a) stream replay/validation line by line instead of materialising `lines` and `records`,
(b) reuse the `_scan_file` validation result at restart and store `_missing` as sorted
ranges (bisect lookup `O(log G)` for refs), and (c) add a small footer/sidecar with the last
validated `seq`, gap ranges and `eid` window so resume starts from the tail instead of
re-reading the whole history. None of these changes the contract.

## Research validity

0. **Information value.** Shows which OBS-002 structures grow with gaps/history and whether
   restart/replay cost is bounded before a permanent world; cheap and directly informs M2.
1. **Claim and limits.** Supports structure counts and one-run wall-time scaling on
   synthetic traces; not a benchmark, disk endurance, production throughput or intelligence.
2. **Shortcuts and leakage.** Synthetic payloads are deliberately minimal and deterministic;
   no resident, world, `test` split or evaluator truth is involved.
3. **Controls.** 0% gaps is the no-gap control; 10% and 50% gap shares separate gap-driven
   growth; 1e3/1e4/1e5 records show the history-length trend.
4. **Discriminating difficulty.** Not a score/capability task; no ceiling or floor effect.
5. **Fair comparison.** Same payload, generator, record counts and machine for every row;
   only gap share changes; sizes are deterministic counts and times are reported per row.
6. **Generalization.** Only synthetic single-resident traces; a different event mix or
   compression changes bytes and parse times, not the asymptotics.
7. **Outcomes and uncertainty.** Structure counts are exact/deterministic; timings are one
   noisy loaded-host run, not repeated, so differences are not interpreted as precision.
8. **Lifelong residents and cost.** Directly relevant: resume/replay memory and time grow
   with lifetime history; snapshots/checkpoints remain separate.
9. **Next experiment.** Before M2, test a streaming replay/restart with sorted gap ranges
   and a footer/sidecar on a multi-million-record history; keep this pilot as the small
   baseline and do not treat its timings as a benchmark.
