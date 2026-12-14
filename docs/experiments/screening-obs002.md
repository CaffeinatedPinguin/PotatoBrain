# OBS-002 Event Recorder pilot (not citable)

`val`-free synthetic pilot, 2026-12-14, commit `local` (dirty), image `python:3.13.18-slim` (Python 3.13.18), standard library only.
Fixtures: `lab/tests/fixtures/trace/*.jsonl` (I0/E3a). Timings are a **noisy pilot on a loaded machine**, not capacity; rerun one command:
`python -m lab.recorder_bench --pilot` (Docker: `docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim python -m lab.recorder_bench --pilot`).
Raw JSON stays out of Git; manifest: [obs002-manifest.txt](../results/obs002-manifest.txt).

## Design
`lab/recorder.py` keeps the v1 contract (`lab.trace`): bounded non-blocking queue (`submit`/`snapshot` return a reference token or `None`),
one writer, append/chunk JSON Lines, snapshots and strict replay. Refs are validated against written seq intervals (never evicted); `eid` is
stored in the v1-ignored field of that name and rebuilt on restart, while bounded-window eviction increments `eid_evicted`/`complete=false`.
Restart requires matching run/world/resident identity. The writer alternates a bounded overflow gap batch with a queued accepted event so
overflow cannot starve accepted events. Modes share I0 templates: append, chunk (32/write), snapshots (1/s/resident, no history), overloaded
(capacity 8, throttled 1 ms/write). Synthetic rates: 20@10/20 Hz, 60@10, 120@20.

## Research validity (before)
0. **Information value:** which stdlib storage, buffer and cadence gives bounded loss, low overhead and replayable history for M2.
1. **Claim/limits:** supports bytes/event, derived bytes/hour, I/O/replay cost, RSS and failure semantics; not intelligence, long-run disk endurance or measured day/month/year capacity.
2. **Shortcuts/leakage:** fixture payloads and deterministic synthetic loop; no brain code, hidden rules or `test` split; `view`/`kind` stay separate.
3. **Controls:** append vs chunk vs lossy snapshots vs small-capacity overloaded row; off simulation parity control; slow/dead/overflow tests.
4. **Difficulty:** not a score; snapshots have lower bytes by design and `preserves_history=false`, not a better recorder.
5. **Fair comparison:** append/chunk record identical records; CPU/replay reported per record and per source event (snapshots `*`); bytes/hour uses the same source-event denominator.
6. **Generalization:** only I0/E3a fixtures and synthetic mix; another environment needs its own parity/replay test. No new dependency.
7. **Outcomes/uncertainty:** replay/parity deterministic; one loaded-host run, no repeats; timing differences <0.2 not interpreted; max submit outliers noted.
8. **Lifelong/cost:** 20@20 Hz is 1,440,000 source events/simulated hour; extrapolated bytes are estimates under fixed mix/rate, no compression in day/month/year.
9. **Next experiment:** M2 sidecar/footer for dead-medium truncation and real resident checkpoint size; keep v1 contract unchanged.

## Measurements (loaded-host pilot, one run)
Fixtures: I0 6 records, 264.3 B/event (gzip 55.8), replay 5407 us (901 us/event); E3a 7 records, 276.3 B/event (gzip 64.1), replay 5236 us
(748 us/event); gaps 0, complete true. Off/on parity: equal checksum, 1000/1000 written, off 0.83 us/event vs on 85.7 us/event (ratio 103.5x;
toy off loop is a noisy upper-bound, not I0 model overhead). Per-config RSS is isolated child peak; parent high-water 36,872 KiB. Normal rows
use capacity=max(1024, source events) and are lossless; overloaded uses capacity 8.

| mode | res@Hz (s) | records | B/ev | B/sim hour (derived) | gzip B/ev | CPU us/rec | CPU us/src | writes | flush us | replay us/rec | RSS KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| append | 20@10 (10) | 2000 | 260.0 | 187,195,320 | 10.27 | 95.2 | 95.2 | 2000 | 34.5 | 25.4 | 21,468 |
| append | 20@20 (10) | 4000 | 261.1 | 376,044,480 | 10.17 | 100.0 | 100.0 | 4000 | 37.8 | 21.2 | 27,464 |
| append | 60@10 (5) | 3000 | 260.6 | 562,954,320 | 10.14 | 97.2 | 97.2 | 3000 | 36.0 | 23.5 | 24,732 |
| append | 120@20 (2) | 4800 | 261.1 | 2,256,071,400 | 10.22 | 101.5 | 101.5 | 4800 | 38.8 | 22.5 | 29,600 |
| chunk | 20@10 (10) | 2000 | 259.5 | 186,864,120 | 9.82 | 29.5 | 29.5 | 63 | 1.5 | 23.9 | 21,728 |
| chunk | 20@20 (10) | 4000 | 260.7 | 375,397,200 | 9.73 | 32.9 | 32.9 | 125 | 1.2 | 32.9 | 27,700 |
| chunk | 60@10 (5) | 3000 | 260.0 | 561,499,200 | 9.67 | 30.1 | 30.1 | 94 | 1.8 | 30.1 | 25,052 |
| chunk | 120@20 (2) | 4800 | 260.8 | 2,252,916,000 | 9.67 | 33.4 | 33.4 | 150 | 1.5 | 21.9 | 29,576 |
| snapshots | 20@10 (10) | 200 | 34.7* | 24,949,080* | 1.03* | 91.8 | 9.2* | 200 | 34.8 | 13.2 | 17,728 |
| snapshots | 20@20 (10) | 200 | 17.4* | 24,987,960* | 0.52* | 90.8 | 4.5* | 200 | 33.7 | 13.1 | 17,564 |
| snapshots | 60@10 (5) | 300 | 34.7* | 74,952,720* | 1.02* | 88.6 | 8.9* | 300 | 32.8 | 25.6 | 18,076 |
| snapshots | 120@20 (2) | 240 | 17.3* | 149,812,200* | 0.53* | 85.2 | 4.3* | 240 | 32.0 | 14.1 | 18,076 |
| overloaded | 20@10 (1) | 32 | 37.4* | 26,892,000* | 3.01* | 195.7 | 31.3* | 32 | 21.3 | 19.0 | 17,380 |

Snapshot CPU per record (~85-92 us) matches append (~95-102 us), not the per-source-event column; replay per opportunity similarly. Overloaded:
200 calls, capacity 8, peak_queue 8, 8 written + 24 gap markers, 192 dropped_overflow/missing_total, complete false; the bounded queue fills
and marks loss. `*` = per source event/request (snapshots replace history; overloaded counts dropped requests). Extrapolations **estimates**
(append 20@20, 261.1 B/event, 1.44M events/hour): hour 376.0 MB, day 9.03 GB, month 270.8 GB (30 d), year 3.29 TB (365 d); assumptions
constant mix/continuous rate/uncompressed. Gzip ~10.17 B/event (~14.6 MB/hour); snapshot 20@20 is ~24.99 MB/hour uncompressed (~0.74 MB/hour
gzip) but loses history. Write mean ~0.5 us append/snapshot, 75-168 us chunk; max submit ~50-344 us except loaded-host outliers up to 3171 us.

## Data-loss policy and snapshot cadence
- Full bounded queue: producer drops newest, never blocks; writer emits bounded `unavailable` (`reason="overflow"`, `missing=N`) batches
  and also processes queued accepted events so they cannot starve. Any drop, rejection, partial recovery, dead stream or eid eviction sets
  `complete=false` (also after restart of an already-lossy file, `recovered_loss=1`); replay reports gaps/markers. Bad/non-serializable
  payload is `invalid_event` marker, not a dead recorder.
- Duplicates ignored by producer `eid` (persisted/re-derived across restart; >window eviction is `eid_evicted`, not silent). Backwards tick,
  invalid payload and missing ref rejected with `missing=1`; valid refs to older records survive >4096 events. Restart truncates a partial
  tail to the valid prefix (`partial_tail`, `missing=1`), refuses mismatched run/world/resident before touching the file, and cannot put a marker on a dead medium:
  M2 needs a sidecar/footer with expected last seq.
- Minimum retention: durable history (observed/action/outcome/plans/skills/findings) append-only chunked, gzip at rest, never deleted
  without archive; evaluator truth durable `view="evaluator"` episodes; snapshots replaceable live state; checkpoints separate (replay events
  is not exact checkpoint continuation).
- Snapshot cadence: 1/resident/simulated second (plus task/phase boundaries): ~25 MB/hour uncompressed (~0.74 MB/hour gzip) at 20@20;
  chunk 32 records/write cuts CPU ~3x and flushes ~32x.

## Recommendation for M2
Adopt v1 unchanged: chunked append-only JSON Lines (`chunk_size=32`), bounded drop-newest queue with fair batching, explicit
overflow/rejection gap markers and `complete` flag, persisted `eid` dedupe (document window), 1 Hz snapshots, gzip archive chunks, plus a
sidecar/footer for dead-medium truncation and a separate checkpoint serializer. No contract change is needed.

## Research validity (after)
Parity/replay are deterministic holdouts on both v1 fixtures and the synthetic off/on loop; slow/dead/overflow/fairness/restart identity,
large refs/eid, non-serializable payload and out-of-order tests hold and `complete=false` after every loss/eviction. Timings are one noisy
loaded-host pilot, not repeated, not a capacity claim; day/month/year are estimates; snapshot/overloaded rows are lossy controls. Unresolved:
dead-medium marker (sidecar in M2), real resident snapshot/checkpoint sizes, multi-hour disk/compression measurements.
