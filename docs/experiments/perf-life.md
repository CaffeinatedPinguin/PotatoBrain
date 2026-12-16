# Performance and cost of a resident life (pf1)

`val` measurement protocol, not a capability experiment and not citable for the target platform.
No resident algorithm, threshold of an earlier experiment or registered hypothesis is changed.
Raw JSON stays in git-ignored `lab/runs/`; commit, image, command, hardware and seeds are in
[perf-life-ref-manifest.txt](../results/perf-life-ref-manifest.txt).

## Design

Question: what does one uninterrupted resident life cost on the target platform Dell Wyse 5070
(Intel Celeron J4105, 4 cores, usually 4-8 GB RAM, no GPU; not Raspberry Pi Zero 2 W), in CPU per
tick, real process RSS, saved state on disk, ticks/s and population scaling? The existing budgets
(CPU per tick, RAM, state size) stay **reference points** until the owner runs this protocol on the
Wyse and accepts or rejects the proposed thresholds below.

Difference from existing experiments: [screening-long-life.md](screening-long-life.md) measured
10 000-tick CPU mean/p99/max and serialized state bytes for learning/interference questions on one
engineer machine; it did not measure process RSS, disk state after save, throughput, population
scaling, hardware metadata or a cross-machine comparison format. [screening-i0.md](screening-i0.md),
[screening-i0r.md](screening-i0r.md) and [screening-e5a3.md](screening-e5a3.md) screen abilities, not
life cost; [practical-limits.md](../specs/practical-limits.md) and
[requirements.md](../specs/requirements.md) hold hardware assumptions and provisional budgets, not
Wyse measurements. No external literature was consulted for this measurement protocol; it is a
measurement artifact, not a new learning mechanism or research claim.

Single mechanism: none added. The script reuses existing code: `lab.long_life` (`I0Agent` around
`ContextAgent`, world 0, val) for I0 without SF, existing `lab.skill_sf_i0`/`lab.skill_i0` needs
life for I0 with SF when available, and existing `lab.i1_life`/`lab.i1_env` life stages 1-3 for I1
when available. I0 without SF is the strong reference control (the current solution); the other
configurations are measured on the same seed/world with the same per-tick CPU clock. No oracle or
privileged field is used inside a resident; this protocol has no ceiling/oracle arm (`privileged:
[]`, no capability score). Differences < 0.2 do not apply to timing; timings taken with other jobs
running are marked not citable.

## Registered proposed adequacy thresholds (2026-12-15, before any run)

These are a **PROPOSAL for owner acceptance**, registered before the measurement and not changed
after seeing results. They apply only to a clean-tree run on the target Wyse 5070 inside Docker,
with no parallel jobs (`--dirty no`, known commit/image). The existing budgets remain reference
points; acceptance or rejection belongs to the owner.

| Id | Measure | Proposed threshold for the Wyse run |
|---|---|---|
| P1 | CPU per tick per resident, mean | <= 0.40 ms (existing practical-limits target) |
| P2 | CPU per tick per resident, p99 | <= 2.00 ms; max reported, no stall above 50 ms |
| P3 | Peak RSS per resident (baseline-corrected, population 16) | <= 64 MiB |
| P4 | Process peak RSS for 16 residents in one process | <= 512 MiB |
| P5 | Saved state on disk after life (`state_size_bytes`) | <= 16 MiB per resident at 10 000 ticks |
| P6 | Throughput and scaling | 16 residents >= 400 ticks/s aggregate; CPU/tick per resident at 16 <= 1.5x population 1 |

Reference command and comparison format are recorded below; the owner may accept, reject or revise
the numbers before running on Wyse. A failure of a proposed threshold is a measurement outcome, not
a change to any earlier registered threshold.

## What is measured and what it does not prove

Measured per configuration and seed (`rows`), with separate counters: real experiences, replays,
updates and predictions; process CPU per tick (mean, p95, p99, max and total, excluding setup and
state save) via `time.process_time_ns`; real process RSS (current and peak from `/proc/self/status`,
baseline and delta, reset of `VmHWM` when permitted); saved state size on disk after the existing
`lab.skill_save` save; wall time and ticks/s; and population scaling for 1, 4 and 16 residents in
one process (total and per-resident RAM/time). The manifest records Python version, Docker image,
commit/dirty flag and hardware read from `/proc/cpuinfo` (model, logical cores) and
`/proc/meminfo` (total/available KiB).

It does not prove: Wyse adequacy from a development-machine run; learning quality, retention or
generalization; neural/torch training cost (not run here); world simulation cost outside the reused
life loop; disk I/O latency; long-run drift beyond the measured ticks; or isolated per-arm RSS when
runs share a process (peak is reported with its baseline and reset flag). The reference run below
is **NOT representative of the Wyse 5070** (different hardware, shared/parallel dev load) and no
budget-adequacy conclusion is drawn from it.

## Command for the owner on the Wyse 5070

Run from a clean checkout in Docker with no other load, then commit/record the manifest text:

```sh
DIRTY=no   # require `git status --porcelain` to be empty
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/w" -w /w \
  python:3.13.18-slim python -m lab.perf_life --split val \
  --configs i0,i0_sf,i1 --ticks 2000 --seeds 0,1,2 --populations 1,4,16 \
  --machine wyse-5070 --commit "$(git rev-parse HEAD)" --dirty "$DIRTY" \
  --image python:3.13.18-slim --out lab/runs/perf-life-wyse.json
```

If an optional configuration is unavailable, its name is refused by the script; use the names
listed in the JSON `available_configs` (I0 without SF is always `i0`). Also collect a 10 000-tick
run for P5 and the long-life state size.

## Comparison format (machine x configuration)

Use one report per machine and render the markdown table with `lab.perf_life.render_comparison`
(from the recorded JSON, never from memory):

```sh
python -c "import json,sys; from lab.perf_life import render_comparison; \
print(render_comparison([json.load(open(p)) for p in sys.argv[1:]]))" \
  lab/runs/perf-life-ref.json lab/runs/perf-life-wyse.json
```

Columns: machine label | hardware model/cores/memory | commit (+dirty) | configuration | ticks |
CPU mean/p95/p99/max us/tick | peak RSS MiB | state MiB | ticks/s. One row per (machine,
configuration); per-seed rows remain in each JSON `rows`, population scaling in `scaling`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: first reusable cost protocol for the Wyse target (CPU/RSS/state/throughput/scaling, hardware metadata, cross-machine table); worth one small reference run here, no sweep. |
| 1 | Supports only statements about these configurations, world 0, `val`, measured ticks and the recorded host/image; not Wyse adequacy from this host, not intelligence or architecture ranking. |
| 2 | No oracle/privileged fields in a resident; no task labels; timing shortcut? Process CPU excludes setup/save and reports them separately; per-seed rows expose noise; no tuning on `test`. |
| 3 | Strong control is the current I0 without SF (`i0`) on the same world/seed/ticks; I0 with SF and I1 are additional existing configurations, not new mechanisms; no random-agent baseline needed for cost measurement. |
| 4 | Not applicable (no capability score, no ceiling/floor); reference timings are non-citable for Wyse; all configs report per-seed rows, no timing threshold is inferred from this host. |
| 5 | Same world 0, tick budget, seeds, process and Docker image; configurations differ only in existing resident composition; experiences/replays/updates and setup cost reported separately. |
| 6 | Held out: the target hardware (Wyse) and clean commit via owner run; here only engineering reference on dev host. No new task families. |
| 7 | Per-config/per-seed rows with CPU percentiles, RSS current/peak/reset flag, state bytes, counters; failures/refusals explicit (`test` refused, unavailable configs refused). |
| 8 | Explicit lifelong cost: ticks without resets in one process, population scaling 1/4/16, disk state save/resume format, separate setup and save cost; reports what is not measured. |
| 9 | Next smallest test: owner runs the recorded Wyse command once on a clean tree; only if P1/P6 fails, rerun at 10 000 ticks/population 20 to locate the gap. |

## Results on `val` (reference, quiet host; NOT representative of Wyse)

Run 2026-12-16, commit `local` (not published), `dirty: yes`, image `python:3.13.18-slim`
(Python 3.13.18), machine label `dev-container`, inside the read-only fast-gate Docker container
with `--network none`; the JSON was produced and summarized from the recorded report in memory
(no file archived). Quiet-host run: configurations and populations were measured sequentially,
one worker process at a time, with no other AI rounds or experiments running; `/proc/loadavg`
was `0.98 0.70 0.31 1/482` before and `1.07 0.76 0.35 1/479` after (1/5/15-min averages; the
after value includes this run itself). Hardware read from `/proc`: Intel(R) Xeon(R) CPU E5-1650
v2 @ 3.50GHz, 12 logical / 6 physical cores, `/proc/meminfo` MemTotal 32 824 900 KiB (~31.3 GiB;
the container shows host `/proc` values). These timings are citable only as **reference, quiet
host** on this dev container, **not representative of the Dell Wyse 5070**; no budget-adequacy
conclusion is drawn from this host. Configuration `i0` ran 2000 ticks per seed, `i0_sf` ran 2000
needs ticks after its existing 96-pair practice setup, and `i1` ran its existing fixed stages-1-3
life (122/121/124 ticks for seeds 0/1/2; the `--ticks` value applies to `i0`/`i0_sf`). Population
scaling used `i0` only, 1/4/16 residents in one process.

Per-seed rows (`rows`; CPU is process CPU per tick in us, `total` includes setup+save CPU; RSS is
process KiB from `/proc/self/status`, measured in one clean worker process per row; `state` is the
saved file on disk; `ticks/s` is wall throughput of the tick loop excluding setup/save):

| config | seed | ticks | exp | replays | updates | predictions | CPU mean/p95/p99/max us | total CPU ms | RSS peak KiB | state bytes | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i0 | 0 | 2000 | 1536 | 0 | 181 | 87095 | 629.4/2787.0/3150.2/3282.9 | 1548.6 | 28232 | 245396 | 1584.7 |
| i0 | 1 | 2000 | 1570 | 0 | 195 | 87818 | 629.7/2800.3/3085.1/4075.8 | 1550.5 | 28220 | 251884 | 1584.0 |
| i0 | 2 | 2000 | 1560 | 0 | 207 | 85356 | 643.6/2831.7/3455.9/4162.9 | 1586.6 | 28196 | 253604 | 1549.7 |
| i0_sf | 0 | 2000 | 96 | 0 | 96 | 128 | 16.3/16.1/19.5/402.6 | 404.1 | 30936 | 935384 | 26622.5 |
| i0_sf | 1 | 2000 | 96 | 0 | 96 | 128 | 16.1/15.9/19.1/395.4 | 401.5 | 31044 | 935406 | 26778.6 |
| i0_sf | 2 | 2000 | 96 | 0 | 96 | 120 | 16.2/16.0/19.5/417.6 | 408.8 | 30936 | 935395 | 26251.6 |
| i1 | 0 | 122 | 115 | 0 | 85 | 1236 | 141.5/765.4/2583.4/2764.8 | 89.5 | 27688 | 53858 | 6302.3 |
| i1 | 1 | 121 | 112 | 0 | 82 | 1505 | 152.5/914.5/2048.8/2548.2 | 90.7 | 27756 | 53860 | 5877.9 |
| i1 | 2 | 124 | 115 | 0 | 85 | 1568 | 150.8/756.1/2157.3/2513.6 | 91.0 | 27644 | 53735 | 5954.8 |

Medians (from the same JSON; `i0_sf` experiences are its 96 frozen practice pairs, 0 new life
observations; `i1` experiences/replays/updates count stages 1-3 and 0 replays, with update totals
kept separately); setup and save CPU are separate: i0 setup ~255 ms + save ~35.7 ms per resident,
i0_sf setup ~245 ms + save ~126.1 ms, i1 setup ~66.4 ms + save ~5.8 ms. `i1` state bytes use the
existing `skill_save` format with temporary class tags for its existing components; `i0`/`i0_sf`
use their existing full resident save. `i0` RSS delta from pre-run baseline was 592-692 KiB;
`i0_sf` 3352 KiB; `i1` 64-128 KiB (small state; process peak includes interpreter/imports).

Population scaling (`scaling`, config `i0`, 2000 ticks per resident, one process per population):

| population | total ticks | CPU mean us/tick/resident | total CPU ms | wall s | wall s/resident | ticks/s total | ticks/s/resident | RSS peak KiB | delta KiB/resident |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2000 | 622.0 | 1499.7 | 1.247 | 1.247 | 1603.6 | 1603.6 | 28404 | 608.0 |
| 4 | 8000 | 644.7 | 6183.3 | 5.172 | 1.293 | 1546.9 | 386.7 | 31196 | 863.0 |
| 16 | 32000 | 633.4 | 24498.4 | 20.324 | 1.270 | 1574.5 | 98.4 | 42192 | 899.0 |

Comparison table format from `lab.perf_life.render_comparison` (one row per machine x config;
`ticks` is the per-config median over seeds, so `i1` is 122 from 122/121/124):

| machine | hardware | commit | config | ticks | CPU mean/p95/p99/max us | peak RSS MiB | state MiB | ticks/s |
|---|---|---|---|---|---|---|---|---|
| dev-container | Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz; 12 cores; 31.3 GiB | local (dirty=yes) | i0 | 2000 | 629.72/2800.31/3150.21/4075.82 | 27.6 | 246.0 | 1584.0 |
| dev-container | Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz; 12 cores; 31.3 GiB | local (dirty=yes) | i0_sf | 2000 | 16.18/16.00/19.46/402.64 | 30.2 | 913.5 | 26622.5 |
| dev-container | Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz; 12 cores; 31.3 GiB | local (dirty=yes) | i1 | 122 | 150.84/765.36/2157.34/2548.23 | 27.0 | 52.6 | 5954.8 |

## Research validity (after)

- **What it shows:** on this quiet dev container (`reference, quiet host`), the protocol actually
  runs all three existing configurations, measures real CPU per tick percentiles, process/worker
  RSS from `/proc`, disk state after the existing save, throughput and 1/4/16 population scaling,
  and writes the JSON manifest/hardware/load fields; per-tick CPU roughly scales linearly in
  population (mean 622/645/633 us; wall/resident 1.25/1.29/1.27 s) with 16 residents adding
  ~14.0 MiB RSS delta.
- **What it does not show:** it is **not** the Wyse 5070 (different CPU, host `/proc/meminfo`
  visible in container), **dirty** tree (`commit local`), and a dev container; it does not show
  P1-P6 adequacy, which is the owner's decision after a clean run on Wyse. It does not score
  capability, does not change thresholds/hypotheses, and `test` was refused. No differences
  below 0.2 are interpreted as effects (this is a cost measurement, not an ability comparison).
  `i0_sf` low tick time reflects its frozen needs policy and separate 245 ms setup (not included
  in tick percentiles/throughput); `i1` has fixed-length life.
- **Open risks:** only world 0, `val`, 2000 ticks (not the proposed 10 000-tick P5 run), one
  machine, dirty tree; reference timings are not transferable to Wyse. Next smallest test: owner
  runs the command above on a clean Wyse checkout, plus one 10 000-tick run for state size.
