# Performance and cost of a resident life (pf1)

`val` measurement protocol, not a capability experiment and not citable for the target platform.
No resident algorithm, threshold of an earlier experiment or registered hypothesis is changed.
Raw JSON stays in git-ignored `lab/runs/`; commit, image, command, hardware and seeds are in
[perf-life-ref-manifest.txt](../results/perf-life-ref-manifest.txt). All reported numbers are
reference results on the development container/host; see "Reference results vs Dell Wyse 5070
measurements (separated)" at the end: no Wyse 5070 measurement exists yet.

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
| dev-container | Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz; 12 cores; 31.3 GiB | local (dirty=yes) | i0 | 2000 | 629.72/2800.31/3150.21/4075.82 | 27.6 | 0.24 | 1584.0 |
| dev-container | Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz; 12 cores; 31.3 GiB | local (dirty=yes) | i0_sf | 2000 | 16.18/16.00/19.46/402.64 | 30.2 | 0.89 | 26622.5 |
| dev-container | Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz; 12 cores; 31.3 GiB | local (dirty=yes) | i1 | 122 | 150.84/765.36/2157.34/2548.23 | 27.0 | 0.05 | 5954.8 |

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

## pf2: full updated SF, all I1 stages, whole-world cost and capacity (new section)

New `val` cost pilot; all pf1 results above are unchanged. Its own command and JSON manifest are
in [perf-life-ref2-manifest.txt](../results/perf-life-ref2-manifest.txt). No algorithm, earlier
threshold or registered hypothesis was changed; `test` is refused.

### Design (registered before the pf2 run)

Question: what is the full cost of the current resident life and of a whole world clock — full
updated SF model (`SFI0Agent` with `BudgetSFJob` over the `TrackedContext` context cache),
all I1 stages 1-6, state save, updates, planning, memory — and how many residents fit into 40 %
and 50 % of a hardware configuration read by the script, at a given world tick rate?

Difference from existing experiments: pf1 above measured I0, the old pre-solved `attach_sf`
SF arm and only I1 stages 1-3, without whole-world clock cost or resident-count capacity; it
also lacked `/proc` uptime. `screening-sf-i0.md` is an ability screening of SF including
`BudgetSFJob`; `i1-continuation.md` covers I1 stages 4-6 ability; `screening-latent-cause.md`
(lc2) covers the per-context SF cache ability; `practical-limits.md` holds provisional hardware
budgets. This pilot measures their current cost together, not capability. No external
literature was read for this measurement protocol; the only sources are the repo files named
here.

Single mechanism: none added. Reused code only: `lab.long_life` I0 `ContextAgent` life (`i0`,
strong control), `lab.skill_sf_i0.SFI0Agent` with `BudgetSFJob` over `lab.skill_belief.
TrackedContext` (`i0_sf`; runs at least 6000 ticks so prep, solve, GPI and the SF policy are
exercised, while `--ticks` is still 2000 for the other configs), and `lab.i1_life` stages 1-6
through its existing stage functions on one `Resident` with the current components
(`TrackedContext` + `LearnedVoiAgent`, `i1`; its life length is fixed by the stages, not by
`--ticks`). World tick cost is measured separately as one `skill.World.apply` transition per
tick; the lab has no separate shared world loop (explicit assumption). No oracle is used in a
resident and there is no capability/ceiling arm (`privileged: []`).

Controls and pre-registered decision criteria: `i0` is the strong current-solution control on
the same world/seed; `i0_sf` and `i1` are the full updated configurations measured with the
same clock, isolated worker process per row, and reported counters separated. The result will
only decide (a) whether the recorded fit formula and measured per-tick CPU/state/RSS are ready
for the owner's clean Wyse run and (b) whether the SF budget job completes within the tick
budget and how much state it holds; it will not select an architecture or change P1-P6
(those remain a proposal). Differences < 0.2 are not interpreted; timings measured under
parallel/shared host load are non-citable and only reference values. The measurement is run
sequentially, one worker at a time, with `/proc/loadavg` and `/proc/uptime` recorded before
and after; dirty-tree results are not final proof until a clean-commit Wyse run.

### Research validity (pf2 before)

| # | Answer |
|---|---|
| 0 | Value: extends the cost protocol to the updated SF model, all I1 stages, state save, and whole-world resident capacity with explicit hardware-relative formula; one small `val` reference run, no sweep. |
| 1 | Claim limited to these configurations, world 0, `val`, measured ticks, this container/host and image; not Wyse adequacy, not learning quality, not architecture ranking. |
| 2 | No oracle/privileged field in a resident; no task labels; timing shortcut avoided by isolated worker per row and separated setup/save/tick; per-seed rows expose noise; `test` refused. |
| 3 | Strong control is current I0 (`i0`); updated SF (`i0_sf`) and all-stage I1 (`i1`) are existing compositions, not new mechanisms; same world/seed/clock. |
| 4 | No capability score/ceiling; cost only; loadavg recorded and shared-host timings marked non-citable; no threshold inferred from this host. |
| 5 | Same world 0, tick/seed protocol, Docker image and one process at a time; experiences/replays/updates/predictions and setup/save/tick CPU and memory separate. |
| 6 | Held out: target Wyse hardware and clean commit via owner run; no new task families. |
| 7 | Per-seed rows, failures/refusals explicit, JSON hash and manifest; load/uptime before/after. |
| 8 | Lifelong costs: no-reset I0/SF and one uninterrupted I1 stage 1-6 `Resident`; state bytes, memory, updates and whole-world clock cost reported; limits below. |
| 9 | Next smallest test: owner runs the command below on a clean, quiet Wyse checkout; if 40/50 % fit is marginal, repeat at the chosen tick rate and 10 000 ticks for state size. |

### Results on `val` (2026-12-16, reference; NOT citable under shared-host load)

Command in the clean gate container (`python:3.13.18-slim`, `--network none`):
`python -m lab.perf_life --split val --configs i0,i0_sf,i1 --ticks 2000 --seeds 0,1,2
--populations 1,4,16 --machine dev-container --commit local --dirty yes --image
python:3.13.18-slim --tick-rate 10 --out lab/runs/perf-life-ref2.json` (JSON produced and
summarized from the recorded report in memory; no file archived). Hardware read from `/proc`:
Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz, 12 logical / 6 physical cores, MemTotal 32 824 900
KiB (~31.3 GiB host view). Manifest: Python 3.13.18, platform
`Linux-6.12.121+deb13-amd64-x86_64-with-glibc2.41`, loadavg before `7.08 6.58 4.46 7/947 938`
and after `6.19 6.43 4.52 6/914 950` (1/5/15-min; the host was shared and loaded, so every
timing below is **non-citable reference only**), uptime before `394599.39` s / after
`394649.46` s, `measurement_sequential: true`, `privileged: []`,
`resident_algorithm_changes: false`, JSON sha256 `5f6a39704ad33fe173c3ca9cc42bcc74aa69ea0c5bd1b37e8ffd28607f6ec1b6`.
World tick: 0.718 us mean per `World.apply` transition (2000 ticks, scope one shared world
update per tick; no separate world loop exists in the lab).

Per-seed rows (`rows`; CPU in us per tick, `total` includes setup + save CPU, RSS is process
KiB, state is saved bytes on disk):

| config | seed | ticks | exp | replays | updates | predictions | CPU mean/p95/p99/max us | total CPU ms | RSS peak KiB | state bytes | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| i0 | 0 | 2000 | 1536 | 0 | 181 | 87095 | 627.3/2795.7/3136.4/3607.2 | 1555.7 | 31272 | 245396 | 1589.9 |
| i0 | 1 | 2000 | 1570 | 0 | 195 | 87818 | 624.2/2754.0/3054.3/5036.3 | 1541.3 | 31412 | 251884 | 1597.7 |
| i0 | 2 | 2000 | 1560 | 0 | 207 | 85356 | 643.5/2852.4/3466.5/3591.9 | 1583.0 | 31196 | 253604 | 1550.1 |
| i0_sf | 0 | 6000 | 96 | 0 | 96 | 26438 | 73.4/149.2/810.7/1166.5 | 951.5 | 33992 | 3516418 | 12010.6 |
| i0_sf | 1 | 6000 | 96 | 0 | 96 | 26438 | 82.0/286.3/816.5/1703.6 | 1027.2 | 33936 | 3516452 | 10826.0 |
| i0_sf | 2 | 6000 | 96 | 0 | 96 | 26438 | 74.7/153.9/825.4/1444.7 | 974.7 | 34056 | 3516453 | 11852.6 |
| i1 | 0 | 1167 | 331 | 0 | 190 | 30255 | 178.9/766.2/1047.2/2251.7 | 303.4 | 31180 | 111508 | 1648.2 |
| i1 | 1 | 1159 | 313 | 0 | 169 | 28632 | 161.6/727.3/1069.1/1632.4 | 280.4 | 31412 | 100596 | 1827.5 |
| i1 | 2 | 1146 | 332 | 0 | 167 | 24605 | 162.9/751.1/1237.4/2051.6 | 280.2 | 31084 | 93368 | 1824.8 |

Separated details from the same JSON: `i0` setup CPU 262.6/255.6/258.8 ms and save 38.5/37.1/37.3
ms, memory contexts 2, observations 181/195/207, log 1536/1570/1560. `i0_sf` has 96 frozen
pre-life practice experiences and 0 life observations, setup 38.1/45.7/36.5 ms, save
472.9/489.7/490.2 ms, memory contexts 1, observations 96, log 96; `BudgetSFJob` completed
(`sf_ready=true`, fallback 5615 of 6000 ticks, node total 89826 max 16/tick = prep 11798 +
solve 73932 + GPI 4096 + update 0, invalidations 0); job CPU per run: prep 192.3/196.3/197.6
ms, solve 58.3/70.2/59.6 ms, GPI 31.0/43.6/31.8 ms (mean over seeds ~195.4/62.7/35.5 ms);
state grew to ~3.52 MB (partial/solved tables + cache). `i1` has all stages 1-6
(`stage1..stage6`), delivered 0 / own 239/226/232, transition updates 157/139/134, VOI updates
33/30/33, memory contexts 2/2/1, observations 157/139/134, VOI memory 8/6/12, setup
80.6/80.6/81.2 ms, save 14.1/12.5/12.4 ms; `--ticks 2000` does not apply to fixed I1 stage
length (actual CPU samples 1167/1159/1146). All timings are non-citable under the recorded load.

Population scaling (`scaling`, config `i0`, 2000 ticks per resident, one process per population):

| population | total ticks | CPU mean us/tick/resident | total CPU ms | wall s | wall s/resident | ticks/s total | ticks/s/resident | RSS peak KiB | delta KiB/resident |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2000 | 637.1 | 1531.3 | 1.278 | 1.278 | 1565.5 | 1565.5 | 31120 | 64 |
| 4 | 8000 | 657.0 | 6286.5 | 5.270 | 1.317 | 1518.1 | 379.5 | 33544 | 624 |
| 16 | 32000 | 653.4 | 25156.1 | 20.964 | 1.310 | 1526.4 | 95.4 | 44728 | 843.5 |

Whole-world cost and capacity formula (from `world_costs`; input tick rate 10 Hz, hardware
12 logical cores; assumptions explicitly recorded in the JSON): resident tick cost is the
measured mean CPU per tick for the config (`c_res` s), one shared world update per tick is
`world_tick_cpu_s_per_tick = 0.000000718 s`, linear scaling, one thread per resident, one
logical core = 1 CPU-s per clock second:

`cpu_s_per_clock_s(N) = f * (N * c_res + c_world)`;
`one_core_percent = 100 * cpu_s_per_clock_s`;
`all_cores_percent = 100 * cpu_s_per_clock_s / logical_cores`;
`fit(share) = floor((share * logical_cores / f - c_world) / c_res)` (and the same with 1 core
for a one-core budget).

| config | tick rate Hz | residents | CPU s/s clock | % one core | % all cores | 40% fit (all cores / one core) | 50% fit (all cores / one core) |
|---|---|---|---|---|---|---|---|
| i0 | 10 | 1 | 0.006280 | 0.63 | 0.052 | 765 / 63 | 956 / 79 |
| i0 | 10 | 4 | 0.025100 | 2.51 | 0.209 | 765 / 63 | 956 / 79 |
| i0 | 10 | 16 | 0.100380 | 10.04 | 0.837 | 765 / 63 | 956 / 79 |
| i0_sf | 10 | 1 | 0.000754 | 0.08 | 0.006 | 6429 / 535 | 8036 / 669 |
| i0_sf | 10 | 4 | 0.002993 | 0.30 | 0.025 | 6429 / 535 | 8036 / 669 |
| i0_sf | 10 | 16 | 0.011952 | 1.20 | 0.100 | 6429 / 535 | 8036 / 669 |
| i1 | 10 | 1 | 0.001636 | 0.16 | 0.014 | 2946 / 245 | 3683 / 306 |
| i1 | 10 | 4 | 0.006524 | 0.65 | 0.054 | 2946 / 245 | 3683 / 306 |
| i1 | 10 | 16 | 0.026073 | 2.61 | 0.217 | 2946 / 245 | 3683 / 306 |

These fit numbers are host-relative reference arithmetic only (12 logical cores read here, not
a Wyse configuration, and the i1 sample is its fixed stage life); they do not assert a Wyse
resident capacity. The Wyse 5070 CPU/RAM configuration must be read by the script on the owner
run and recorded in its manifest.

### Place for Wyse data (owner command and table format)

Run on the clean Wyse checkout with no other load; record loadavg/uptime before and after:

```sh
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/w" -w /w \
  python:3.13.18-slim python -m lab.perf_life --split val \
  --configs i0,i0_sf,i1 --ticks 2000 --seeds 0,1,2 --populations 1,4,16 \
  --tick-rate 10 --machine wyse-5070 --commit "$(git rev-parse HEAD)" --dirty no \
  --image python:3.13.18-slim --out lab/runs/perf-life-ref2-wyse.json
```

Render the machine comparison and the whole-world table from the recorded JSON only:

```sh
python -c "import json,sys; from lab.perf_life import render_comparison, render_world_costs; \
r=json.load(open(sys.argv[1])); print(render_comparison([r])); print(render_world_costs(r))" \
  lab/runs/perf-life-ref2-wyse.json
```

Wyse table template to fill from that JSON (one row per config and tick rate; per-seed rows
stay in JSON `rows`, scaling in `scaling`):

| machine | hardware (model; cores; GiB) | commit/dirty | config | tick Hz | residents | CPU s/s clock | % one core | % all cores | 40% fit | 50% fit | ticks/s | peak RSS MiB | state MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wyse-5070 | _from JSON manifest/hardware_ | _from JSON_ | i0 / i0_sf / i1 | 10 | 1,4,16 | _from world_costs_ | _from cases_ | _from cases_ | _from fit_ | _from fit_ | _from summary_ | _from rows_ | _from rows_ |

### Research validity (pf2 after)

- **What it shows:** the protocol now runs the full updated SF resident (`SFI0Agent` +
  `BudgetSFJob` over `TrackedContext`), including prep/solve/GPI completion within the tick
  budget (6000 ticks, max 16 nodes/tick), all I1 stages 1-6 on one resident, disk state save,
  separated experiences/replays/updates/predictions, RSS, throughput and 1/4/16 scaling, plus a
  measured world-tick cost and hardware-relative 40/50 % resident-capacity formula. Per-seed
  rows and load/uptime before/after are in the JSON; SF state is ~3.52 MB and takes ~473-490 ms
  to save (partial+solved tables), much larger than frozen I0/I1 state.
- **What it does not show:** the recorded host was loaded (loadavg 7.08/6.19 on 12 cores) and
  the tree was dirty (`commit local`), so all timings are **non-citable reference** and are
  **not** Wyse 5070 measurements; no P1-P6 adequacy, architecture choice or capability score
  is shown; the world has no separate shared simulator beyond `World.apply`, so the world tick
  is one measured transition per tick under that explicit assumption; `i1` per-tick cost uses
  its fixed stage life; no 10 000-tick P5 state run was made; differences < 0.2 are not
  interpreted.
- **Open risks / next test:** host load made this run a reference only; the next smallest test
  is the owner's clean **quiet** Wyse run with the command above (and a 10 000-tick state-size
  run if P5 is near a limit). Re-run with `dirty=no` before treating any number as final proof.

## pf3: actual I1d, SF model updates in life, real ticks/samples/ops, process CPU, shared-tick population (new section)

New `val` cost pilot; all pf1 and pf2 results above are unchanged. Its own command and manifest
are in [perf-life-i1d-manifest.txt](../results/perf-life-i1d-manifest.txt). No resident algorithm,
earlier threshold or registered hypothesis was changed; `test` is refused.

### Design (registered before the pf3 run)

Question: what does the **actual integrated I1d** life cost (LatentModel + per-cause SF
`_SFManager` + gap-VOI + selective skills, stages 1-6), what does an SF resident cost when its
model is **updated during life** and the budgeted SF job is invalidated/refreshed, and how cleanly
can the protocol separate real simulated ticks, timing samples and internal operations, real
process CPU (including work outside internal samples), state save time/bytes, peak per-tick load
and real RSS, with population measured in one shared tick loop instead of sequential whole-life
replays?

Difference from existing experiments: pf1/pf2 above measured `i0`, `i0_sf` with frozen pre-life
practice only (0 life observations) and the older `i1` stages with `TrackedContext`; they treated
the sample count as `ticks`, used sample sums as total CPU, scaled populations by running each
resident's whole life sequentially, and used one `World.apply` transition as the world term.
`i1-integration.md` is the ability protocol for I1d, not a cost measurement;
[screening-sf-i0.md](screening-sf-i0.md) covers SF invalidation checks; [practical-limits.md](../specs/practical-limits.md)
holds provisional budgets. No external literature was read for this measurement protocol; the
only sources are the repo files named here.

Single mechanism: none added. Reused code only: `lab.long_life` I0 (`i0`, strong control),
`lab.skill_sf_i0.SFI0Agent` with `BudgetSFJob` over `TrackedContext` (`i0_sf`) now observes the
same practice pairs in a changed world mid-life so model updates, SF invalidation, update-node
charging and a refreshed budget job are inside the measured life, `lab.i1_life` stages 1-6 with
the current components (`i1`), and the actual `integrated` I1d resident via
`i1_life._i1d_resident` / its existing stage functions (`i1d`, including per-cause SF builds,
skills and its state save via the existing pickle continuity format). No oracle/privileged field
is used inside a resident; `privileged: []`, no capability arm.

Controls and pre-registered decision criteria (fixed before the run): `i0` is the current strong
control on world 0/`val`; `i0_sf`, `i1`, `i1d` share the same world, seed/ticks protocol, isolated
worker process per row, and separated counters. The result will decide: (a) whether the recorded
cost protocol, counters, process-CPU difference, save/RSS/peak fields and shared-tick scaling
are ready for the owner's clean Wyse run; (b) whether mid-life SF model updates invalidate and
refresh the budget job within the tick budget at an acceptable cost; (c) whether shared-tick
population cost/memory scales near-linearly and leaves significant process work outside internal
samples. P1-P6 remain proposals, not requirements; the target is Dell Wyse 5070 CPU-only with
30-40 % mean whole-simulation load target and a hard 50 % limit, expressed hardware-relatively
with explicit assumptions. A single `World.apply` transition is explicitly only a lower bound,
not the full future world cost. Differences < 0.2 are not interpreted; timings from a shared/loaded
host are non-citable reference only; dirty-tree results are not final proof.

### Research validity (pf3 before)

| # | Answer |
|---|---|
| 0 | Value: closes the pf2 gaps for the actual I1d, SF model updates in life, real tick/sample/operation columns, process CPU difference, save/peak/RSS and shared-tick population; one small `val` reference run, no tuning sweep. |
| 1 | Claim limited to these four existing configurations, world 0, `val`, measured ticks/samples, this container/host/image and recorded counters; not Wyse adequacy, learning quality or architecture ranking. |
| 2 | No oracle/privileged field in a resident; task labels/rules stay out; timing shortcut avoided by isolated worker per row, separate setup/save/sample/process CPU and per-seed rows; `test` refused. |
| 3 | Strong control is current I0 (`i0`); `i0_sf`, `i1`, `i1d` are existing compositions on the same world/seed/clock; own counters and setup/save separated. |
| 4 | No capability score/ceiling; cost only; shared-host timings marked non-citable; no threshold inferred from this host; P1-P6 not requirements. |
| 5 | Same world 0, seed/ticks protocol, Docker image and one worker process at a time; experiences/replays/updates/predictions, SF invalidations/update nodes/save, CPU samples/process difference, memory and state separated. |
| 6 | Held out: target Wyse hardware and clean commit via owner run; no new task families. |
| 7 | Per-seed rows, explicit failures/refusals, JSON hash and manifest; load/uptime, hardware and shared-tick settings recorded. |
| 8 | Lifelong costs: uninterrupted I0/SF and fixed I1/I1d resident lives; state bytes/save CPU+wall, p99/max, RSS and process CPU incl. unmeasured difference, shared-tick population 1/4/16. |
| 9 | Next smallest test: owner runs the recorded command on a clean, quiet Wyse checkout; only if 30-40/50 % limits are near or fail, rerun at chosen tick rate/residents and a 10 000-tick state-size run. |

### Command for the owner on the Wyse 5070

```sh
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/w" -w /w \
  python:3.13.18-slim python -m lab.perf_life --split val \
  --configs i0,i0_sf,i1,i1d --ticks 2000 --seeds 0,1,2 --populations 1,4,16 \
  --tick-rate 10 --machine wyse-5070 --commit "$(git rev-parse HEAD)" --dirty no \
  --image python:3.13.18-slim --out lab/runs/perf-life-pf3-wyse.json
```

Render tables from the recorded JSON only:

```sh
python -c "import json,sys; from lab.perf_life import render_comparison, render_world_costs; \
r=json.load(open(sys.argv[1])); print(render_comparison([r])); print(render_world_costs(r))" \
  lab/runs/perf-life-pf3-wyse.json
```

### Results on `val` (2026-12-16, reference; shared host, NON-CITABLE)

Run in the `python:3.13.18-slim` gate container (`--network none`, worktree uncommitted
`commit local`, `dirty yes`); JSON is git-ignored/not archived and was summarized from the
in-memory JSON via a small extraction script (`json.dumps`/sha256). Hardware read from `/proc`:
Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz, 12 logical / 6 physical cores, MemTotal 32 824 900
KiB (~31.3 GiB host view). Manifest: Python 3.13.18, platform
`Linux-6.12.121+deb13-amd64-x86_64-with-glibc2.41`, uptime before `404516.06` s / after
`404576.38` s, `measurement_sequential: true`, `shared_tick_population: true`, `privileged: []`,
`resident_algorithm_changes: false`, JSON sha256
`799e8cfb3b11d1273261425d8d74e10b99a4f925f255b943b0ae3749c079dbb0`. Host load was shared/loaded
(loadavg recorded in the manifest JSON), so every timing below is **non-citable reference only**
and not a Wyse 5070 measurement. World tick: one `skill.World.apply` transition per tick measured
0.347 us mean (2000 ticks) and is marked `full_world_simulation_cost: false` — a lower bound, NOT
the full future world cost.

Configuration lengths: `i0` 2000 ticks; `i0_sf` 13 000 ticks (mid-life change at tick 6000:
96 practice pairs re-observed under `skill_sf.changed_world`, 94 model updates, 1 SF invalidation
and budget-job refresh, update node charged); `i1` fixed stage 1-6 life (405/408/404 real ticks;
1159 samples median); `i1d` fixed integrated stage 1-6 life plus SF stages (815 real ticks, 969
samples median; `--ticks` does not apply to fixed stage lives).

Per-seed rows (`rows`; `ticks` = real simulated ticks, `samples` = timing samples, `ops` =
counted internal operations; CPU mean/p95/p99/max in us per sample; process CPU is real
process_time from before setup through run+save, `diff` = process CPU minus sum of samples):

| config | seed | ticks | samples | ops | exp | replays | updates | predictions | CPU mean/p95/p99/max us | process CPU ms | sample ms | diff ms | save ms | state bytes | RSS peak KiB | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i0 | 0 | 2000 | 2000 | 88812 | 1536 | 0 | 181 | 87095 | 637.7/2824.3/3202.5/3708.2 | 1571.6 | 1275.5 | 296.1 | 36.6 | 245396 | 35444 | 1563.1 |
| i0 | 1 | 2000 | 2000 | 89583 | 1570 | 0 | 195 | 87818 | 631.8/2796.8/3073.5/4049.3 | 1563.2 | 1263.7 | 299.5 | 37.3 | 251884 | 36052 | 1577.6 |
| i0 | 2 | 2000 | 2000 | 87123 | 1560 | 0 | 207 | 85356 | 673.4/2983.0/3657.2/5193.9 | 1645.6 | 1346.9 | 298.7 | 38.0 | 253604 | 36076 | 1480.4 |
| i0_sf | 0 | 13000 | 13000 | 231647 | 192 | 0 | 190 | 53688 | 71.1/153.6/799.5/4880.3 | 1603.3 | 924.3 | 678.9 | 516.3 | 3857417 | 39440 | 12392.1 |
| i0_sf | 1 | 13000 | 13000 | 231647 | 192 | 0 | 190 | 53688 | 70.1/155.8/795.1/4911.3 | 1587.2 | 911.7 | 675.5 | 514.5 | 3857446 | 39524 | 12559.1 |
| i0_sf | 2 | 13000 | 13000 | 231647 | 192 | 0 | 190 | 53688 | 70.4/150.1/813.2/4983.6 | 1586.3 | 915.5 | 670.8 | 510.4 | 3857435 | 39428 | 12518.5 |
| i1 | 0 | 405 | 1167 | 30776 | 331 | 0 | 190 | 30255 | 180.0/770.5/1050.3/1772.4 | 811.3 | 210.1 | 601.2 | 14.3 | 111508 | 35336 | 566.7 |
| i1 | 1 | 408 | 1159 | 29114 | 313 | 0 | 169 | 28632 | 163.5/727.2/1092.9/1679.2 | 736.3 | 189.5 | 546.8 | 12.5 | 100596 | 35400 | 635.1 |
| i1 | 2 | 404 | 1146 | 25104 | 332 | 0 | 167 | 24605 | 166.8/773.4/1299.4/1980.3 | 728.5 | 191.2 | 537.3 | 12.3 | 93368 | 35376 | 636.6 |
| i1d | 0 | 828 | 977 | 15003 | 370 | 0 | 314 | 14319 | 850.8/737.1/1229.0/302075.1 | 1322.6 | 831.2 | 491.4 | 14.7 | 1264989 | 43152 | 675.1 |
| i1d | 1 | 804 | 939 | 10073 | 460 | 0 | 405 | 9208 | 758.1/734.5/1107.3/214441.3 | 1172.7 | 711.9 | 460.8 | 8.7 | 655313 | 39060 | 744.2 |
| i1d | 2 | 815 | 969 | 12402 | 517 | 0 | 439 | 11446 | 881.0/749.7/1364.0/273269.0 | 1378.1 | 853.7 | 524.3 | 14.3 | 1273533 | 42168 | 635.1 |

Separated details from the same JSON: `i0_sf` has 96 setup experiences + 96 life experiences
(94 life model updates; total 190 updates), `sf_invalidations=1`, `sf_update_nodes=1`,
`sf_job_generation=2`, `sf_ready=true` in all seeds; setup CPU 36.9-37.3 ms, save wall
0.537-0.544 s, RSS delta 3476-4180 KiB. `i1`/`i1d` show the difference between real ticks and
samples: e.g. `i1` seed 0 405 real ticks vs 1167 samples, `i1d` seed 0 828 real ticks vs 977
samples; `internal_ops` are counted separately. `i1d` per-seed counters: experiences
370/460/517, own 294/387/436, model updates 281/375/406, VOI updates 33/30/33, SF builds 3/3/3,
SF reuses 2/3/2, SF cells 106496/53248/106496, skill library 3/9/8, skill uses 7/12/10,
latent causes 2/1/2, memory contexts 2/1/2, observations 275/363/383; setup CPU 79.8-83.2 ms,
save 8.7-14.7 ms, RSS peak 39060-43152 KiB, delta 3060-7096 KiB. Process work outside internal
samples is large and explicit: `i0` diff ~296-300 ms, `i0_sf` ~671-679 ms, `i1` ~537-601 ms,
`i1d` ~461-524 ms (includes setup, save and uninstrumented evaluation/control work in stages).

Shared-tick population (`scaling`, config `i0`, 2000 outer shared ticks with all N residents
stepped in each tick; one timing sample per shared tick, not N*ticks samples; save bytes/time per
population also measured):

| population | shared ticks | total ticks | samples | CPU mean shared tick / per resident us | CPU mean/p95/p99/max shared us | process CPU ms | setup ms | state B/resident | save ms total | wall s | wall s/resident | ticks/s total | ticks/s/resident | RSS peak KiB | delta/resident KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2000 | 2000 | 2000 | 669.2 / 669.2 | 669.2/2989.1/3628.7/6063.3 | 1635.5 | 258.7 | 245396 | 35.7 | 1.341 | 1.341 | 1491.8 | 1491.8 | 37072 | 1068 |
| 4 | 2000 | 8000 | 2000 | 2580.3 / 645.1 | 2580.3/6063.9/8749.5/11920.0 | 6339.8 | 1030.5 | 251973 | 145.6 | 5.163 | 1.291 | 1549.4 | 387.3 | 40348 | 1062 |
| 16 | 2000 | 32000 | 2000 | 10829.2 / 676.8 | 10829.2/17145.3/20054.0/41737.2 | 26597.5 | 4318.8 | 251646 | 616.7 | 21.663 | 1.354 | 1477.2 | 92.3 | 50500 | 948 |

Whole-simulation load against the 30-40 % target / 50 % hard limit from `world_costs` (input tick
rate 10 Hz, hardware-relative arithmetic on the 12 logical cores read here, world term = only one
transition/tick lower bound, NOT full world cost; explicit assumptions in JSON; P1-P6 are
proposals, not requirements):

| config | residents | CPU s/s clock | % one core | % all cores | fraction of 50% limit | 30% fit (all/one core) | 40% fit (all/one core) | 50% fit (all/one core) |
|---|---|---|---|---|---|---|---|---|
| i0 | 1 | 0.006381 | 0.638 | 0.053 | 0.0011 | 564 / 47 | 752 / 62 | 940 / 78 |
| i0 | 4 | 0.025513 | 2.551 | 0.213 | 0.0043 | 564 / 47 | 752 / 62 | 940 / 78 |
| i0 | 16 | 0.102042 | 10.204 | 0.850 | 0.0170 | 564 / 47 | 752 / 62 | 940 / 78 |
| i0_sf | 1 | 0.000708 | 0.071 | 0.006 | 0.0001 | 5111 / 425 | 6815 / 567 | 8519 / 709 |
| i0_sf | 4 | 0.002820 | 0.282 | 0.024 | 0.0005 | 5111 / 425 | 6815 / 567 | 8519 / 709 |
| i0_sf | 16 | 0.011272 | 1.127 | 0.094 | 0.0019 | 5111 / 425 | 6815 / 567 | 8519 / 709 |
| i1 | 1 | 0.001671 | 0.167 | 0.014 | 0.0003 | 2158 / 179 | 2877 / 239 | 3597 / 299 |
| i1 | 4 | 0.006676 | 0.668 | 0.056 | 0.0011 | 2158 / 179 | 2877 / 239 | 3597 / 299 |
| i1 | 16 | 0.026692 | 2.669 | 0.222 | 0.0044 | 2158 / 179 | 2877 / 239 | 3597 / 299 |
| i1d | 1 | 0.008511 | 0.851 | 0.071 | 0.0014 | 423 / 35 | 564 / 47 | 705 / 58 |
| i1d | 4 | 0.034035 | 3.403 | 0.284 | 0.0057 | 423 / 35 | 564 / 47 | 705 / 58 |
| i1d | 16 | 0.136128 | 13.613 | 1.134 | 0.0227 | 423 / 35 | 564 / 47 | 705 / 58 |

These fit/percentage numbers are host-relative reference arithmetic only (12 logical cores read
here, not a Wyse configuration, and a single-transition world lower bound) and assert no Wyse
resident capacity. The Wyse CPU/RAM must be read by the script on the owner run.

### Research validity (pf3 after)

- **What it shows:** the protocol now runs the actual integrated I1d life and reports real
  simulated ticks separately from timing samples and internal operations; measures real process
  CPU including an explicit non-sample difference; reports state save time/bytes, p99/max load
  and RSS; exercises SF model updates during life (invalidation, update node, refreshed job);
  runs population 1/4/16 in one shared tick loop; and marks the single `World.apply` world term
  as a lower bound, not full world cost. `i1d` is the most expensive resident on this host
  (median process CPU 1322.6 ms, state 1.26 MB, RSS peak ~42 MiB, 815 real ticks vs 969 samples),
  and its large max sample (~273 ms) is explicitly visible. Shared-tick `i0` per-resident mean
  CPU is ~645-677 us across populations with stable wall/resident ~1.29-1.35 s and
  delta/resident ~948-1068 KiB; process CPU outside samples is substantial for every config.
- **What it does not show:** it is **not** the Wyse 5070 (different CPU, host `/proc` view, shared
  loaded host), the tree is uncommitted/dirty, timings are non-citable reference only, and no
  P1-P6 adequacy or architecture choice is concluded. `i1d` has a fixed stage-life length; its
  max sample includes stage-level work, not a universal stall bound. The world term is one
  transition/tick lower bound, not the full future world; shared scaling was measured for `i0`
  (tick-loop config), not for stage-based I1/I1d populations. Differences < 0.2 are not
  interpreted; no capability score is measured.
- **Open risks / next test:** shared-host load and dirty tree limit citation; the next smallest
  test is the owner's clean quiet Wyse run with the command above (and a 10 000-tick state-size
  run if state is near a limit). Re-run with `dirty=no` before treating any number as final
  proof; if `i1d` max or process difference dominates, profile the stage-level outliers next.

## pf3 r2 follow-up: process/resident/sample CPU, real-tick world cost, I1d population not extrapolated

The pf3 r1 text and numbers above are retained unchanged as **historical** results. This
follow-up fixes the review points; it repeats only the touched `val` protocol with a new run and
new JSON, no new cognitive mechanism, no `test` use.

### Design and decisions (registered before the r2 run)

1. Report three separate CPU columns: **process CPU** (`process_cpu_total_ms`, real
   `process_time` from before setup through run+save), **resident-only CPU**
   (`resident_cpu_ms`, `process_time` inside the original resident's own component calls
   transition/voi/acquirer, excluding evaluator copies/fresh/ceiling controls, world `apply`,
   setup and state save) and **sample CPU** (`sample_cpu_ms`, sum of internal timing samples).
   Resident-only CPU is measured directly with a transparent timer wrapper; deep-copied controls
   are unwrapped and untimed. `resident_cpu_us_per_real_tick` uses real simulated ticks.
2. `world_cost` uses `resident_cpu_us_per_real_tick` (resident-only CPU / real ticks), not the
   sample mean or sample count; fallback to `cpu_us_mean` is only for legacy/unit entries and is
   labelled `resident_cpu_source`.
3. Add a regression test where sample count differs from real tick count (`i1d`: 977/939/969
   samples vs 828/804/815 real ticks; `i1`: 1167/1159/1146 vs 405/408/404) and a direct test
   that `world_cost` uses the real-tick resident field.
4. Do not extrapolate shared-tick population for I1d from I0: multi-resident shared-tick scaling
   is measured only for the scaling config (`i0`); `i0_sf`, `i1`, `i1d` populations > 1 are
   flagged `population_measured=false`, `measurement_status="not measured for this config; no
   extrapolation from another config"` and `shared_population_measured=false`. I1d N=1 is a
   direct single-resident row only. Decisions: if process, resident-only and sample columns were
   conflated or world cost used sample count, the corrected protocol would decide which budget
   limit to re-measure; if I1d shared-tick scaling is needed, it must be measured directly in a
   future shared-tick runner, not inferred from I0. P1-P6 remain proposals; shared/loaded host
   timings are non-citable; dirty tree is not final proof.

### Results on `val` r2 (2026-12-16, reference; shared loaded host, NON-CITABLE)

Command (same configs, rerun after code changes): `python -m lab.perf_life --split val --configs
i0,i0_sf,i1,i1d --ticks 2000 --seeds 0,1,2 --populations 1,4,16 --tick-rate 10 --machine
dev-container --commit local --dirty yes --image python:3.13.18-slim --out
lab/runs/perf-life-pf3-r2.json` in `python:3.13.18-slim` (`--network none`), summarized from
JSON via the temporary extraction script (`json.dumps`/sha256, removed from final tests). Manifest:
Python 3.13.18, platform `Linux-6.12.121+deb13-amd64-x86_64-with-glibc2.41`, hardware `/proc`:
Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz, 12 logical/6 physical cores, MemTotal 32 824 900 KiB,
MemAvailable 28 027 292 KiB; loadavg before `3.52 2.30 1.55 5/770 963`, after
`4.05 2.68 1.73 5/761 978`; uptime before `410644.46` s / after `410704.67` s; measurement
sequential, shared-tick population true; JSON sha256
`1b2884fa3568dc723fba459098c981893f53a96375cfe285c657e19248ff65a1`. All timings are
non-citable reference only under shared/loaded host. World tick (single `World.apply` lower
bound, not full world): 0.363 us mean over 2000 ticks.

Per-seed rows (`ticks` = real ticks, `samples` = timing samples, `ops` = internal ops; CPU
mean/p95/p99/max us per sample; `resident`, `sample`, `process` CPU in ms; `res us/tick` =
resident-only CPU per real tick; save in ms, state bytes, RSS peak KiB):

| config | seed | ticks | samples | ops | exp | repl | upd | pred | CPU mean/p95/p99/max us | resident ms | sample ms | process ms | res us/tick | save ms | state B | RSS peak KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i0 | 0 | 2000 | 2000 | 88812 | 1536 | 0 | 181 | 87095 | 658.0/2856.5/3221.4/6057.1 | 1280.9 | 1315.9 | 1615.7 | 640.5 | 36.8 | 245396 | 36188 |
| i0 | 1 | 2000 | 2000 | 89583 | 1570 | 0 | 195 | 87818 | 643.8/2807.6/3092.3/4050.4 | 1253.0 | 1287.6 | 1586.4 | 626.5 | 37.3 | 251884 | 36088 |
| i0 | 2 | 2000 | 2000 | 87123 | 1560 | 0 | 207 | 85356 | 660.4/2869.8/3488.8/3519.7 | 1286.4 | 1320.9 | 1627.4 | 643.2 | 36.5 | 253604 | 36468 |
| i0_sf | 0 | 13000 | 13000 | 231647 | 192 | 0 | 190 | 53688 | 78.8/159.9/813.2/5031.0 | 683.9 | 1024.1 | 1697.8 | 52.6 | 510.7 | 3857409 | 39924 |
| i0_sf | 1 | 13000 | 13000 | 231647 | 192 | 0 | 190 | 53688 | 78.1/158.7/812.3/5174.1 | 680.3 | 1015.9 | 1683.3 | 52.3 | 504.4 | 3857450 | 39492 |
| i0_sf | 2 | 13000 | 13000 | 231647 | 192 | 0 | 190 | 53688 | 78.0/159.1/804.1/5021.8 | 677.8 | 1013.5 | 1690.5 | 52.1 | 514.1 | 3857437 | 39552 |
| i1 | 0 | 405 | 1167 | 30776 | 331 | 0 | 190 | 30255 | 181.9/758.8/1048.4/1763.0 | 205.0 | 212.3 | 802.5 | 506.2 | 14.0 | 111508 | 36056 |
| i1 | 1 | 408 | 1159 | 29114 | 313 | 0 | 169 | 28632 | 168.2/734.4/1085.0/1661.7 | 188.0 | 194.9 | 742.4 | 460.9 | 12.4 | 100596 | 36048 |
| i1 | 2 | 404 | 1146 | 25104 | 332 | 0 | 167 | 24605 | 168.8/755.5/1256.4/2044.2 | 186.1 | 193.4 | 726.5 | 460.7 | 12.2 | 93368 | 36084 |
| i1d | 0 | 828 | 977 | 15003 | 370 | 0 | 314 | 14319 | 860.4/748.2/1231.0/303801.7 | 105.6 | 840.6 | 1333.0 | 127.5 | 14.0 | 1264989 | 43264 |
| i1d | 1 | 804 | 939 | 10073 | 460 | 0 | 405 | 9208 | 800.1/838.7/1626.9/212892.9 | 103.7 | 751.3 | 1215.8 | 128.9 | 8.4 | 655313 | 39192 |
| i1d | 2 | 815 | 969 | 12402 | 517 | 0 | 439 | 11446 | 879.0/732.2/1347.9/271544.3 | 99.9 | 851.7 | 1378.2 | 122.6 | 14.2 | 1273533 | 42636 |

`i0_sf` still has 96 setup + 96 life experiences, 94 life model updates (190 total), 1 SF
invalidation/update node and refreshed job generation 2, `sf_ready=true` each seed. `i1d` still
has SF builds 3/reuses 2/3/2, skill library 3/9/8, latent causes 2/1/2, observations 275/363/383.
The three CPU columns are distinct (e.g. i1d seed 0: resident 105.6, sample 840.6, process
1333.0 ms; process minus sample 492.3 ms).

Shared-tick population (measured only for `i0`; samples = one per shared tick):

| pop | shared ticks | total ticks | samples | CPU mean shared/per-resident us | process ms | resident ms total | sample ms | res share | save ms total | state B/res | wall s | wall/res s | ticks/s total | RSS peak KiB | delta/res KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2000 | 2000 | 2000 | 657.2 / 657.2 | 1611.7 | 1274.5 | 1314.4 | 0.791 | 35.7 | 245396 | 1.317 | 1.317 | 1519.0 | 37208 | 1060 |
| 4 | 2000 | 8000 | 2000 | 2707.8 / 677.0 | 6639.2 | 5256.5 | 5415.6 | 0.792 | 141.9 | 251973 | 5.418 | 1.355 | 1476.4 | 40324 | 1063 |
| 16 | 2000 | 32000 | 2000 | 10679.0 / 667.4 | 26030.7 | 20758.2 | 21358.0 | 0.797 | 581.7 | 251646 | 21.364 | 1.335 | 1497.8 | 51148 | 968.5 |

Real-tick world cost (resident CPU per real tick, single-transition world lower bound NOT full
world cost; hardware-relative 12 logical-core reference arithmetic, not Wyse capacity; P1-P6
proposals). For `i0_sf`, `i1`, `i1d` only population 1 is measured; populations 4/16 are flagged
`population_measured=false` (**no I1d shared-population extrapolation from I0**), so those N>1
formula rows are not population evidence:

| config | measured pops | resident us/real tick | N=1 CPU s/s | N=1 % all cores | 30% fit all/one | 40% fit all/one | 50% fit all/one | unmeasured pops |
|---|---|---|---|---|---|---|---|---|
| i0 | 1,4,16 | 640.5 | 0.006408 | 0.053 | 562/46 | 749/62 | 936/78 | - |
| i0_sf | 1 | 52.3 | 0.000527 | 0.004 | 6878/573 | 9171/764 | 11464/955 | 4,16 |
| i1 | 1 | 460.9 | 0.004613 | 0.038 | 781/65 | 1041/86 | 1301/108 | 4,16 |
| i1d | 1 | 127.5 | 0.001279 | 0.011 | 2822/235 | 3763/313 | 4704/392 | 4,16 |

### Research validity (pf3 r2 after)

- **What it shows:** process, resident-only and sample CPU are separate measured columns;
  `world_cost` uses resident-only CPU divided by real ticks (`resident_cpu_source` says so);
  shared-tick population is measured for the scaling config `i0` with separate resident/sample/
  process accounting and per-resident save/RSS; I1d shared population is explicitly **not
  measured** and its N>1 cases are flagged, not extrapolated from I0. Regression tests cover
  sample count != tick count and real-tick `world_cost`.
- **What it does not show:** it is still not Wyse 5070 data, shared-host timings are
  non-citable, the tree is uncommitted/dirty (`commit local`), no capability/ceiling result and
  no P1-P6 adequacy claim; resident-only CPU is direct component-call CPU, not a full OS profile;
  I1d multi-resident shared-tick scaling remains open and must be measured directly if needed.
  Differences < 0.2 remain uninterpreted.

## pf3 r3 follow-up: include the resident SF manager in I1d resident-only CPU

The r1 and r2 sections above are kept unchanged as **historical** results. Review #168 found
that `_I1DRunner.run` timed only `("transition", "voi", "acquirer")` and omitted the resident's
`lab.skill_latent_life._SFManager` (`resident.sf`: `_prune()` and `bundle()`), so the r2 I1d
resident-only CPU (105.6/103.7/99.9 ms, 127.5 us/real tick) and I1d fits (2822/3763/4704) were
under-counted. Fix: wrap `resident.sf` with its own `_ResidentTimer` (`sf_cpu_ns`) and add it to
`resident_cpu_ns`; regression test asserts `sf_cpu_ns > 0` and included in `resident_cpu_ns`.
Only the touched I1d `val` rows were rerun (other r2 historical results unchanged; `test`
untouched). New result from JSON via temporary extraction script (removed): JSON sha256
`bdb8f24c9134aa0a06f56c80ed9d32a7e2a6f9b62fb68205bad79b4e0e2284fb`; host was extremely loaded
(loadavg before `21.93 21.80 18.21 19/1309 5`, after `20.98 21.60 18.20 23/1351 9`, uptime
424368.02 -> 424383.97 s), so all r3 timings are **non-citable reference only** and not Wyse
data. World tick (single transition lower bound, not full world): 0.688 us/tick over 2000 ticks.

| i1d seed | real ticks | samples | ops | exp | upd | pred | CPU mean/p95/p99/max us | resident ms | SF ms | sample ms | process ms | res us/tick | save ms | state B | RSS peak KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 828 | 977 | 15003 | 370 | 314 | 14319 | 1659.2/1542.3/2382.7/600958.0 | 1066.6 | 857.2 | 1621.1 | 2617.0 | 1288.1 | 27.7 | 1264989 | 43372 |
| 1 | 804 | 939 | 10073 | 460 | 405 | 9208 | 1498.8/1465.6/2221.3/424796.7 | 870.0 | 710.9 | 1407.4 | 2337.7 | 1082.1 | 15.1 | 655313 | 39320 |
| 2 | 815 | 969 | 12402 | 517 | 439 | 11446 | 1735.8/1489.7/2670.5/541384.5 | 1117.7 | 917.6 | 1682.0 | 2734.7 | 1371.4 | 26.7 | 1273533 | 42256 |

Medians: resident 1066.6 ms (including SF 857.2 ms), sample 1621.1 ms, process 2617.0 ms;
resident/tick 1288.13 us; shares resident 0.408 / sample 0.619; SF builds 3, reuses 2/3/2,
cells 106496/53248/106496; skill library 3/9/8; latent causes 2/1/2; observations 275/363/383.
Real-tick `world_cost` recomputed from this JSON (only touched I1d N=1 direct measurement,
`shared_population_measured=true` for this single-config run; no N>1 extrapolation):
`resident_cpu_s_per_tick=0.001288134`, case N=1 CPU s/s clock 0.012888 (1.289 % one core,
0.107 % all 12 cores, fraction of 50 % limit 0.00215); 30/40/50 % fits 279/372/465 all-core
residents (23/31/38 one-core). The older r2 I1d numbers and fits above remain historical
under-counts; the corrected resident CPU is dominated by the shared SF manager (710.9-917.6 ms).

- **What it shows:** wrapping `resident.sf` raises I1d resident-only CPU to 870.0-1117.7 ms
  (median 1066.6 ms), roughly 10x the r2 value, and its world_cost fit falls accordingly to
  279/372/465; the three CPU columns remain ordered resident/sample <= process.
- **What it does not show:** the r3 run happened at loadavg ~21 and is non-citable; it is not
  Wyse 5070 data, the tree is dirty (`commit local`), no P1-P6 adequacy or capability claim, and
  I1d shared-tick population >1 remains unmeasured/not extrapolated. Differences < 0.2 remain
  uninterpreted.

## pf4: actual I1d population in shared world ticks, CPU split, save/restore, life growth (new section)

**r2 correction:** the pf4 r1 tables below are kept unchanged as historical results. Review #176
found two critical issues: r1 did not route `skill_i0._needs_phase` ticks through the shared clock,
so those 4*NEEDS_TICKS ticks were counted in `real_ticks` without being gated, and r1 called the
shared-loop sample sum whole-process CPU. Both are fixed in the code; the corrected pf4 r2 run and
numbers are in the "pf4 r2 follow-up" section at the end; r1 is superseded on those two points.

New `val` cost pilot; all pf1-pf3 results above are unchanged. Its command and per-seed manifest
are in [perf-life-population-manifest.txt](../results/perf-life-population-manifest.txt). No
resident algorithm, registered hypothesis, existing command or P1-P6 proposal was changed; no
external literature was read for this measurement protocol (repo files named here are the only
sources); `test` is refused by the script and CLI.

### Design and decisions registered before the pf4 run

Question: what does an **actual I1d population** cost when N=1, 4 and 16 residents live in one
**really shared outer tick loop** (not sequential whole-life replays and not I1d extrapolated from
I0), how is CPU split between organisms, world transitions, diagnostics and state save/restore,
how do memory, RSS, save/restore and **load peaks** scale, and does one uninterrupted resident's
state grow across 1x, 2x and 4x lives? Difference from existing experiments: pf3 r2 above measured
I1d only as single-resident rows and explicitly left I1d multi-resident shared ticks open; it also
did not separate world/diagnostics CPU, did not measure restore, and had no 1x/2x/4x life-growth
checkpoints. [i1-integration.md](i1-integration.md) is the ability protocol for I1d;
[research-validity.md](research-validity.md) is the methodology checklist;
[practical-limits.md](../specs/practical-limits.md) holds provisional budgets.

Single mechanism: none added to a resident. Reused code only: the actual `integrated` I1d resident
and its existing stage 1-6 life through `_I1DRunner` (latent-cause model, per-cause SF manager, gap
VOI, selective skills; no parallel algorithm), `i0` as the strong current-solution control on the
same world/seed, and the existing pickle save/restore format. The shared population runner starts
one process with N existing resident stage lives in worker threads and a coordinator that releases
one existing life tick-loop step per active resident per outer tick (task/VOI/needs/acquisition/C
episodes); process/sample CPU is measured between arrivals of the last active resident, while
per-resident clocks use thread CPU. No oracle or privileged field is used in a resident and this is
a cost protocol only (`privileged: []`, `ceiling_oracle: null`, no capability/ceiling arm).

Decisions that the results can change (fixed before the run): (a) if measured I1d process CPU per
resident tick or RSS at N=16 grows beyond 1.5x N=1 (P6 proposal) or a measured population exceeds
the 50% hardware-relative limit, the protocol decides which component (organism, world,
diagnostics, save/restore or sync overhead) to profile/re-measure before any Wyse capacity claim;
(b) if state at 4x life grows nonlinearly or save/restore becomes dominant relative to the loop, it
decides to investigate retention/pruning/save strategy rather than raising budgets; (c) otherwise
the measured rows, explicit assumptions and the recorded Wyse command are ready for the owner's
clean, quiet Wyse run. P1-P6 remain proposals, not requirements. Timings on a shared/loaded host
are marked non-citable reference only; dirty-tree results are not final proof. Differences < 0.2
are not interpreted.

### Research validity (pf4 before)

| # | Answer |
|---|---|
| 0 | Value: directly closes the open I1d shared-population gap, separates organism/world/diagnostics/save CPU, measures save+restore, RSS/load peaks/population scaling and 1x/2x/4x life-state growth; one small reference run, no tuning sweep. |
| 1 | Claim limited to these measured I1d populations, stage life, world 0, `val`, recorded host/image/commit; not Wyse adequacy, not learning quality, not an architecture ranking. |
| 2 | No oracle/privileged field in a resident; no task labels or hidden warning flags; timing shortcut avoided by isolated worker per row/population, per-thread clocks, separated categories and per-seed rows; `test` refused. |
| 3 | Strong control is current I0 (`i0`) on the same world/seed/clock; P1-P6 and priors unchanged; resident-controller copies/fresh controls are evaluator diagnostics only on copies, never mutate the measured resident. |
| 4 | No capability score or ceiling; cost only; shared/loaded-host timings marked non-citable; no threshold inferred from this host; P1-P6 proposals. |
| 5 | Same world 0, protocol, image and one worker at a time; experiences/replays/updates/predictions, organism/world/diagnostics/save/restore CPU, memory and state reported separately. |
| 6 | Held out: target Wyse 5070 hardware and clean commit via owner run; no new task families. |
| 7 | Per-seed rows, explicit failures/refusals, JSON hash and manifest; hardware/loadavg/uptime and shared-tick settings recorded; peaks (p95/p99/max) reported with means. |
| 8 | Lifelong costs: one uninterrupted I1d resident at 1x/2x/4x stage cycles, state bytes and save/restore, no reset; population 1/4/16 in one shared tick loop; other configs not extrapolated. |
| 9 | Next smallest test: owner runs the clean quiet Wyse command below; if a measured population exceeds 50% or P6 fails, profile the component with the largest separated CPU and rerun only that population. |

### Command for the owner on the Dell Wyse 5070

Run from a clean checkout with no other jobs; `--life-growth` checkpoints are on by default.

```sh
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/w" -w /w \
  python:3.13.18-slim python -m lab.perf_life --split val \
  --configs i0,i1d --scale-config i1d --ticks 2000 --seeds 0,1,2 --populations 1,4,16 \
  --tick-rate 10 --machine wyse-5070 --commit "$(git rev-parse HEAD)" --dirty no \
  --image python:3.13.18-slim --out lab/runs/perf-life-pf4-wyse.json
```

Render the machine x configuration, population-load and world tables from the recorded JSON only:

```sh
python -c "import json,sys; from lab.perf_life import render_comparison, render_world_costs; \
r=json.load(open(sys.argv[1])); print(render_comparison([r])); print(render_world_costs(r)); \
print(json.dumps(r['population_costs'], indent=2))" lab/runs/perf-life-pf4-wyse.json
```

Wyse result format (fill from JSON; per-seed rows stay in `rows`, scaling rows in `scaling` with
organism/world/diagnostics/save/restore CPU, state bytes, RSS/load peaks, and `life_growth`):

| machine | hardware | commit | config | ticks | CPU mean/p95/p99/max us | peak RSS MiB | state MiB | ticks/s |
|---|---|---|---|---|---|---|---|---|
| wyse-5070 | _from manifest/hardware_ | _from manifest_ | i0 / i1d | _from summary_ | _from summary_ | _from summary_ | _from summary_ | _from summary_ |

| population | process CPU s/s | % all cores | % 50% limit | organism % | world % | diagnostics % | RSS peak MiB | state B/res | save+restore ms/res | wall s/res | load p99/max us |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 / 4 / 16 | _from population_costs/scaling_ | _from rows_ | _from rows_ | _from rows_ | _from rows_ | _from rows_ | _from rows_ | _from rows_ | _from rows_ | _from rows_ | _from rows_ |

### Results on `val` (2026-12-16, reference; shared loaded host, NON-CITABLE)

Run in the `python:3.13.18-slim` gate container (`--network none`), commit `ead967c`, `dirty: yes`
(uncommitted pf4 worktree), JSON summarized from the in-memory report via a small extraction script
with sha256 `18a95f1d53ddd1868abb6bcb080a67161c010d011a41b5e41e345dd1ee3ff5bd`; raw JSON is
git-ignored and not archived. Hardware from `/proc`: Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz,
12 logical / 6 physical cores, MemTotal 32 824 900 KiB (~31.3 GiB host view). Manifest: Python
3.13.18, platform `Linux-6.12.121+deb13-amd64-x86_64-with-glibc2.41`, uptime before `417710.05` s /
after `417859.28` s, loadavg before `8.82 9.53 11.67 13/775 17`, after `6.80 8.50 10.97 5/739 50`
(shared/loaded host, so all timings below are non-citable reference only), sequential workers,
shared-tick population true, `privileged: []`, no oracle. World tick: one `skill.World.apply`
transition per tick measured 0.683 us mean over 2000 ticks and is marked
`full_world_simulation_cost: false` (lower bound, NOT full future world cost).

Per-seed rows (`rows`; `ticks` = real simulated ticks, `samples` = timing samples, `ops` = counted
internal ops; CPU mean/p95/p99/max us per sample; resident/organism, world, diagnostics and process
CPU in ms; `state` saved bytes, save/restore CPU in ms; RSS peak KiB/delta KiB):

| config | seed | ticks | samples | ops | exp | repl | upd | pred | CPU mean/p95/p99/max us | organism | world | diag | process ms | state B | save/restore ms | RSS peak/delta KiB | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i0 | 0 | 2000 | 2000 | 88812 | 1536 | 0 | 181 | 87095 | 1318.2/5762.9/6538.1/7341.4 | 2558.65 | 8.44 | 98.56 | 3331.29 | 245396 | 70.06/67.75 | 36100/104 | 750.2 |
| i0 | 1 | 2000 | 2000 | 89583 | 1570 | 0 | 195 | 87818 | 1158.3/5897.8/6518.0/8851.5 | 2245.17 | 7.94 | 81.69 | 2768.41 | 251884 | 72.06/63.11 | 36288/44 | 856.6 |
| i0 | 2 | 2000 | 2000 | 87123 | 1560 | 0 | 207 | 85356 | 717.7/3113.5/3925.5/7387.9 | 1388.14 | 5.41 | 58.91 | 1786.92 | 253604 | 36.79/35.62 | 35504/0 | 1376.9 |
| i1d | 0 | 828 | 977 | 15003 | 370 | 0 | 314 | 14319 | 1576.5/785.4/1399.9/496679.8 | 603.95 | 741.80 | 1420.46 | 2902.11 | 1264989 | 15.08/17.89 | 43260/7104 | 299.3 |
| i1d | 1 | 804 | 939 | 10073 | 460 | 0 | 405 | 9208 | 1707.8/1428.7/2304.5/549416.6 | 606.78 | 783.02 | 1539.29 | 3032.61 | 655313 | 9.00/9.02 | 39140/3140 | 274.5 |
| i1d | 2 | 815 | 969 | 12402 | 517 | 0 | 439 | 11446 | 1544.2/760.8/1372.9/445709.6 | 612.73 | 691.99 | 1372.21 | 2799.27 | 1273533 | 14.45/19.30 | 42384/6396 | 304.4 |

Per-seed `i1d` counters: model updates 281/375/406, VOI updates 33/30/33, SF builds 3/3/3, SF
reuses 2/3/2, SF cells 106496/53248/106496, skill library 3/9/8, skill uses 7/12/10, latent causes
2/1/2, memory contexts 2/1/2, observations 275/363/383, lived 850/940/997; `replays` 0. `i0`
counters above are delivered observations/updates/predictions with 0 replays. `state_restore_ok` is
true for every row; save/restore timing includes writing/reading the existing state file. The
large `i1d` single-sample max (~446-549 ms) is the existing stage-level control/outlier work in a
sampled step (reported, not hidden); the mean/p95/p99 columns are separate.

Population scaling in one shared outer tick loop (`scaling`, config `i1d`, measured directly, never
extrapolated from I0; one shared tick sample per round; real ticks differ by seed and are listed):

| population | shared ticks | real ticks/resident | total ticks | exp | repl | upd | pred | load mean/p95/p99/max us | process ms | loop ms | organism ms | world ms | diag ms | state B total/res | save/restore ms total | RSS peak KiB | delta/res KiB | setup ms | wall s | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 865 | 828 | 828 | 370 | 0 | 314 | 14319 | 3699.0/1892.6/15220.6/917668.4 | 3367.47 | 3199.67 | 636.43 | 808.35 | 1754.89 | 1264989/1264989 | 26.93/30.25 | 53248 | 17188 | 85.08 | 3.194 | 259.3 |
| 4 | 877 | 818 median (828,804,815,822) | 3269 | 1732 | 0 | 1487 | 47955 | 18610.7/14346.8/604473.7/4237117.8 | 16875.72 | 16321.55 | 4036.52 | 3703.10 | 8581.93 | 3841343/960335 | 78.05/84.42 | 74404 | 9569 | 357.48 | 16.162 | 202.3 |
| 16 | 949 | 825 median (16 lives 804-870) | 13227 | 6389 | 0 | 5496 | 258087 | 71113.1/333302.1/751079.6/20972817.1 | 69740.77 | 67486.35 | 19890.72 | 14178.57 | 33417.06 | 15320600/957537 | 291.86/413.30 | 168312 | 8270 | 1454.66 | 66.243 | 199.7 |

Separated CPU per resident real tick (`organism/world/diagnostics/process` us) is N=1
769/976/2119/3864, N=4 1235/1133/2625/4993, N=16 1504/1072/2526/5102. Thus whole-process CPU per
resident tick at N=16 is 1.32x N=1 (within the proposed 1.5x P6 factor), while the organism-only
component is 1.96x (thread/GIL/sync overhead under CPython and the shared gate; reported separately,
not hidden). Peak RSS per resident at N=16 is 10.3 MiB (delta 8.1 MiB/resident; the N=1 delta
includes one-time imports in the isolated worker). Save/restore per resident is ~18-30 ms for a
~0.9-1.3 MB pickle state; state bytes per resident at N=4/16 are ~0.96 MB. Load p99/max include
long evaluator/diagnostic sections and barrier waits between shared rounds, not a steady per-tick
bound; max grows with N because all residents wait for the slowest active round.

Life growth on one uninterrupted `i1d` resident (no reset; repeated existing stage cycles, 1x/2x/4x
lengths; cumulative ticks/counters/CPU, state save/restore, RSS peak/delta):

| seed | length x | ticks | exp | repl | upd | pred | lived | model upd | SF builds/reuses/cells | skill lib/uses | latent/ctx/obs | state B | save/restore ms | cum organism/world/diag ms | RSS peak/delta KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 828 | 370 | 0 | 314 | 14319 | 850 | 281 | 3/2/106496 | 3/7 | 2/2/275 | 1264989 | 26.04/29.38 | 1090.8/1145.3/2279.8 | 52908/16532 |
| 0 | 2 | 1637 | 707 | 0 | 573 | 19611 | 1667 | 542 | 5/6/106496 | 5/7 | 2/2/388 | 1271339 | 26.41/29.46 | 1540.5/2295.5/4297.6 | 54916/18540 |
| 0 | 4 | 3294 | 1672 | 0 | 1422 | 39195 | 3592 | 1391 | 10/13/159744 | 7/9 | 3/3/908 | 1922378 | 20.72/28.37 | 2288.3/4036.7/7508.0 | 66104/29728 |
| 1 | 1 | 804 | 460 | 0 | 405 | 9208 | 940 | 375 | 3/3/53248 | 9/12 | 1/1/363 | 655313 | 9.03/8.84 | 506.9/676.7/1255.0 | 42796/7472 |
| 1 | 2 | 1631 | 885 | 0 | 788 | 18703 | 1845 | 757 | 6/6/106496 | 12/22 | 2/2/722 | 1295487 | 15.76/19.31 | 892.9/1369.0/2507.6 | 54664/19340 |
| 1 | 4 | 3254 | 1759 | 0 | 1532 | 30889 | 3679 | 1502 | 11/13/159744 | 14/29 | 3/3/1190 | 1943314 | 22.24/27.84 | 1473.8/2727.1/5151.6 | 65676/30352 |
| 2 | 1 | 815 | 517 | 0 | 439 | 11446 | 997 | 406 | 3/2/106496 | 8/10 | 2/2/383 | 1273533 | 14.63/17.92 | 571.8/640.1/1255.8 | 52672/16484 |
| 2 | 2 | 1649 | 1117 | 0 | 1009 | 28050 | 2077 | 979 | 6/6/106496 | 15/29 | 2/2/882 | 1311070 | 14.73/17.58 | 1533.5/1283.7/2712.2 | 55176/18988 |
| 2 | 4 | 3278 | 2666 | 0 | 2332 | 55202 | 4586 | 2302 | 10/14/106496 | 21/68 | 2/2/1059 | 1328156 | 14.34/17.42 | 2114.4/2575.1/5230.2 | 55280/19092 |

All `state_restore_ok` flags are true. State grows from 1x to 4x by 1.52x/2.97x/1.04x across seeds
(655 KB-1.94 MB absolute) while experiences grow ~3.8-5.2x; restore cost stays ~8-29 ms (pickle
size modest), and RSS delta grows only modestly after the first cycle. No reset or replay occurred
(`replays=0`).

Whole-simulation limits (`world_costs` and `population_costs` from the same JSON; tick rate 10 Hz,
12 logical cores read here, one logical core = 1 CPU-s per clock second; world term is a
single-transition lower bound, NOT full world cost; population_costs uses actual measured
shared-loop rows, not a linear I0 formula; P1-P6 proposals):

| config | residents | process CPU s/s | % one core | % all cores | fraction of 50% limit | measured? |
|---|---|---|---|---|---|---|
| i0 | 1/4/16 | 0.011/0.045/0.180 | 1.1/4.5/18.0 | 0.1/0.4/1.5 | 0.002/0.007/0.030 | row + I0 scaling |
| i1d | 1 | 0.0386 | 3.864 | 0.322 | 0.0064 | yes, shared row |
| i1d | 4 | 0.1997 | 19.971 | 1.664 | 0.0333 | yes, shared row |
| i1d | 16 | 0.8163 | 81.635 | 6.803 | 0.1361 | yes, shared row |

Per-category `population_costs` for i1d: organism all-core % 0.064/0.412/2.005, world
0.081/0.378/1.429, diagnostics 0.177/0.875/3.369 for N=1/4/16 (all <=50% limit; fractions of the
50% hard limit are process 0.0064/0.0333/0.1361). The world_cost fit table (host-relative reference
only, not a Wyse capacity claim): i0 30/40/50% all-core fits 320/427/534 residents, i1d 478/638/798
residents (single-transition world lower bound, linear formula). These numbers are reference
arithmetic on a loaded 12-core host, **not Wyse 5070 measurements**.

### Research validity (pf4 after)

- **What it shows:** the protocol measures actual I1d populations N=1/4/16 in one shared outer tick
  loop (no sequential whole-life replay, no I1d extrapolation from I0), splits organism, world,
  diagnostics, save/restore and whole-process CPU, measures memory/RSS, save/restore bytes+time,
  load peaks and 1x/2x/4x uninterrupted-life state growth. At N=16 whole-process CPU per resident
  tick is 1.32x N=1 (organism-only 1.96x, explaining where sync/thread overhead sits), RSS is
  10.3 MiB/resident peak (8.1 MiB delta/resident), and state grows sublinearly in experiences
  (1.04-2.97x bytes for ~4-5x experiences) with ~8-29 ms restore.
- **What it does not show:** this host is **not** the Dell Wyse 5070, the host was loaded and the
  tree dirty (`commit ead967c`, `dirty=yes`), so timings are non-citable reference only; no P1-P6
  adequacy, no architecture/capability choice, no claim beyond the measured populations. The shared
  loop uses CPython threads/GIL and a coordinator gate, so its 1.96x organism factor is an
  implementation/host measurement, not an intrinsic resident scaling law; load max is stage/
  diagnostic/barrier inflated, not a universal stall bound; world cost remains one transition per
  tick lower bound. Differences < 0.2 are not interpreted.
- **Open risks / next test:** loaded shared host and dirty tree limit citation; next smallest test
  is the owner's clean quiet Wyse run with the recorded Docker command (and per-component profile
  only if a population fails the 50% limit or P6); re-run with `dirty=no` before treating numbers
  as final proof.

## pf4 r2 follow-up: NEEDS ticks in the shared clock, whole-process vs shared-loop CPU (new run)

Review #176 critical fixes; all earlier pf1-pf4 r1 results above are retained unchanged as
historical. No resident algorithm, registered hypothesis, P1-P6 proposal or command changed; no
external literature read; `test` still refused.

### Fixes registered before the r2 run

1. **NEEDS ticks gated:** `skill_i0._needs_phase` uses `skill_i0.time`; the shared population
   runner now installs the same `_LifeTimeProxy` on both `lab.i1_life.time` and
   `lab.skill_i0.time`, so all 4*NEEDS_TICKS (4*120=480) needs ticks per resident pass through the
   same shared tick gate/thread clock and are restored after the run. `gated_tick_calls_by_function`
   is reported per population (per resident `_needs_phase` gated calls = 960: 480 ticks x two
   existing timing points in `_needs_phase`). Only because they are now gated do needs ticks remain
   in `real_ticks`.
2. **CPU label fixed:** `population_cost_load.categories.process` now uses the measured real
   whole-process CPU (`process_cpu_total_ms`: setup + shared loop + final save/restore);
   `categories.shared_loop` uses the shared-loop sample sum (`shared_loop_cpu_ms_total` /
   `loop_process_cpu_ms_total`); `organism`, `world`, `diagnostics` are measured inside the loop and
   are separate. Both are shown and named explicitly.
3. Decisions fixed before this rerun: if gating changes the shared-loop ticks/CPU materially or
   reveals the shared-loop vs whole-process gap, the new JSON values replace the r1 pf4 numbers in
   the corrected tables; if P6 (process CPU per resident tick at N=16 <=1.5x N=1) or the 50% limit
   fails, profile the separated component before any Wyse capacity claim; otherwise the command and
   reference tables are ready for the owner's clean quiet Wyse run. Non-citable on this shared
   loaded host; dirty tree not final proof.

### Research validity (pf4 r2 before)

| # | Answer |
|---|---|
| 0 | Value: corrects the two r1 protocol defects (ungated needs ticks and conflated CPU label) and repeats only the affected I1d population/row/growth val measurement; no new mechanism. |
| 1 | Claim limited to these measured I1d populations, stage life, world 0, `val`, recorded host/image/commit; not Wyse adequacy, learning quality or architecture ranking. |
| 2 | No oracle/privileged field in a resident; no task labels; `skill_i0._needs_phase` now shares the same gate/thread clock; `test` refused. |
| 3 | Strong control current I0 (`i0`) on same world/seed/clock; P1-P6 and priors unchanged; evaluator controls/copies remain diagnostics only. |
| 4 | No capability score/ceiling; shared/loaded-host timings non-citable; no threshold inferred from this host. |
| 5 | Same world 0, protocol, image and one worker at a time; experiences/replays/updates/predictions and CPU categories/memory/state separated. |
| 6 | Held out: Wyse 5070 clean run via owner; no new task families. |
| 7 | Per-seed rows, JSON hash, manifest, loadavg/uptime and gated-call counts recorded. |
| 8 | Lifelong costs: one uninterrupted I1d resident at 1x/2x/4x, shared-tick populations 1/4/16; other configs not extrapolated. |
| 9 | Next smallest test: owner's clean quiet Wyse command below; profile separated components only if a limit/P6 fails. |

### Results on `val` r2 (2026-12-16, reference; shared heavily loaded host, NON-CITABLE)

Run in `python:3.13.18-slim` gate container (`--network none`), commit `3d4b4b1`, `dirty: yes`
(uncommitted r2 fixes), same command/settings as pf4 r1: configs `i0,i1d`, scale_config `i1d`,
ticks 2000, seeds 0,1,2, populations 1,4,16, tick rate 10 Hz, life growth 1x/2x/4x. JSON summarized
via a small extraction script from the in-memory report; sha256
`915d67bf88d9b57bfc5e8fb91a8ed8b5db680b4ffa99ad006ea54ac26fa6cf90`; raw JSON git-ignored/not
archived. Hardware `/proc`: Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz, 12 logical / 6 physical
cores, MemTotal 32 824 900 KiB (~31.3 GiB). Python 3.13.18, platform
`Linux-6.12.121+deb13-amd64-x86_64-with-glibc2.41`; uptime before `422704.15` s / after `422927.14`
s; loadavg before `11.74 9.55 6.26 12/1184 16`, after `24.14 15.88 9.40 30/1421 49` (shared/very
loaded host: all timings non-citable reference only). World tick: 0.628 us mean per single
`World.apply` transition (2000 ticks), `full_world_simulation_cost: false` (lower bound).

Per-seed rows (`rows`; CPU mean/p95/p99/max us per sample; organism/world/diagnostics/process ms;
state B, save/restore ms, RSS peak/delta KiB, ticks/s):

| config | seed | ticks | samples | ops | exp | repl | upd | pred | CPU mean/p95/p99/max us | organism | world | diag | process ms | state B | save/restore ms | RSS peak/delta KiB | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i0 | 0 | 2000 | 2000 | 88812 | 1536 | 0 | 181 | 87095 | 1204.8/5772.9/6389.4/7900.7 | 2332.57 | 8.40 | 98.80 | 3063.48 | 245396 | 46.65/47.83 | 36140/44 | 816.1 |
| i0 | 1 | 2000 | 2000 | 89583 | 1570 | 0 | 195 | 87818 | 1036.8/5210.0/6236.3/8556.3 | 2003.53 | 7.79 | 91.54 | 2767.50 | 251884 | 53.36/72.37 | 35508/8 | 942.6 |
| i0 | 2 | 2000 | 2000 | 87123 | 1560 | 0 | 207 | 85356 | 1356.0/5948.3/7153.0/7900.7 | 2627.74 | 9.26 | 105.53 | 3417.33 | 253604 | 72.34/71.91 | 36088/104 | 726.0 |
| i1d | 0 | 828 | 977 | 15003 | 370 | 0 | 314 | 14319 | 2405.7/1627.8/2614.9/772619.9 | 937.31 | 1058.88 | 2178.34 | 4391.42 | 1264989 | 24.99/28.43 | 43296/7224 | 197.8 |
| i1d | 1 | 804 | 939 | 10073 | 460 | 0 | 405 | 9208 | 2355.5/1498.2/2277.1/618382.0 | 869.63 | 1112.38 | 2122.53 | 4304.79 | 655313 | 15.00/15.24 | 39364/3796 | 195.7 |
| i1d | 2 | 815 | 969 | 12402 | 517 | 0 | 439 | 11446 | 2345.5/1634.5/2885.3/628206.7 | 895.55 | 1040.62 | 2204.72 | 4308.25 | 1273533 | 24.53/28.18 | 42420/6972 | 196.5 |

Per-seed i1d counters unchanged in structure: model updates 281/375/406, VOI updates 33/30/33, SF
builds 3/3/3, SF reuses 2/3/2, SF cells 106496/53248/106496, skill library 3/9/8, skill uses
7/12/10, latent causes 2/1/2, memory contexts 2/1/2, observations 275/363/383, lived 850/940/997;
replays 0; all `state_restore_ok=true`. Summary table from `render_comparison` (medians): i0
ticks 2000, CPU 1204.84/5772.94/6389.41/7900.74 us, organism 2332.57 ms, sample 2409.68 ms,
process 3063.48 ms, RSS 35.2 MiB, state 0.24 MiB, save 53.36 ms, 816.1 ticks/s; i1d ticks 815,
CPU 2355.55/1627.82/2614.89/628206.74 us, organism 895.55 ms, sample 2272.83 ms, process
4308.25 ms, RSS 41.4 MiB, state 1.21 MiB, save 24.53 ms, 196.5 ticks/s.

Shared-tick population r2 (`scaling`, config i1d, needs ticks now gated through same clock):
shared_ticks 1825/1837/1909 (includes 960 gated `_needs_phase` calls per resident: 480 needs ticks
at two timing points each), total real ticks 828/3269/13227, real ticks/resident [828]/
[828,804,815,822]/[828,804,815,822,833,819,847,835,816,827,819,830,833,823,870,806].

| pop | shared ticks | total ticks | exp | repl | upd | pred | load mean/p95/p99/max us | process ms | shared-loop ms | organism ms | world ms | diag ms | state B total/res | save/restore ms total | RSS peak KiB | delta/res KiB | wall s | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1825 | 828 | 370 | 0 | 314 | 14319 | 2407.2/1748.6/4714.8/999689.7 | 4618.36 | 4393.10 | 936.26 | 1069.41 | 2387.44 | 1264989/1264989 | 27.28/29.70 | 53492 | 17508 | 4.421 | 187.3 |
| 4 | 1837 | 3269 | 1732 | 0 | 1487 | 47955 | 10480.0/7727.9/160171.1/3015382.9 | 20128.33 | 19251.72 | 4266.08 | 4692.56 | 10293.07 | 3841343/960335 | 80.69/86.13 | 74104 | 9514 | 20.102 | 162.6 |
| 16 | 1909 | 13227 | 6389 | 0 | 5496 | 258087 | 47393.7/79205.9/693194.0/20263372.8 | 93886.56 | 90474.48 | 26005.58 | 19293.87 | 45175.04 | 15320600/957537 | 315.21/448.40 | 168240 | 8260 | 102.921 | 128.5 |

Gated tick calls by function at pop1/4/16 (aggregated): `_needs_phase` 960/3840/15360 (all four
`_sf_stage` calls per resident), `_c_episode` 478/1935/7867, `_play_task_source` 163/603/2479,
`_run_voi` 112/443/1776, `_self_acquire` 32/128/512, `_stage1` 16/64/256, `_stage6` 64/256/1024;
setup ms 138.57/664.16/2536.86. `shared_loop_cpu_ms_total` is the shared-loop sample sum; whole
process `process_cpu_total_ms` includes setup + shared loop + state save/restore (hence larger:
N=1 4618.36 vs 4393.10). Separated CPU per resident real tick (organism/world/diagnostics/process
us): N=1 1131/1292/2883/5578, N=4 1305/1435/3149/6157 (for N=4 total ticks 3269: organism per
tick 4266.08ms*1000/3269=1305.0), N=16 1966/1459/3415/7098. Whole-process CPU per resident tick
at N=16 is 1.27x N=1 (within P6 1.5x); organism-only is 1.74x (sync/thread/GIL overhead reported
separately). Peak RSS per resident at N=16 is 10.27 MiB (delta 8.07 MiB/resident; N=1 delta
includes worker imports); state per resident ~0.96 MB at N=4/16; save/restore per resident ~15-30
ms (N=16 save 19.70 / restore 28.02 ms). Load p99/max include diagnostic/evaluator sections and
barrier waits, not a steady tick bound.

Life growth r2 (one uninterrupted i1d resident, no reset, 1x/2x/4x):

| seed | x | ticks | exp | upd | pred | lived | model upd | SF builds/reuses/cells | skill lib/uses | latent/ctx/obs | state B | save/restore ms | cum organism/world/diag ms | RSS peak/delta KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 828 | 370 | 314 | 14319 | 850 | 281 | 3/2/106496 | 3/7 | 2/2/275 | 1264989 | 29.16/30.81 | 1141.3/1167.1/2394.4 | 52988/17260 |
| 0 | 2 | 1637 | 707 | 573 | 19611 | 1667 | 542 | 5/6/106496 | 5/7 | 2/2/388 | 1271339 | 28.60/30.33 | 1604.5/2339.4/4501.6 | 55056/19328 |
| 0 | 4 | 3294 | 1672 | 1422 | 39195 | 3592 | 1391 | 10/13/159744 | 7/9 | 3/3/908 | 1922378 | 41.52/48.50 | 2805.1/4688.8/9109.1 | 66144/30416 |
| 1 | 1 | 804 | 460 | 405 | 9208 | 940 | 375 | 3/3/53248 | 9/12 | 1/1/363 | 655313 | 15.77/15.69 | 919.5/1181.8/2255.0 | 42924/6972 |
| 1 | 2 | 1631 | 885 | 788 | 18703 | 1845 | 757 | 6/6/106496 | 12/22 | 2/2/722 | 1295487 | 27.95/33.89 | 1669.4/2354.9/4491.6 | 54680/18728 |
| 1 | 4 | 3254 | 1759 | 1532 | 30889 | 3679 | 1502 | 11/13/159744 | 14/29 | 3/3/1190 | 1943314 | 42.45/48.58 | 2771.7/4716.0/9276.6 | 65776/29824 |
| 2 | 1 | 815 | 517 | 439 | 11446 | 997 | 406 | 3/2/106496 | 8/10 | 2/2/383 | 1273533 | 30.14/32.97 | 1130.4/1153.7/2368.1 | 52688/16524 |
| 2 | 2 | 1649 | 1117 | 1009 | 28050 | 2077 | 979 | 6/6/106496 | 15/29 | 2/2/882 | 1311070 | 28.99/30.25 | 3142.8/2347.8/5264.8 | 55244/19080 |
| 2 | 4 | 3278 | 2666 | 2332 | 55202 | 4586 | 2302 | 10/14/106496 | 21/68 | 2/2/1059 | 1328156 | 27.63/29.51 | 4279.6/4757.7/10148.2 | 55388/19224 |

State bytes growth 1x->4x unchanged: 1.52x/2.97x/1.04x; replays 0; all restore ok; RSS delta
grows modestly after first cycle.

Whole-simulation limits r2 (`population_costs`: `process` = real whole process CPU including
setup+loop+save/restore; `shared_loop` = shared-loop sample sum; both use measured total real
ticks; tick rate 10 Hz, 12 logical cores; not extrapolated; assumptions in JSON):

| category (i1d) | N=1 all-core % / one-core % / fraction of 50% limit | N=4 | N=16 |
|---|---|---|---|
| process | 0.465 / 5.578 / 0.0093 | 2.052 / 24.629 / 0.0410 | 9.464 / 113.570 / 0.1893 |
| shared_loop | 0.442 / 5.306 / 0.0088 | 1.963 / 23.557 / 0.0393 | 9.120 / 109.442 / 0.1824 |
| organism | 0.094 / 1.131 | 0.435 / 5.220 | 2.621 / 31.458 |
| world | 0.108 / 1.292 | 0.478 / 5.742 | 1.945 / 23.339 |
| diagnostics | 0.240 / 2.883 | 1.050 / 12.595 | 4.554 / 54.646 |

All measured i1d populations are within the 50% hard limit and the 30-40% mean-target ceiling on
this 12-core host reference (process fractions of 50% limit 0.0093/0.0410/0.1893). World-cost fit
table from same JSON (host-relative single-transition lower-bound formula, not Wyse capacity):
i0 30/40/50% all-core fits 308/411/514 residents, i1d 327/436/546; world_cost rows i0 N=1/4/16
CPU s/s 0.012/0.047/0.187 (1.2/4.7/18.7% one core; 0.1/0.4/1.6% all cores), i1d
0.011/0.044/0.176 (1.1/4.4/17.6% one core; 0.1/0.4/1.5% all cores). These remain reference
arithmetic on a loaded 12-core host, **not Wyse 5070 measurements**.

### Research validity (pf4 r2 after)

- **What it shows:** r2 fixes both r1 review defects: `_needs_phase` needs ticks are passed through
  the same shared tick proxy/gate (`gated_tick_calls_by_function["_needs_phase"]` =
  960/3840/15360, i.e. 480 needs ticks per resident) and the whole-process CPU label is now the
  measured real process CPU, with shared-loop CPU reported separately. On this loaded reference
  run, N=16 whole-process CPU per resident tick is 1.27x N=1 (P6 process criterion) and 18.9% of
  the 50% limit; organism-only grows 1.74x; RSS peak/resident 10.27 MiB (delta 8.07 MiB); state
  ~0.96 MB/res with ~20-28 ms save/restore; 1x->4x state bytes grow 1.04-2.97x for ~4-5x
  experiences with sublinear RSS after first cycle.
- **What it does not show:** not Wyse 5070 data; host heavily loaded (loadavg up to 24.14) and tree
  dirty (`3d4b4b1`, dirty=yes), so timings are non-citable reference only; no P1-P6 adequacy,
  capability/architecture choice, or extrapolation beyond measured N=1/4/16. Shared loop uses
  CPython threads/GIL, so organism ratio and barrier-inflated p99/max are implementation/host
  measurements; world term remains single-transition lower bound; differences < 0.2 not
  interpreted.
- **Open risks / next test:** loaded host and dirty tree limit citation; owner's clean quiet Wyse
  command above is the next smallest test; profile separated components only if a population exceeds
  50% or P6 fails; re-run with `dirty=no` before final proof.

## Merge of #168 and #176: combined reference rerun (new section)

This section records the merge resolution of PF4 (#176) with main after #168/#178 and one new `val`
reference rerun of the combined code. All earlier pf1-pf4 numbers (including pf3 r3 and pf4 r1/r2)
are retained unchanged as historical results; their meaning and limits are not rewritten. No
resident algorithm, registered hypothesis, threshold or existing command was changed; `test` is
refused by the script and CLI.

### Merge decisions (fixed before the rerun)

1. `_I1DRunner.run` keeps both sides of the conflict: it wraps `("transition", "voi", "acquirer")`
   with one resident timer and `("sf",)` with a separate SF timer (`sf_cpu_ns`), and passes the
   injected `clock` argument to both wrapper groups. `resident_cpu_ns` is the sum of both timers, so
   I1d resident-only CPU includes the resident SF manager (from #168) and the shared-tick population
   still uses thread CPU/tick gating (from #176). `_measure_row` keeps `sf_cpu_ms` together with
   `run_cpu_ms`, `organism_cpu_ms`, `world_cpu_ms` and `diagnostics_cpu_ms`; there are no duplicate
   fields or functions.
2. `world_cost` continues to use `resident_cpu_us_per_real_tick` (resident-only CPU divided by real
   simulated ticks, not samples), process/resident/sample CPU stay separate, `skill_i0._needs_phase`
   ticks stay gated through the shared clock (r2 fix), I1d populations N=1/4/16 are measured
   directly in one shared outer tick loop, and `population_cost_load` labels real whole-process CPU
   (`process`) separately from the shared-loop sample sum (`shared_loop`). `test` (and `train`) is
   refused and writes no output.
3. Decisions: the merge is accepted if the existing regression suite and the new mechanism tests
   pass, the rerun JSON shows `sf_cpu_ms > 0` inside `resident_cpu_ms`, `run_cpu_ms` equals
   organism + world + diagnostics, needs gating counts are `960/3840/15360` for N=1/4/16, and all
   measured populations remain within the 50 % hard limit under the recorded host arithmetic. If
   any failed, the affected component would be profiled before any Wyse capacity claim; otherwise
   the corrected tables remain reference-only input for the owner's clean quiet Wyse run. P1-P6
   remain proposals; timings on this shared host with a dirty tree are non-citable reference only;
   differences < 0.2 are not interpreted.

### Research validity (merge rerun before)

| # | Answer |
|---|---|
| 0 | Value: verifies that the merged code keeps both review-corrected CPU/world-tick/needs-gating mechanisms and measures the combined I1d row and N=1/4/16 shared population once; no new cognitive mechanism, no tuning sweep. |
| 1 | Claim limited to these existing configurations (`i0`, `i1d`), world 0, `val`, recorded ticks, this development container/host/image/commit; not Wyse 5070 adequacy, learning quality or architecture ranking. |
| 2 | No oracle/privileged field in a resident (`privileged: []`, `ceiling_oracle: null`); no task labels; timing shortcuts avoided by isolated worker process per row, separate setup/save/tick fields, per-seed rows and explicit unmeasured population flags; `test` refused. |
| 3 | Strong control is the current I0 (`i0`) on the same world/seed/clock; `i1d` is the existing integrated composition; no capability/ceiling arm is needed for a cost protocol (marked ceiling: none). |
| 4 | No capability score, ceiling or floor; cost only; shared-host timings are marked non-citable reference; no threshold is inferred from this host; P1-P6 stay proposals. |
| 5 | Same world 0, seed/ticks protocol, Docker image and one worker process at a time; experiences/replays/updates/predictions, organism/world/diagnostics/run/sample/process/save/restore CPU, memory and state are reported separately. |
| 6 | Held out: target Dell Wyse 5070 hardware and clean commit via the owner run; no new task families and no generalization claim. |
| 7 | Per-seed rows, explicit refusals, JSON manifest/hash, hardware, loadavg/uptime before/after, gated-call counts and peak/mean fields recorded. |
| 8 | Lifelong costs: uninterrupted I0 and fixed I1d stage lives, 1x/2x/4x life-growth checkpoints without reset, shared-tick population 1/4/16; other configs are not extrapolated from I0. |
| 9 | Next smallest test: owner runs the recorded clean, quiet Wyse 5070 command below; re-measure/profile only if a population exceeds 50 % or P6 fails, and run the 10 000-tick state-size check if P5 is near a limit. |

### Results on `val` (merge rerun, 2026-12-17, reference; shared host, dirty tree, NON-CITABLE)

Executed inside the `python:3.13.18-slim` fast-gate container (`--network none`) through
`perf_life.evaluate` with `configs=("i0", "i1d")`, `scale_config="i1d"`, `ticks=2000`,
`seeds=(0,1,2)`, `populations=(1,4,16)`, `tick_rate=10.0`, `life_growth=True`,
`machine="dev-container"`, `commit="6f4c129"`, `dirty="yes"`,
`image="python:3.13.18-slim"`, using the same settings as the PF4 command below. The JSON was written
to `/tmp/perf-life-merge.json` inside the read-only container and summarized from that file by a
small extraction script; raw JSON is not archived. JSON sha256
`fb0d9681acdfc719e2320c6f9fd86f32cb38920b048b9c31ac7d25c63e248dfc`. Manifest: Python 3.13.18,
platform `Linux-6.12.121+deb13-amd64-x86_64-with-glibc2.41`; hardware read from the container's
`/proc`: Intel(R) Xeon(R) CPU E5-1650 v2 @ 3.50GHz, 12 logical / 6 physical cores, MemTotal
32 824 900 KiB (~31.3 GiB host view) — development-container reference hardware, **not** Wyse
hardware. Loadavg before `2.43 2.26 2.08 5/579 991`, after `2.34 2.30 2.11 2/556 1024`; uptime
before `477683.54` s / after `477795.28` s; measurement sequential, shared-tick population true,
`privileged: []`, `ceiling_oracle: null`, `resident_algorithm_changes: false`. Because the machine is
a shared development host and the tree is dirty (`commit 6f4c129`, `dirty=yes`), every timing below
is **non-citable reference only** and not a Wyse 5070 measurement. World tick (single `World.apply`
transition lower bound, not full world cost): 0.354 us mean over 2000 ticks
(`world_tick_cpu_us_total=707.069`).

Per-seed rows (`ticks` = real simulated ticks, `samples` = timing samples, `ops` = counted internal
operations; CPU mean/p95/p99/max us per sample; `res` = resident-only CPU including SF, `sf` =
resident SF manager part, `sample` = sample sum, `process` = whole process CPU, `run` = CPU around the
run call, `org/world/diag` = separated run categories; `save/restore` ms; RSS peak/delta KiB):

| config | seed | ticks | samples | ops | exp | repl | upd | pred | CPU mean/p95/p99/max us | res | sf | sample | process | run | org/world/diag ms | res us/tick | save/restore ms | state B | RSS peak/delta KiB | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| i0 | 0 | 2000 | 2000 | 88812 | 1536 | 0 | 181 | 87095 | 654.2/2833.4/3200.2/3380.8 | 1265.94 | 0.00 | 1308.40 | 1657.50 | 1324.46 | 1265.94/4.94/53.57 | 632.97 | 34.60/31.65 | 245396 | 40944/64 | 1509.96 |
| i0 | 1 | 2000 | 2000 | 89583 | 1570 | 0 | 195 | 87818 | 642.7/2773.9/3040.9/4029.0 | 1242.73 | 0.00 | 1285.41 | 1630.94 | 1301.52 | 1242.73/5.05/53.74 | 621.36 | 35.65/33.04 | 251884 | 40832/0 | 1536.62 |
| i0 | 2 | 2000 | 2000 | 87123 | 1560 | 0 | 207 | 85356 | 669.2/2908.6/3565.2/3619.6 | 1295.73 | 0.00 | 1338.41 | 1691.42 | 1354.53 | 1295.73/4.96/53.84 | 647.87 | 34.95/34.00 | 253604 | 40960/64 | 1476.47 |
| i1d | 0 | 828 | 977 | 15003 | 370 | 0 | 314 | 14319 | 1380.8/739.3/1214.1/425778.7 | 532.74 | 427.00 | 1349.07 | 2586.75 | 2472.47 | 532.74/664.16/1275.57 | 643.40 | 13.00/16.92 | 1264989 | 46436/5308 | 334.87 |
| i1d | 1 | 804 | 939 | 10073 | 460 | 0 | 405 | 9208 | 1293.3/739.3/1120.6/332784.4 | 428.80 | 347.05 | 1214.37 | 2388.20 | 2287.51 | 428.80/653.82/1204.90 | 533.33 | 7.06/8.77 | 655313 | 42192/1292 | 351.46 |
| i1d | 2 | 815 | 969 | 12402 | 517 | 0 | 439 | 11446 | 1425.6/741.5/1335.5/399210.7 | 558.99 | 456.07 | 1381.39 | 2665.04 | 2549.04 | 558.99/669.85/1320.21 | 685.87 | 12.99/17.29 | 1273533 | 45692/4816 | 319.72 |

The merged SF accounting is active (`sf_cpu_ms` = 427.00/347.05/456.07 ms for i1d seeds
0/1/2, part of `resident_cpu_ms`; `i0` has 0). `run_cpu_ms` equals `organism_cpu_ms +
world_cpu_ms + diagnostics_cpu_ms` for every row. `i1d` counters: model updates 281/375/406, VOI
updates 33/30/33, SF builds 3/3/3, SF reuses 2/3/2, SF cells 106496/53248/106496, skill library
3/9/8, skill uses 7/12/10, latent causes 2/1/2, memory contexts 2/1/2, observations 275/363/383,
lived 850/940/997, replays 0. `i0` counters remain delivered experiences/updates/predictions with 0
replays. All rows have `state_restore_ok=true`. Save/restore timings include writing/reading the
existing state files; the large i1d single-sample max (~333-426 ms) is the existing stage-level
outlier in a sampled step, visible separately from the mean/p95/p99.

Shared-tick population (`scaling`, config `i1d`, measured directly in one shared outer tick loop;
one sample per shared tick; NEEDS ticks gated by the same proxy/clock):

| pop | shared ticks | real ticks/resident | total ticks | exp | repl | upd | pred | load mean/p95/p99/max us | process ms | shared-loop ms | organism ms | world ms | diag ms | state B total/res | save/restore ms total | RSS peak KiB | delta/res KiB | setup ms | wall s | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1825 | [828] | 828 | 370 | 0 | 314 | 14319 | 1410.4/1038.3/4701.2/593815.8 | 2701.32 | 2573.90 | 547.56 | 645.53 | 1380.81 | 1264989/1264989 | 12.99/17.13 | 56652 | 15772 | 79.96 | 2.566 | 322.7 |
| 4 | 1837 | 828,804,815,822 | 3269 | 1732 | 0 | 1487 | 47955 | 5729.9/5344.6/82553.5/1616452.2 | 10958.84 | 10525.80 | 2140.84 | 2619.80 | 5765.16 | 3841343/960335 | 40.94/49.36 | 77052 | 9029 | 317.52 | 10.382 | 314.9 |
| 16 | 1909 | 16 lives 804-870 | 13227 | 6389 | 0 | 5496 | 258087 | 25284.3/38604.1/359359.3/10216504.3 | 49950.98 | 48267.64 | 13093.75 | 10472.38 | 24701.51 | 15320600/957537 | 154.07/183.94 | 169432 | 8023 | 1287.06 | 47.257 | 279.9 |

Gated tick calls by function at N=1/4/16: `_needs_phase` 960/3840/15360 (480 gated needs ticks per
resident at two timing points), `_c_episode` 478/1935/7867, `_play_task_source` 163/603/2479,
`_run_voi` 112/443/1776, `_self_acquire` 32/128/512, `_stage1` 16/64/256, `_stage6` 64/256/1024.
Separated CPU per resident real tick (organism/world/diagnostics/process us) is N=1
661/780/1668/3262, N=4 655/801/1764/3352, N=16 990/792/1868/3776: process per resident tick at
N=16 is 1.16x N=1 (within the proposed 1.5x P6 factor), while organism-only is 1.50x (thread/GIL/sync
overhead under CPython and the shared gate, reported separately). Peak RSS per resident at N=16 is
10.3 MiB overall (delta 7.8 MiB/resident; N=1 delta includes worker imports).

Whole-simulation load from the same JSON (`population_costs`, tick rate 10 Hz, 12 logical cores read
here; `process` = real whole-process CPU including setup+loop+save/restore, `shared_loop` = shared-loop
sample sum; measured total real ticks; not extrapolated; host-relative reference only, not Wyse):

| category (i1d) | N=1 all-core % / one-core % / fraction of 50% limit | N=4 | N=16 |
|---|---|---|---|
| process | 0.272 / 3.262 / 0.00544 | 1.117 / 13.409 / 0.02235 | 5.035 / 60.423 / 0.10071 |
| shared_loop | 0.259 / 3.109 / 0.00518 | 1.073 / 12.880 / 0.02147 | 4.866 / 58.387 / 0.09731 |
| organism | 0.055 / 0.661 | 0.218 / 2.620 | 1.320 / 15.839 |
| world | 0.065 / 0.780 | 0.267 / 3.206 | 1.056 / 12.668 |
| diagnostics | 0.139 / 1.668 | 0.588 / 7.054 | 2.490 / 29.880 |

World-cost fit from the same JSON (host-relative single-transition lower-bound formula; P1-P6
proposals; not a Wyse capacity claim): `i0` has measured population `[1]` only (N=4/16 flagged
`population_measured=false`, no extrapolation) with resident CPU 632.97 us/real tick and
30/40/50 % all-core fits 568/758/947 (one-core 47/63/78); `i1d` has measured `[1,4,16]` with
resident CPU 643.40 us/real tick, N=1/4/16 CPU s/s clock 0.006438/0.025740/0.102948 (0.054/0.214/0.858 %
all cores; fractions of 50 % limit 0.00107/0.00429/0.01716) and 30/40/50 % all-core fits
559/746/932 (one-core 46/62/77). All measured populations are within the 50 % hard limit on this
12-core reference host; the numbers remain reference arithmetic on a shared development container,
**not Wyse 5070 measurements**.

Life growth on one uninterrupted `i1d` resident (no reset; repeated existing stage cycles at 1x/2x/4x):

| seed | x | ticks | exp | upd | pred | lived | state B | save/restore ms | cum organism/world/diag ms | RSS peak/delta KiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 828 | 370 | 314 | 14319 | 850 | 1264989 | 13.31/16.58 | 539.5/664.8/1280.6 | 65868/17540 |
| 0 | 2 | 1637 | 707 | 573 | 19611 | 1667 | 1271339 | 13.11/15.92 | 760.2/1338.7/2429.8 | 67356/19028 |
| 0 | 4 | 3294 | 1672 | 1422 | 39195 | 3592 | 1922378 | 19.75/26.82 | 1341.2/2678.6/4915.4 | 76900/28572 |
| 1 | 1 | 804 | 460 | 405 | 9208 | 940 | 655313 | 7.00/9.07 | 434.5/654.4/1205.2 | 46440/5428 |
| 1 | 2 | 1631 | 885 | 788 | 18703 | 1845 | 1295487 | 13.10/18.24 | 798.6/1311.1/2403.9 | 56232/15220 |
| 1 | 4 | 3254 | 1759 | 1532 | 30889 | 3679 | 1943314 | 20.28/26.95 | 1344.3/2624.3/4940.8 | 66536/25524 |
| 2 | 1 | 815 | 517 | 439 | 11446 | 997 | 1273533 | 12.86/17.24 | 555.1/674.7/1326.4 | 55832/14776 |
| 2 | 2 | 1649 | 1117 | 1009 | 28050 | 2077 | 1311070 | 13.92/16.42 | 1499.2/1343.4/2870.1 | 57476/16420 |
| 2 | 4 | 3278 | 2666 | 2332 | 55202 | 4586 | 1328156 | 14.09/15.92 | 2083.2/2688.1/5468.6 | 57672/16616 |

All checkpoints have `state_restore_ok=true` and `replays=0`; state bytes grow 1.52x/2.97x/1.04x
from 1x to 4x across seeds 0/1/2, matching the deterministic state sizes of the historical runs.

### Research validity (merge rerun after)

- **What it shows:** on this shared development container, the merged code keeps both sides of the
  conflict working together: I1d `resident_cpu_ms` includes the SF manager (`sf_cpu_ms` 347-456 ms of
  resident 429-559 ms) while `clock` injection still reaches both component groups in shared ticks;
  per-row CPU splits (`run = organism + world + diagnostics`, separate process/sample/resident) are
  coherent; `skill_i0._needs_phase` totals are gated (`960/3840/15360`); shared-tick I1d populations
  N=1/4/16 run directly (no extrapolation) with whole-process and shared-loop labels separate, and
  all measured populations are within the 50 % hard limit on the recorded 12-core host reference;
  1x/2x/4x state growth is unchanged from the historical deterministic sizes.
- **What it does not show:** it is **not** a Dell Wyse 5070 measurement (different CPU and host
  `/proc` view), the host is shared and the tree is dirty (`commit 6f4c129`, `dirty=yes`), so all
  timings are non-citable reference only; no P1-P6 adequacy, architecture or capability conclusion
  is drawn; no capability ceiling/floor is measured (cost protocol only, `ceiling_oracle: null`);
  the shared loop uses CPython threads/GIL and a barrier, so scaling ratios are implementation/host
  measurements; the world term is one transition per tick lower bound; differences < 0.2 are not
  interpreted. The earlier r3/r2 numbers remain historical reference and are not superseded as
  measurements of Wyse.
- **Open risks / next test:** shared-host load, dirty tree and single dev container limit citation;
  the next smallest test is the owner's clean quiet Wyse command below with `dirty=no`, plus a
  10 000-tick state-size run if P5 is near a limit; profile a separated component only if a measured
  population exceeds 50 % or P6 fails.

## Reference results vs Dell Wyse 5070 measurements (separated)

All measured results anywhere above (pf1, pf2, pf3 r1-r3, pf4 r1-r2 and the merge rerun) are
**reference measurements on the development container / development host**: the hardware shown in
those manifests is the development machine read from `/proc` inside the container (for example
Intel Xeon E5-1650 v2, 12 logical / 6 physical cores, ~31.3 GiB host view), the host is shared and
the worktree is usually dirty. They are reference only, non-citable for the target and **must not
be read as Dell Wyse 5070 measurements or Wyse hardware parameters**. The Wyse target computer is
the owner's separate machine (Dell Wyse 5070); no Wyse measurement has been recorded in this
repository yet.

### Wyse measurements (none recorded yet)

Place for the owner's clean, quiet Wyse 5070 run: record the JSON manifest fields (commit/dirty,
image, Python/platform, Wyse hardware read from `/proc/cpuinfo` and `/proc/meminfo`, loadavg and
uptime before/after, JSON sha256), then fill the tables below from that JSON only (never from
memory and never using development-host hardware). Per-seed rows remain in the JSON `rows`,
population rows in `scaling`, growth checkpoints in `life_growth`.

Owner command for the combined PF4 + merge code (run from a clean checkout with no other jobs):

```sh
DIRTY=no   # require `git status --porcelain` to be empty
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/w" -w /w \
  python:3.13.18-slim python -m lab.perf_life --split val \
  --configs i0,i1d --scale-config i1d --ticks 2000 --seeds 0,1,2 --populations 1,4,16 \
  --tick-rate 10 --machine wyse-5070 --commit "$(git rev-parse HEAD)" --dirty "$DIRTY" \
  --image python:3.13.18-slim --out lab/runs/perf-life-pf4-wyse.json
```

Render the tables from the recorded JSON only:

```sh
python -c "import json,sys; from lab.perf_life import render_comparison, render_world_costs; \
r=json.load(open(sys.argv[1])); print(render_comparison([r])); print(render_world_costs(r)); \
print(json.dumps(r['population_costs'], indent=2))" lab/runs/perf-life-pf4-wyse.json
```

Wyse measurement tables to fill from that JSON (blank cells are the place for Wyse values; no Wyse
values exist yet):

| machine | hardware (Wyse model; cores; GiB) | commit/dirty | config | ticks | samples | ops | CPU mean/p95/p99/max us | resident CPU ms | sample CPU ms | process CPU ms | peak RSS MiB | state MiB | save ms | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wyse-5070 | _from Wyse JSON manifest/hardware_ | _from Wyse JSON_ | i0 / i1d |  |  |  |  |  |  |  |  |  |  |  |

| population (i1d) | shared ticks | total ticks | process CPU s/s | process % all cores | shared-loop ms | organism ms | world ms | diagnostics ms | state B/resident | save/restore ms total | RSS peak MiB | delta/resident MiB | wall s | ticks/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 4 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 16 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

| per-seed row (i1d) | ticks | samples | ops | exp | repl | upd | pred | resident/sf/sample/process ms | res us/tick | save/restore ms | state B | RSS peak/delta KiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seed 0 / 1 / 2 |  |  |  |  |  |  |  |  |  |  |  |  |

| life growth (i1d) | x | ticks | exp | upd | pred | state B | save/restore ms | cum organism/world/diag ms | RSS peak/delta KiB |
|---|---|---|---|---|---|---|---|---|---|
| seed 0 / 1 / 2 | 1 / 2 / 4 |  |  |  |  |  |  |  |  |

The owner accepts or rejects P1-P6 after this clean Wyse run; no threshold is changed here.
