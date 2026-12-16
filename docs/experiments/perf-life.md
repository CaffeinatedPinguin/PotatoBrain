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
