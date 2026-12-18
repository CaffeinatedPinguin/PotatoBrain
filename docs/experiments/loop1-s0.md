# LOOP1 S0 integrity harness (`val`, not citable)

Date: 2026-12-18. Status: S0 stage only (minimal 2D world, organism-environment contract,
integrity harness and I1e adapter feasibility check). No capability experiment, no world,
population, reproduction, GUI, brain architecture choice, new dependency or change to existing
results, thresholds, commands or manifests. `val` only; `test` is refused by API and CLI.
New files: `lab/loop1_world.py`, `lab/loop1_contract.py`, `lab/loop1_s0.py`,
`lab/tests/test_loop1_s0.py`; manifest `docs/results/loop1-s0-manifest.txt`.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: verifies that a structurally new 2D partial-view observation/action contract has a whitelisted observation, deterministic world/body/brain/evaluator separation, isolated RNGs, real action-to-future-state effects, versioned save/restore and a brain swap, and checks whether the existing I1e components can be mapped without information loss. Worth a tiny `val` harness: S1/S2 are only justified if integrity holds and the adapter question has a concrete answer. |
| 1 | Claim and limits: supports only S0 integrity of this 2D contract on `val` with stub brains (`random`, `reactive`). It is not a capability result, not an architecture ranking, not evidence about a world/biology/general intelligence, and makes no `test` or M2 claim. A negative integrity or adapter result is a valid answer and stops the stage. |
| 2 | Shortcuts and leakage: observation whitelist is `version`, `sensor_patch`, `own_needs`, `last_outcome`, `done`; same-world-seed worlds differing only in hidden walls, stocks and schedule outside the patch produce the same public observation and the same brain decisions; a spy brain receives only `Observation` objects; the evaluator is a separate object; no oracle is present in a stub brain. `test` refusal is tested through API and CLI. |
| 3 | Controls: S0 only needs deterministic repeats, mid-life save/restore, fresh-brain swap and same action-sequence world-transition parity against the same world/body/brain seeds; stub brains are test fixtures, not candidate strategies. Strong capability controls (wall-follower, explicit-map planner, tabular Q, matched fresh twin, marked ceiling) belong to S1/S2 and are not claimed here. |
| 4 | Discriminating difficulty: S0 is an integrity harness, not a difficulty task; no score, normalized target or floor/ceiling claim is made. Six independent flags (`partial_view`, `two_needs`, `exploration`, `delayed_consequence`, `availability_change`, `midlife_change`) are tested one at a time with observable isolated effects; a toggle whose removal is < 0.2 in later capability comparisons would not be retained as a claimed difficulty. |
| 5 | Fair comparison: same world seed/start/actions/observation/budget for every repeat, save/restore and brain-swap check. Brain counters report `own_exp`, `delivered_exp`, `updates`, `replays`, `predictions`, `decisions` separately; CPU per tick and snapshot `state_bytes` are reported; shared-host timings are not citable; peak RSS is process-wide. |
| 6 | Generalization: only `val` worlds 0..2 and brain seeds 0..2 are used; layouts/starts/resources/schedules derive deterministically from `(split, world index)` streams and are not tuned. No claim across split/task families; `test` is never used. |
| 7 | Outcomes and uncertainty: per world-seed rows and per-seed min/median/max summaries are reported below from the run JSON; 3 worlds x 3 seeds x 2 stubs = 18 rows. All rows are deterministic, save/restore-preserving and brain-swap-preserving. Timings are short shared-host measurements, not citable; no `0.2` capability comparison is made. |
| 8 | Lifelong residents and cost: each row is one uninterrupted 32-tick life with no reset; mid-life save/restore restores identical state/action hashes; world, body, brain and evaluator snapshots are separate and versioned; the brain swap gives a fresh brain the same world/body state with zero counters. CPU/Wyse targets are not proven here. |
| 9 | Next experiment and decision changed by the result (fixed before running): if all S0 integrity checks pass and the I1e interface check permits a thin no-loss adapter, freeze the harness and allow S1/S2 candidate planning; if any integrity check fails, stop and fix the harness with no resident/M2 claim; if the adapter requires an architectural rewrite, do not fork or rebuild, record the negative adapter finding and present variants for the owner. A negative or inconclusive result is valid. |

## Contract and minimal world

- `lab/loop1_world.py`: deterministic 7x7 grid (border walls plus 3 seeded interior walls that
  keep start and both resources reachable), one resource cell per need, two needs
  (`NEED_MAX=64`, `INITIAL_NEEDS=(40,40)`, decay 1/tick, refill +16 capped at 64), finite stock
  (2) with recharge delay (8 ticks), hidden schedule periods (24-tick A|B|A mid-life blocks and
  optional periodic closures of length 4 in period 20). Actions are `move_N/E/S/W`, `stay` and
  `consume`; blocked/invalid actions are public no-ops. A need reaching 0 sets `done=True` and
  `alive=False` (fixed terminal rule). World seed derives from `("loop1-world", 1, split, index)`;
  world, body and evaluator RNG seeds derive from distinct `derive_seed` domains. Flags:
  `partial_view` (radius 2 patch vs full grid), `two_needs` (second need decays), `exploration`
  (resources outside initial radius-2 patch vs within distance 1), `delayed_consequence`
  (finite stock/recharge vs unbounded immediate refill), `availability_change` (periodic hidden
  closures), `midlife_change` (hidden A->B->A blocks). Map/start/walls/resource RNGs are
  independent of flags except `exploration` placement; snapshots carry explicit version.
- `Observation` is a frozen dataclass with exactly `version`, `sensor_patch` (fixed patch of
  cell codes `0 unknown, 1 free, 2 wall, 3 resource-A, 4 resource-B`; outside grid is unknown),
  `own_needs`, `last_outcome`, `done`. It contains no seed, split, index, position, map,
  schedule, phase/label, reward or oracle field.
- `lab/loop1_contract.py`: separate `World`, `Body`, `Brain` (counter contract and simple test
  stubs `RandomBrain`, `ReactiveBrain`; both memoryless, `updates=replays=predictions=0`),
  `Evaluator` (separate metrics/RNG, never passed to the brain) and `Runner`. `Runner.step`
  passes only `Observation` to `brain.act`, calls `brain.observe(obs, action, next_obs, outcome,
  done)` once per transition, records one evaluator transition and chains deterministic trace
  and action SHA-256 hashes. World/body/brain/evaluator each have their own snapshot and RNG.
  `swap_brain(state, factory)` restores the same world/body/evaluator snapshots with a fresh
  brain. `save_state`/`load_state` write versioned, checksummed JSON atomically with `.prev`
  fallback and refuse incompatible versions or checksums.
- `lab/loop1_s0.py`: `evaluate`/CLI harness runs `random` and `reactive` stubs, repeats each
  life for determinism, splits a mid-life state through JSON save/restore, and checks a fresh
  brain swap; it also performs the static I1e interface check described below. Split `test`
  is refused by `World`, `evaluate` and the CLI before writing output. `render_report` renders
  tables from the result JSON.

## I1e adapter mapping check and variants

The existing I1e default is `LatentModel` + `I0Agent` + `GapVoiAcquirer` + `LearnedVoiAgent`.
The interface probe (from the same run JSON) confirms:

| Component | Observed interface |
|---|---|
| `I0Agent.decide` | `(item, goal)` over 8-bit `Item` and 8 operations (`BITS=8`, `OPS=8`) |
| `LatentModel.observe` | `(item, op, result)` exact discrete 8-bit transition |
| `GapVoiAcquirer.choose` | `(state)` over 8-bit state/operations |
| `LearnedVoiAgent.act` | `(observation)` of the E5a VOI probe/cost schema |

A 2D resident observation has a 25-cell patch over 5 codes plus two need levels; the cheap
information lower bound is `25*log2(5) + 2*log2(65) = 70.1` bits, versus an 8-bit item (8 bits).
An injective mapping to the existing 8-bit `Item` is impossible; also the 2D action set has 6
spatial actions, goals are dynamic (need-dependent) rather than a given `goal` item, partial
observability requires spatial map/availability belief across time, and the acquirer/VOI
components assume 8-bit transition/probe schemas rather than local patches. Therefore a thin
no-loss adapter does not exist (`injective_8bit_mapping_possible=false`,
`thin_adapter_feasible=false`) and the algorithms were not forked or rewritten.

Variants with costs (for the owner; none implemented in S0):

1. **V1 lossy observation/action wrapper** around `I0Agent`/`LatentModel` that encodes only a
   small item proxy (e.g., current-cell code plus need bucket). ~150-250 LOC; cheapest, but
   discards patch/need/availability information, violating no-loss mapping; valid only as a
   marked ablation/control, not as the S2 candidate.
2. **V2 generalise the existing 8-bit runtime** (`skill_i0`, `skill_thinking`, `skill_latent_life`)
   to variable-size spatial state/actions. ~300-600+ LOC and shared-runtime edits/fork risk;
   breaks the "no parallel algorithm / no shared-runtime change without coordinator" rule;
   requires coordinator/owner approval and regression reruns.
3. **V3 reuse only memory/VOI primitives on an abstraction stream plus a new spatial
   controller/planner.** ~400+ LOC new mechanism; outside S0 and not justified without a
   registered hypothesis; risks duplicating planning algorithms.
4. **V4 defer the I1e candidate** (recommended by the S0 finding and `loop1-design.md` 4.1:
   defer instead of building a parallel mechanism). Cost now: zero code; S1 may calibrate the
   simple controls/ceiling on the frozen 2D harness after owner acceptance, and the candidate
   decision waits for the owner's choice among V1-V3. No capability or M2 claim is made.

## Recorded `val` integrity run

Command (manifest `docs/results/loop1-s0-manifest.txt`):

```sh
docker run --rm --network none -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/w:ro" -w /w \
  python:3.13.18-slim python -m lab.loop1_s0 --split val --worlds 3 --seeds 0,1,2 \
  --ticks 32 --commit unknown --dirty yes --image python:3.13.18-slim --out /tmp/loop1-s0-val.json
```

The run was executed in the `python:3.13.18-slim` gate container by
`lab/tests/test_loop1_s0.py` (the gate mount `/w` is read-only, so JSON stays in the container
and is not committed); the tables below were rendered from that result by
`lab.loop1_s0.render_report` (no manual numbers). Commit is recorded as `unknown` because the
worktree is uncommitted (`dirty: yes`); commit/dirty metadata is in the JSON manifest. Shared
container timings and process RSS are not citable; `state_bytes` is deterministic snapshot JSON
size.

Integrity checks from JSON: `rows=18`, `deterministic_rows=18`, `save_restore_rows=18`,
`brain_swap_rows=18`, `all_integrity_rows=true`, `test_refusal_api=true`. Process-wide
`peak_rss_kib=109812` (the test process, not per-resident memory). Adapter check:
`existing_item_bits=8`, `existing_ops=8`, `loop1_actions=6`, `loop1_patch_cells=25`,
`loop1_observation_info_bits_lower_bound=70.1`, `injective_8bit_mapping_possible=false`,
`thin_adapter_feasible=false`.

First 12 hex digits of `trace_sha256` are listed for row identity; full hashes and separate
component hashes are in the run JSON.

| world | seed | brain | steps | alive | det | save | swap | own_exp | delivered | upd | rep | pred | dec | cpu_us/tick | state_bytes | trace12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 95.350 | 27965 | 60f3dfa4ac50 |
| 0 | 0 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 100.700 | 27947 | 0781df7fec8c |
| 0 | 1 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 97.927 | 27948 | 9adf4fa67047 |
| 0 | 1 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 100.839 | 27959 | 0781df7fec8c |
| 0 | 2 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 99.747 | 27954 | bc0859c50527 |
| 0 | 2 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 100.897 | 27959 | 0781df7fec8c |
| 1 | 0 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 94.574 | 27944 | 224442fdc6a9 |
| 1 | 0 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 92.003 | 27926 | 754b01614472 |
| 1 | 1 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 99.709 | 27927 | 07f6ff547055 |
| 1 | 1 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 92.761 | 27938 | 754b01614472 |
| 1 | 2 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 97.185 | 27931 | bd166340da90 |
| 1 | 2 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 92.577 | 27938 | 754b01614472 |
| 2 | 0 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 97.186 | 28011 | 9de227c3c6b3 |
| 2 | 0 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 87.831 | 27992 | b80a8ed848fb |
| 2 | 1 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 92.890 | 27994 | 1440b5dbd404 |
| 2 | 1 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 87.419 | 28004 | b80a8ed848fb |
| 2 | 2 | random | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 98.314 | 27999 | a86641d13d50 |
| 2 | 2 | reactive | 32 | 1 | 1 | 1 | 1 | 32 | 32 | 0 | 0 | 0 | 32 | 87.493 | 28004 | b80a8ed848fb |

Per-seed summary (medians across worlds and min/max ranges; own/upd/rep totals are sums over
the three worlds for that seed and stub):

| seed | brain | runs | steps_med | own_exp_total | updates_total | replays_total | cpu_us/tick min/med/max | state_bytes min/med/max |
|---|---|---|---|---|---|---|---|---|
| 0 | random | 3 | 32 | 96 | 0 | 0 | 94.574 / 95.350 / 97.186 | 27944 / 27965 / 28011 |
| 0 | reactive | 3 | 32 | 96 | 0 | 0 | 87.831 / 92.003 / 100.700 | 27926 / 27947 / 27992 |
| 1 | random | 3 | 32 | 96 | 0 | 0 | 92.890 / 97.927 / 99.709 | 27927 / 27948 / 27994 |
| 1 | reactive | 3 | 32 | 96 | 0 | 0 | 87.419 / 92.761 / 100.839 | 27938 / 27959 / 28004 |
| 2 | random | 3 | 32 | 96 | 0 | 0 | 97.185 / 98.314 / 99.747 | 27931 / 27954 / 27999 |
| 2 | reactive | 3 | 32 | 96 | 0 | 0 | 87.493 / 92.577 / 100.897 | 27938 / 27959 / 28004 |

Integrity tests (`lab/tests/test_loop1_s0.py`) additionally cover the observation whitelist and
brain-receives-only-observation spy, hidden-truth-outside-patch equality, blocked/stay/consume
and terminal need failure, each independent toggle, deterministic seed/trace hashes, RNG
isolation for world/body/brain/evaluator, save/restore with version refusal, brain swap with
same future action transitions, and `test` refusal by API and CLI. No test, threshold, existing
result or manifest was modified.

## Research validity (after)

| # | Check against this run |
|---|---|
| 0 | The run gives a positive S0 harness check (18/18 deterministic, save/restore and brain-swap rows; whitelist, RNG isolation and action-effect tests pass) and a concrete negative adapter check (no thin no-loss 8-bit mapping). That is enough to stop before claiming any capability and to avoid building a fork. |
| 1 | Claims are limited to S0 contract integrity on `val` with two stub brains and the static interface mismatch; no ability, architecture, world or M2 claim is made and none is supported. |
| 2 | Leakage checks pass: exact observation whitelist, same public behaviour under hidden wall/stock/schedule changes outside the patch, spy brain only sees `Observation`, evaluator separated, no oracle in the stubs, `test` refused API+CLI. |
| 3 | Only S0 control fixtures were used (deterministic repeat, save/restore, brain swap, same-action world transitions, random/reactive stubs). Strong capability controls remain required in S1 and are not replaced by this run. |
| 4 | No capability threshold or floor/ceiling conclusion is drawn; each flag was checked individually and the six independent toggles are available for S1 one-factor calibration. |
| 5 | Same seed/world/action/budget comparisons; `own_exp`, `delivered_exp`, `updates`, `replays`, `predictions`, `decisions`, CPU and state bytes are separate fields in rows/summary. Shared-host CPU/RSS are marked not citable. |
| 6 | Generalization is only over three `val` world indices and three brain seeds; no `test` run and no cross-family claim. |
| 7 | Per-world-seed rows and per-seed min/median/max summaries are reported; all deterministic checks are true; no `< 0.2` comparison is treated as evidence because no capability contrast exists. |
| 8 | One 32-tick uninterrupted life per row with mid-life save/restore and state/action hash match; separate versioned world/body/brain/evaluator snapshots; state ~27.9 KB per resident snapshot; no lifelong or Wyse cost claim (and no Wyse proof). |
| 9 | S0 positive, so the harness may be frozen; adapter negative -> do not fork/rebuild; defer the I1e candidate and bring V1-V4 costs to the owner. Next smallest test: owner decision on V4/S1 control calibration (random/reactive/wall-follower/explicit-map/tabular-Q/marked ceiling, one-factor toggles on `val`/`train` only); no candidate comparison or M2 claim until that decision. |

## After review r2 (earlier numbers above are historical)

Review #201 found two S0 harness issues and the fixes are minimal in `lab/loop1_world.py` and
its tests:

- `partial_view=False` now returns the **whole 7x7 map** (49 row-major cell codes) in
  `sensor_patch` for every body position, including edges and corners; it no longer shifts a
  centred 7x7 window and loses cells at borders. The observation whitelist
  (`version`, `sensor_patch`, `own_needs`, `last_outcome`, `done`) is unchanged and no hidden
  truth field was added. `partial_view=True` keeps the centred radius-2 patch (25 cells) with
  out-of-grid cells `UNKNOWN`.
- `exploration=True` is now feasible for every allowed start: allowed starts are the interior
  cells with at least two interior cells outside the radius-2 patch (24 cells; only the centre
  `(3,3)` is excluded by a documented deterministic rule, and any explicit excluded start raises
  `ValueError`). Walls are chosen deterministically from interior cells at Chebyshev distance
  > 1 from the start, keeping a connected layout independent of all flags and resources; 3
  walls never consume the >=2 available far cells. Resources are then sampled without a silent
  fallback: `exploration=True` requires both resource cells at Chebyshev distance > 2 from the
  start; `exploration=False` requires both within distance 1; infeasibility raises `ValueError`.
  For a fixed `(split, index, start)` the seed, start, walls, stocks, timers and schedule
  offsets are identical across toggle variants (only `partial_view` changes observation
  radius/mode, `exploration` changes resource visibility placement, and the other flags change
  their named dynamics).
- Tests now enumerate all 24 allowed starts, edge/corner/full-vs-partial visibility at every
  allowed start and all positions, 300 seeded starts (no centre start, no fallback, all allowed
  starts reached), explicit `ValueError` for excluded starts, and snapshot comparability of
  geometry/base state across toggle variants.

Refreshed `val` harness S0 run (same command/settings, executed in the
`python:3.13.18-slim` gate container by `lab/tests/test_loop1_s0.py`, rendered from JSON by
`lab.loop1_s0.render_report`; JSON not committed): `rows=18`, `deterministic_rows=18`,
`save_restore_rows=18`, `brain_swap_rows=18`, `all_integrity_rows=true`,
`test_refusal_api=true`; process-wide `peak_rss_kib=110512`. Per-row trace hashes changed
because the world geometry/observation contract changed; the new JSON-derived rows
(`world, seed, brain, steps, det, save, swap, cpu_us/tick, state_bytes, trace12`) are:

| world | seed | brain | steps | det | save | swap | cpu_us/tick | state_bytes | trace12 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | random | 32 | 1 | 1 | 1 | 105.113 | 27965 | 4c618efd1f9d |
| 0 | 0 | reactive | 32 | 1 | 1 | 1 | 98.687 | 27947 | 09cbf25625da |
| 0 | 1 | random | 32 | 1 | 1 | 1 | 103.583 | 27948 | 58da749d540a |
| 0 | 1 | reactive | 32 | 1 | 1 | 1 | 99.185 | 27959 | 09cbf25625da |
| 0 | 2 | random | 32 | 1 | 1 | 1 | 101.502 | 27954 | 8b54e69643d8 |
| 0 | 2 | reactive | 32 | 1 | 1 | 1 | 99.374 | 27959 | 09cbf25625da |
| 1 | 0 | random | 32 | 1 | 1 | 1 | 101.653 | 27944 | 810640faede6 |
| 1 | 0 | reactive | 32 | 1 | 1 | 1 | 92.613 | 27926 | 8777a4055032 |
| 1 | 1 | random | 32 | 1 | 1 | 1 | 103.709 | 27927 | de78da828e39 |
| 1 | 1 | reactive | 32 | 1 | 1 | 1 | 93.991 | 27938 | 8777a4055032 |
| 1 | 2 | random | 32 | 1 | 1 | 1 | 102.378 | 27931 | 8dc406abd10b |
| 1 | 2 | reactive | 32 | 1 | 1 | 1 | 92.358 | 27938 | 8777a4055032 |
| 2 | 0 | random | 32 | 1 | 1 | 1 | 103.914 | 28012 | 5ce80cb99447 |
| 2 | 0 | reactive | 32 | 1 | 1 | 1 | 95.209 | 27992 | 5a2a61bd08bc |
| 2 | 1 | random | 32 | 1 | 1 | 1 | 98.539 | 27994 | f73e0cddc125 |
| 2 | 1 | reactive | 32 | 1 | 1 | 1 | 92.274 | 28004 | 5a2a61bd08bc |
| 2 | 2 | random | 32 | 1 | 1 | 1 | 99.981 | 27998 | 2b244df61cdf |
| 2 | 2 | reactive | 32 | 1 | 1 | 1 | 92.220 | 28004 | 5a2a61bd08bc |

All rows still have `own_exp=32`, `delivered_exp=32`, `updates=0`, `replays=0`,
`predictions=0`, `decisions=32`, `alive=1`, `steps=32`. Shared-host CPU/RSS remain not
citable; no capability or S1-S4 claim is added. Earlier numbers above remain historical.

## Research validity (after review)

| # | Check against the review fixes |
|---|---|
| 0 | The fixes remove two integrity loopholes in S0: full-view controls now really observe the whole map at any position, and exploration is feasible for every allowed start without a silent fallback. Value is confined to harness validity before S1. |
| 1 | Claims remain limited to the `val` S0 contract with stub brains and the static I1e adapter finding; no capability/architecture/M2 claim is made. |
| 2 | Whitelist unchanged; full view exposes only public cell codes, no position/truth fields; hidden-truth and spy-brain tests still pass; explicit `ValueError` replaces the silent fallback. |
| 3 | S0 control fixtures only (deterministic repeat, save/restore, brain swap, geometry comparability); strong S1 controls remain deferred. |
| 4 | No difficulty score or floor/ceiling conclusion; flag isolation is checked through geometry comparability and one-factor toggles. |
| 5 | Same seed/start/actions/budget comparisons; separate counters/CPU/state bytes and per-world-seed rows; shared-host timings marked non-citable. |
| 6 | Only `val` worlds/seeds and explicit start positions are used; `test` remains refused by API and CLI. |
| 7 | Refreshed 18-row JSON run and old historical numbers are separate; all deterministic/save/swap checks true; no `< 0.2` capability inference. |
| 8 | Full-view change affects observation only for the control toggle; partial-view default and all existing `test`/SAVE-1 suites are unchanged; no Wyse/cost claim. |
| 9 | Next smallest test remains owner decision on S1 controls/V4; the S0 harness is now valid for full-view and exploration diagnostics, with no candidate or M2 claim. |
