# Selective consolidation pilot on `val` (not citable)

`val` pilot, not citable; no experiment is registered. Raw JSON stays in the git-ignored
`lab/runs/consolidation/`; the command and fixed settings are in the
[manifest](../results/skill/consolidation-val-manifest.txt). This is a small pilot on the W3
retention setup (`lab/skill_retention.py`), not a framework or a matrix.

## Design

The S0 `ModelAgent` lives `SOURCE=128` A practice pairs, then one W3 situation is applied:
`experiences` (32 unrelated B pairs from `practice(index+1080)`) or `interference` (32 same-A-pair
observations under changed rules, `target_world(index, 8)`). A bounded FIFO observed archive
(`CAPACITY=96`, entries tagged `source`/`later`) stores only actually observed `(item, op,
result)` facts plus the prediction error/uncertainty (`surprise`, `None` = `BITS+1`) computed
before observing that fact. The total lived stream is 160 entries, so capacity 96 is binding and
evicts old source facts. Replay selects archived observed facts only; no hypothetical or synthetic
samples are generated, so there is no hidden world state and no confusion with lived facts.
`lived`, `replays` and `updates` are counted apart, and replay is always reported separately from
new experience.

All equal-budget strategies replay `BUDGET=32` archived observations after the situation:
- `uniform` — the existing W3 current-solution control: source-origin (`a_obs`) entries only,
  sampled with the same `w3-replay` seed and `rng.sample` order (limited to surviving source entries
  under archive capacity);
- `newest` — the most recently archived observations;
- `error` — highest encoding-time surprise stored on the archive entry (prediction error before
  observing it, with `predict is None` uncertainty ranked above a wrong prediction), not an exact
  lookup of the already stored fact;
- `utility` — weak baseline proxy: observed changed-bit magnitude with a newest tie-break, no
  task/reward information; in this world a rule flips at most one bit so the score is binary and
  ties go to newer observations (not a distinct graded utility).
Controls: `none` — no replay (simple control); `ceiling` — marked ceiling replaying every
surviving archived `source` observation (not equal-budget; excluded from the equal-budget
comparison). The agent is observation-only; no oracle is inside the agent and the ceiling is only
a marked control.

Measures: old-task retention frozen before `old_before`, after the situation and before replay
`old_post_situation`, and after replay `old_after` (frozen copies, never observing); `loss =
old_before - old_post_situation` (situation-induced), `recovery = old_after - old_post_situation`
(restoration by replay), `net_loss = old_before - old_after`; interference (the interference
situation), B new-task rates with the W3 scratch guard (`scratch < 0.8` means failure to learn is
inconclusive), archive capacity/stored/dropped/bytes and agent state bytes, plus
lived/replays/updates and learn, encode/surprise, select, act and eval CPU separately. Seeds are 0-2,
worlds 0-4, 2 tasks depth 4; rows are per world/seed.
Only `val` is allowed; `test` (and other splits) are refused in the API and CLI. Differences below 0.2 are
inconclusive; A retention before is expected at the ceiling, so replay gains cannot exceed it.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: whether choosing which observed experiences to replay beats uniform replay on W3 retention at equal replay budget; one small `val` pilot, not a mechanism or architecture decision. |
| 1 | Claim: only these toy `ModelAgent`/S0 worlds and two W3 situations; would not show general intelligence, lifelong residents, a framework or `test` performance. |
| 2 | Shortcuts/leakage: agents see only observations/rewards; replay uses only stored observed facts (no hypothetical samples, no hidden state); rules/levels remain hidden; frozen checks copy agents and never observe. |
| 3 | Controls: `none` (no replay), `uniform` (existing W3 source-only random replay), `newest`, and `error`/`utility` selective arms at equal budget; marked `ceiling` (full surviving source replay, not equal-budget) shows the upper retention bound. `utility` is labelled a weak binary change-magnitude baseline. |
| 4 | Difficulty: A before is at ceiling (cannot improve above 1.0); retention loss after `experiences`/`interference` gives the discriminating range. B tasks keep the W3 scratch `< 0.8` inconclusive guard; no saturated claim is made. |
| 5 | Fair comparison: identical worlds, seeds, source, situations, archive capacity, tasks and equal replay budget among strategies; only replay selection differs. Lived experiences, replays, updates, CPU, memory and archive counters are separate; `ceiling` is labelled non-equal-budget. |
| 6 | Generalization: held-out `val` worlds/tasks outside practice, plus two W3 transfer situations; no new task family and no `test` split. |
| 7 | Outcomes: per-world/per-seed rows plus summary `per_seed`, ranges, loss fractions, failures/inconclusive counts and CPU/memory; no tuning and no single-row claims. |
| 8 | Lifelong/cost: no lifelong residents; capacity 96 < 160 lived entries forces archive eviction and measures capacity/stored/dropped, state/archive bytes, replay/update counts and per-decision/encoding/selection/eval CPU separately. Hypothetical replays are not used; observed facts are distinguishable by archive origin and counters. |
| 9 | Next: if selective arms beat uniform by >= 0.2 on this `val` range, repeat a pre-registered larger-world check; if not, keep `uniform`/`none` and test a real decay/time process before another consolidation pilot. |

## Results on `val`

Run 2026-12-15 on r3 HEAD, commit `local` (not published), `dirty: yes`, image `python:3.13.18-slim`
(Python 3.13.18); 5 worlds x 3 seeds = 15 runs per cell, 2 tasks depth 4, 180 rows total. Raw JSON
stays in git-ignored `lab/runs/consolidation/val.json`; values below are from that JSON, CPU in
microseconds (timings are not a citable benchmark). Peak RSS 26,388 KiB. All cells have
`old_before` median 1.0, `lived` median 160, `new_rate_pre`/`new_rate_post` median 0.0, scratch
median 0.5 [0, 1.0], archive capacity 96, stored 96, dropped 64; `failure/inconclusive` counts
6/9 (`experiences`) and 4/11 (`interference`) because scratch < 0.8 keeps the rest inconclusive.

### `experiences` (32 unrelated B pairs), 15 runs/cell

| strategy | replays req/actual | old_after med [min,max] | loss med (rows/15) | recovery med | net_loss med | updates | learn / encode / select CPU |
|---|---|---|---|---|---|---|---|
| none | 0/0 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 160 | 855.5 / 78716.1 / 18.9 |
| uniform | 32/32 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 192 | 996.8 / 78122.5 / 40.7 |
| newest | 32/32 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 192 | 1008.4 / 78194.5 / 14.7 |
| error | 32/32 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 192 | 1004.5 / 78332.0 / 74.6 |
| utility | 32/32 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 192 | 1005.0 / 78635.2 / 183.4 |
| ceiling | 128/64 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 224 | 1140.8 / 78745.0 / 19.1 |

`old_post_situation` median is 0.50 in every row. State bytes median 14,985 (ceiling 14,972),
archive bytes 5,445. `loss_shown` is true in all six cells; none recovers (`recovery` 0.0).
Median act/eval CPU: none 85,570/187,974; equal-budget arms 147,828-149,638 / 278,541-280,981;
ceiling 147,920/279,514.

### `interference` (32 same-A-pair observations under changed rules), 15 runs/cell

| strategy | replays req/actual | old_after med [min,max] | loss med (rows/15) | recovery med | net_loss med | updates | learn / encode / select CPU |
|---|---|---|---|---|---|---|---|
| none | 0/0 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 160 | 819.7 / 43641.2 / 17.7 |
| uniform | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 192 | 963.9 / 43690.7 / 39.6 |
| newest | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 192 | 965.2 / 43630.3 / 14.8 |
| error | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 192 | 961.6 / 43732.9 / 73.3 |
| utility | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 192 | 965.0 / 43669.5 / 182.3 |
| ceiling | 128/64 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 224 | 1100.1 / 43564.5 / 18.2 |

`old_post_situation` median is 0.00 in every row. State bytes median 11,939, archive bytes 5,427.
`loss_shown` is true in all six cells; none recovers (`recovery` 0.0). Median act/eval CPU: none
137,905/223,625; equal-budget arms 154,915-156,029 / 261,187-261,933; ceiling 155,534/261,757.

Per-seed medians (seeds 0/1/2) for every strategy and situation are identical: `experiences`
old_after 0.5/0.5/0.5, loss 0.5/0.5/0.5, recovery 0/0/0; `interference` old_after 0/0/0, loss
1.0/1.0/1.0, recovery 0/0/0. Per-seed encode CPU medians range 77,804.8-81,641.6 us
(`experiences`) and 43,464.5-43,971.2 us (`interference`); exact per-seed values are in the JSON.

## Research validity (after)

| # | Answer |
|---|---|
| 0-1 | On `val`, both situations caused retention loss (median 0.50/1.00) while every replay arm, including the 64-replay ceiling, left `old_after` medians and `recovery` 0.0 unchanged. No selective arm beats `uniform` by >=0.2 (difference 0, below threshold): the pilot is inconclusive on selective superiority and shows no recovery, not that selection fails generally. |
| 2-3 | Observed-only archive, hypothetical samples 0, no hidden state; strong controls `none`, W3 source-only `uniform`, `newest`, `error`, weak `utility` and marked non-equal-budget `ceiling`; scratch guard and no oracle inside the agent. |
| 4-5 | A before is at the 1.0 ceiling and B is at/near floor: scratch median 0.5 < 0.8, so most B failures are marked inconclusive (6/9 and 4/11 counts only where scratch reaches 0.8). Equal-budget arms all replay 32; capacity 96 is binding (64 dropped), but it evicted the first 32 source pairs that interference overwrites, so no arm could replay the conflict facts; recovery is structurally untested, not negative evidence on selection. |
| 6-7 | Only `val`, held-out worlds/tasks outside practice, two W3 situations; per-seed medians identical in every arm, min/max ranges and inconclusive/failure rows kept, no `test`; CPU/archive/state counters reported separately. |
| 8-9 | No lifelong residents; peak RSS 26,388 KiB, state ~12-15 kB, archive 96 entries (~5.4 kB), encode ~44-79 ms vs learn ~0.8-1.1 ms per run (not a citable timing). Smallest next discriminating test: same `val` pilot with capacity >= 160 (or preserve source facts) so the overwritten pairs survive in the archive, then compare selective arms with `uniform` at equal budget and the same 0.2 threshold; if recovery is still flat, test a larger interference range or a real decay/time process. |

## p23b repeat on `val`: capacity 160/256, shared pool, needed facts and replay order (not citable)

New unregistered `val` repeat of the p23 pilot; raw JSON stays in the git-ignored
`lab/runs/consolidation2/val.json` with its own command and settings in
[consolidation2-val-manifest.txt](../results/skill/consolidation2-val-manifest.txt). Existing p23
settings, results and thresholds are unchanged; only `val` is allowed and `test` stays refused.

### Design additions

- Capacities `160` and `256` (total lived stream is `128 + 32 = 160`, so both retain every source
  and later fact; `160` is the exact-fit saturation point and `256` checks no hidden capacity cost).
- One lived source+later experience pool is generated once per world/seed/situation from observed
  `(item, op, result)` facts (surprise computed from prediction error before observation). Every
  capacity, strategy and replay order copies that same pre-replay agent and rebuilds its archive
  from that same pool; strategies only choose which archived entries to replay. No hypothetical
  sample, hidden rule or per-strategy experience stream is generated.
- Per run, `needed_facts` counts source facts contradicted by a later observation of the same
  `(item, op)` (different result); `needed_facts_available` counts those still present as
  `source` entries in the archive at replay time, `needed_facts_removed` is the difference and
  `needed_facts_intact` is `removed == 0`; `needed_facts_replayed` counts how many were actually
  replayed by the arm. `source_facts`/`source_facts_surviving`/`source_facts_removed` are also
  reported. Any run with `needed_facts_removed > 0` is marked not intact and excluded from the
  comparison, with the count reported explicitly.
- Replay order axis `fixed` (selected in archive/chronological order, legacy behaviour),
  `shuffled` (same selected entries in a seeded random order) and `reversed` (same selected entries
  backwards). Selection is identical across orders; only replay order changes. Equal-budget arms
  (`uniform`, `newest`, `error`, `utility`) run all three orders; `none` has no replay and marked
  non-equal-budget `ceiling` stay at `fixed` as controls.
- Shared baseline checks (`before`, `old_post_situation`, `new_rate_pre`) are computed once per
  pool from the same pre-replay state; each arm reports its own post-replay checks, selection,
  replay count and state, with shared pool encode CPU and shared baseline act/eval CPU included in
  its row so per-run CPU is reported separately from lived/replay/update counts and memory.

### Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: does keeping all source facts (capacity >= 160) reveal any recovery or selective gain over `uniform` at equal replay budget that capacity 96 hid, and are replay results sensitive to replay order? Worth one small `val` repeat because the old run could not replay the overwritten source facts. |
| 1 | Claim: only this toy `ModelAgent`/S0 retention setup and two W3 situations; would not show general intelligence, lifelong residents, a framework or `test` performance. |
| 2 | Shortcuts/leakage: agents see observations only, no oracle inside the agent; replay only stored observed facts from the shared pool, no hypothetical samples or hidden rules; frozen copies never observe; `ceiling` is a marked non-equal-budget upper control, not a resident. |
| 3 | Controls: `none` (no replay), `uniform` (existing W3 source-only random replay, same `w3-replay` seed), `newest`, `error` (encoding-time surprise), weak binary `utility`, and marked `ceiling` (all surviving source, not equal-budget, fixed order). Order controls `fixed`/`shuffled`/`reversed` apply to every equal-budget arm. |
| 4 | Difficulty: A before is at the 1.0 ceiling; retention loss under `experiences`/`interference` is the discriminating range; B keeps the W3 scratch `< 0.8` inconclusive guard; no claim from a saturated cell. |
| 5 | Fair comparison: identical worlds, seeds, source, situation stream, archive capacity per arm, tasks and equal replay budget among strategies; same shared lived pool; only selection/order differs. Lived experiences, replays, updates, CPU, memory, archive counters and needed-fact survival are separate. |
| 6 | Generalization: held-out `val` worlds/tasks outside practice and the two existing W3 situations; no new task family and no `test` split. |
| 7 | Outcomes: per-world/per-seed rows, per-seed summary, ranges, loss fractions, failures/inconclusive counts, needed-fact counts and replay-order comparisons; no single-row claims and differences < 0.2 inconclusive. |
| 8 | Lifelong/cost: no lifelong residents; capacities 160/256 test exact and surplus archive retention; archive capacity/stored/dropped/bytes, state bytes, lived/replays/updates and encode/select/act/eval CPU are reported separately (timings not citable). |
| 9 | Next: if recovery or a selective gain >= 0.2 appears at capacity >= 160, repeat on a pre-registered larger-world check; if all arms remain tied/recovery flat, stop adding archive capacity and test a larger interference range or a real decay/time process before another consolidation pilot. |

### Results on `val`

Run 2026-12-15 with the new command in
[consolidation2-val-manifest.txt](../results/skill/consolidation2-val-manifest.txt); code manifest
records commit `local` (not published), `dirty: yes`, image `python:3.13.18-slim` (Python 3.13.18).
5 worlds x 3 seeds = 15 runs per cell, 2 tasks depth 4, capacities 160 and 256, 840 rows and 56
summary cells total. Raw JSON stays in git-ignored `lab/runs/consolidation2/val.json`; values below
are from that run (peak RSS 95,968 KiB was measured inside the shared unittest process, not a
standalone run, so it is inflated and not comparable to the old pilot; CPU in microseconds,
timings not citable). Across every cell: `old_before` median 1.0, `lived` median 160,
`new_rate_pre`/`new_rate_post` median 0.0, scratch median 0.5 [0, 1.0],
`failure/inconclusive` counts 6/9 (`experiences`) and 4/11 (`interference`), archive stored 160,
dropped 0, source facts 128, source facts removed 0.

Needed facts: per run `needed_facts` (source facts contradicted by a later observation of the
same `(item, op)`) is 0-2 (median 1) for `experiences` and 22-26 (median 22) for `interference`;
`needed_facts_removed` is 0 in all 840 rows, `needed_facts_intact` and `comparison_valid` are
true in all 15/15 runs per cell at both capacities. `needed_facts_replayed` median is
`uniform` 7 (range 1-9), `error` 6 (range 5-7), `newest`/`utility` 0, `ceiling` 22 (range 22-26,
all needed facts); `experiences` `uniform` 0 (range 0-1), `ceiling` 1, others 0. Capacity 160 and
256 give identical outcome medians/ranges, needed counts, archive and state bytes; only CPU
medians differ slightly, so 160 is the saturation point in this stream size.

### `experiences` (32 unrelated B pairs), 15 runs/cell, capacity 160 and 256 identical

All three replay orders give the same outcome values below for equal-budget arms (only select CPU
differs); `none` and `ceiling` are fixed-order controls.

| strategy (orders) | replays req/actual | old_after med [min,max] | loss med (rows/15) | recovery med | net_loss med | needed replayed | updates | state bytes |
|---|---|---|---|---|---|---|---|---|
| none (fixed) | 0/0 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 0 | 160 | 14,997 |
| uniform (fixed/shuffled/reversed) | 32/32 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 0 | 192 | 14,997 |
| newest (fixed/shuffled/reversed) | 32/32 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 0 | 192 | 14,997 |
| error (fixed/shuffled/reversed) | 32/32 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 0 | 192 | 14,997 |
| utility (fixed/shuffled/reversed) | 32/32 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 0 | 192 | 14,997 |
| ceiling (fixed) | 128/128 | 0.50 [0.00,0.50] | 0.50 (15/15) | 0.00 | 0.50 | 1 | 288 | 14,981 |

`old_post_situation` median 0.50 in every row; archive bytes 9,212; `loss_shown` true in every
cell; no arm recovers (`recovery` 0.0). CPU medians (learn / encode / select / act / eval):
capacity 160: `none` 2,118.9 / 149,230.7 / 79.1 / 190,831.4 / 377,547.8; equal-budget arms
2,443.8-2,485.1 / 149,230.7 / 36.6-597.0 / 265,459.2-305,017.9 / 480,030.8-594,444.9;
`ceiling` 3,391.8 / 149,230.7 / 45.7 / 261,035.6 / 479,988.3. Capacity 256: `none` select 73.1,
act 180,679.7, eval 372,439.5; equal-budget learn 2,445.1-2,468.5, select 35.2-602.2, act
272,421.6-294,046.5, eval 478,810.3-555,469.4; `ceiling` act 314,486.2, eval 578,094.1.

### `interference` (32 same-A-pair observations under changed rules), 15 runs/cell

Capacity 160 and 256 have identical outcome rows below; CPU differences are listed separately.

| strategy/order | replays req/actual | old_after med [min,max] | loss med (rows/15) | recovery med | net_loss med | needed replayed | updates | state bytes |
|---|---|---|---|---|---|---|---|---|
| none/fixed | 0/0 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 0 | 160 | 11,951 |
| uniform/fixed | 32/32 | 0.50 [0.00,0.50] | 1.00 (12/15) | 0.00 | 0.50 | 7 | 192 | 11,967 |
| uniform/shuffled | 32/32 | 0.50 [0.00,0.50] | 1.00 (12/15) | 0.00 | 0.50 | 7 | 192 | 11,967 |
| uniform/reversed | 32/32 | 0.50 [0.00,0.50] | 1.00 (12/15) | 0.00 | 0.50 | 7 | 192 | 11,967 |
| newest/fixed | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 0 | 192 | 11,951 |
| newest/shuffled | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 0 | 192 | 11,951 |
| newest/reversed | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 0 | 192 | 11,951 |
| error/fixed | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 6 | 192 | 11,951 |
| error/shuffled | 32/32 | 0.50 [0.00,1.00] | 1.00 (12/15) | 0.00 | 0.50 | 6 | 192 | 11,968 |
| error/reversed | 32/32 | 0.50 [0.00,1.00] | 1.00 (12/15) | 0.00 | 0.50 | 6 | 192 | 11,977 |
| utility/fixed | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 0 | 192 | 11,951 |
| utility/shuffled | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 0 | 192 | 11,951 |
| utility/reversed | 32/32 | 0.00 [0.00,1.00] | 1.00 (12/15) | 0.00 | 1.00 | 0 | 192 | 11,951 |
| ceiling/fixed | 128/128 | 1.00 [1.00,1.00] | 1.00 (12/15) | 1.00 | 0.00 | 22 | 288 | 11,942 |

`old_post_situation` median 0.00 in every row; archive bytes 8,642; `loss_shown` true in every
cell. Order sensitivity: `uniform`, `newest` and `utility` have identical outcomes across
`fixed`/`shuffled`/`reversed`; `error` changes from `old_after` median 0.00 (fixed) to 0.50
(shuffled and reversed), `net_loss` 1.00 to 0.50, while `recovery` stays 0.00 and `replayed`/new
task rates stay unchanged. Per-seed, that `error` order effect is seed 0 at 0.00 and seeds 1/2 at
0.50 (fixed 0.00 for all three seeds). CPU medians (learn / encode / select / act / eval):
capacity 160: `none` 2,027.0 / 86,536.4 / 72.8 / 171,794.6 / 331,641.9; equal-budget arms
2,384.6-2,392.6 / 86,536.4 / 36.2-599.9 / 299,170.0-338,918.2 / 475,378.2-537,857.3; `ceiling`
3,425.4 / 86,536.4 / 47.5 / 268,623.9 / 422,044.3. Capacity 256: `none` select 68.3, act
171,467.2, eval 334,862.7; equal-budget learn 2,378.7-2,389.2, select 36.7-596.2, act
278,249.8-329,623.7, eval 400,136.3-534,434.1; `ceiling` act 262,829.1, eval 421,292.5.

Per-seed medians (seeds 0/1/2) at both capacities: `experiences` old_after 0.5/0.5/0.5, loss
0.5/0.5/0.5, recovery 0/0/0 for every arm/order; encode CPU 141,807.5/159,585.5/143,775.0 us.
`interference`: `none`/`newest`/`utility` old_after 0/0/0, loss 1/1/1, recovery 0/0/0;
`uniform` old_after 0.5/0.5/0.5, loss 1/1/1, recovery 0/0/0, needed replayed 6/7/8;
`error/fixed` old_after 0/0/0; `error/shuffled` and `error/reversed` old_after 0/0.5/0.5;
`ceiling` old_after 1/1/1, loss 1/1/1, recovery 1/1/1, needed replayed 22/22/22; encode CPU
87,159.2/80,330.3/86,536.4 us. All needed-fact removal values are 0 per seed; exact per-seed
values are in the JSON.

### Research validity (after)

| # | Answer |
|---|---|
| 0-1 | On `val`, capacity >= 160 removed the previous archive eviction: all 128 source facts and all needed facts survived (removed 0 in every one of 840 rows). With intact facts, `interference` `uniform` shifts `old_after` median 0.00->0.50 and `net_loss` 1.00->0.50 vs `none`; no equal-budget selective arm beats `uniform` by >= 0.2 (`error/shuffled` and `error/reversed` tie at 0.50, difference 0 inconclusive; `newest`/`utility`/`error/fixed` stay 0.00). `ceiling` restores `old_after` 1.00 (recovery 1.00) but replays 128 vs 32 and is a marked non-equal-budget upper bound. This supports only the toy `val` retention setup, not general consolidation or architectures. |
| 2-3 | Observed-only shared pool, hypothetical samples 0, no hidden state or oracle in the agent; controls `none`, W3 `uniform`, `newest`, `error`, weak `utility`, fixed-order marked `ceiling`, and `fixed`/`shuffled`/`reversed` order on equal-budget arms; scratch guard and needed-fact integrity verified per run. |
| 4-5 | A before is at the 1.0 ceiling and B near floor (scratch median 0.5, failure/inconclusive 6/9 and 4/11); capacities 160 and 256 give identical outcomes so capacity is saturated at 160 in this world. Equal-budget arms replay 32 from the same world/seed/situation pool; `ceiling` is labelled non-equal-budget. Needed facts are contradicted exact `(item, op)` source facts (22-26 interference, 0-2 experiences); facts outside that definition are not claimed. |
| 6-7 | Only `val`, held-out worlds/tasks, two W3 situations; per-seed values kept and the `error` order effect is seed-dependent (seed 0 flat, seeds 1/2 change); all min/max ranges, failure/inconclusive counts and ties <0.2 remain visible; no `test`. |
| 8-9 | No lifelong residents; archive bytes 9,212/8,642, state bytes 11.9-15.0 kB, encode ~86-149 ms per shared pool, learn ~2.0-3.4 ms, select ~36-602 us, act ~0.17-0.34 s and eval ~0.33-0.59 s per row in a shared-process measurement (not citable); peak RSS 95,968 KiB in the unittest process is inflated. Next smallest discriminating test: keep capacity >= 160 and test a selective arm that deterministically replays needed facts at equal budget, or raise interference range / add real decay over time; capacity >= 256 adds nothing in this stream size. |
