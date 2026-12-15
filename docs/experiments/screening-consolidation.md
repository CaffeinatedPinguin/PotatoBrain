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
