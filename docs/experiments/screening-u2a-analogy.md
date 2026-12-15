# U2a screening: A practice size and partial analogy across a renamed world

`val` screening, not citable. Run 2026-12-14, commit `local` (uncommitted), dirty, image
`python:3.13.18-slim`; raw JSON in `lab/runs/u2a-analogy-val.json`, command in the
[manifest](../results/skill/u2a-analogy-val-manifest.txt). The S8 cells at A 128 and B 8/16/32/48
stay in [S8](screening-s8-analogy.md); only B 32/48 are repeated as comparison cells.

## What U2a adds

A is `world("val", i)`; B is A after a seeded bit and operation permutation, and the agent gets
neither. S8 always used A 128 practice pairs. U2a varies the A practice size (32, 64, 128) and, in
the permuted world, replaces `k` of the 8 B rules by other family rules on the same target bit
(`k` = 0, 2, 4); the seeded order is nested, so k=2 replacements are kept at k=4. The damage world
is `world("val", i + 100)` at k=0.

`learn` pins all eight A rules at 128 pairs; `evaluate` refuses a largest source that does not. At
32 and 64 some operations have several candidate rules, so the source is read with `certain`: only
operations pinned to exactly one rule are transferred, the rest are learned from B.
`find_partial_renaming` keeps one pass over the same 8! bit permutations and moves the subset of A
rules whose renamed rule is the pinned B rule of an operation, maximizing the count; the first
maximum wins ties. It reads only A rules and B observations, never a world, a true renaming or `k`.
`PartialTransferAgent` uses those rules and falls back to the B feature model for the rest.

The frozen protocol is S8's: `skill_eval._run_tasks(learn=False)`, a deep copy per task, no
observations, at most 8 applications; tasks are depth-4 verified in each world outside practice.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | New knowledge: whether transfer survives less A practice, and whether the pinned-only partial transfer (only `certain` B rules) beats the B-only learner when 2 or 4 rules differ. Worth about 10 worlds × 2 B sizes × 3 A sizes × 3 k; if it exceeds 20 min CPU the sparse sizes are cut first. |
| 1 | Supports "on this family, at B 32/48, transferring m rules from A solves X against b_only Y at search cost C"; not a mechanism, general analogy, `test`, or an architecture ranking. It does not show that the pinned-only heuristic recovers the true rules when many differ. |
| 2 | Shortcuts: the agent sees A practice results and B results only, never B rules, the true renaming or k; replaced rules keep the target bit, so the family prior holds. A false partial renaming would solve the damage world; `correct_share` checks the transfer against the truth for reporting only. |
| 3 | Controls: scratch (B feature model), b_only (B one-condition learner), analogy (`find_renaming`, refused on a partial B), raw (A rules at the same indices), oracle (the true renaming, wrong on replaced rules), history (family prior on B), random (floor). All planners share the planner and budget. |
| 4 | Discriminating difficulty: B 32 is S8's discriminating point (scratch/b_only median 0.50); B 48 is S8's ceiling for scratch (1.00), where a partial transfer below 1 is the cost of the replaced rules, not a ceiling. A 32/64/128 spans "almost nothing pinned" to "all pinned". S8's floor sizes 8/16 are not repeated. |
| 5 | Fair comparison: same worlds, observations, tasks and seeds; A and B learning, both searches and planning are timed apart. At k=0 and A=128 the S8 agents are the unchanged code path; a test compares them with a direct run of that path. |
| 6 | Held out: B worlds and task starts outside practice; one family; `val` only, no `test`. |
| 7 | Per-seed rows and per-cell summary are in the JSON; 10 worlds × 3 seeds, min/max, no timeouts. The partial renaming is ambiguous when k is large: with 4 replacements a wrong bit permutation can match more pinned rules than the true one, so k=4 is expected to be weak. |
| 8 | Not applicable: no residents or resets; per-cell CPU is reported, measured under load from other tasks. |
| 9 | Next: if partial at B=32 beats b_only at k=2 but not k=4, the k=4 failure separates a search limit from a data limit; the smallest follow-up is a uniqueness check on the transferred subset, not a larger matrix. |

Decision the result gives: keep the pinned-only partial agent only if it beats `b_only` at B=32
with a sparse source; if not, the pinned-only count is not enough and remains a negative result.

## Results on `val` (frozen)

10 worlds, seeds 0-2, depth 4, 4 tasks per world; 2,340 per-seed rows and 78 summary cells. Median
solved (min-max in parentheses) is over 30 rows per cell. `transferred` is the median number of A
rules moved (of 8); `correct` is the share of rows where every transferred rule is the true
renaming of its A rule: the same B operation and the same bit renaming on that rule's condition and
target (bits no transferred rule uses do not count; no transfer is not correct). The damage world
has no truth, so its `correct` is "–". Work counters: A 32/64/128 and B 32/48 practice pairs per
world per cell, at most 4 tasks × 8 decisions each, no test observations.

Partial agent (`PartialTransferAgent` + `find_partial_renaming`), permuted B:

| B | k | A 32 | A 64 | A 128 |
|---|---|---|---|---|
| 32 | 0 | 0.75 (0.25-0.75), 2.5, 0.3 | 0.75 (0.25-0.75), 3.5, 0.6 | 0.75 (0.25-0.75), 3.5, 0.6 |
| 32 | 2 | 0.75 (0-1), 1.5, 0.2 | 0.75 (0-1), 2.5, 0.2 | 0.75 (0-1), 2.5, 0.2 |
| 32 | 4 | 0.50 (0-1), 1.5, 0.0 | 0.50 (0-1), 3.0, 0.0 | 0.50 (0-1), 3.0, 0.0 |
| 48 | 0 | 1.00 (0.5-1), 3.5, 0.4 | 1.00 (0.5-1), 6.0, 0.7 | 1.00 (0.5-1), 7.0, 0.7 |
| 48 | 2 | 1.00 (0.25-1), 3.0, 0.4 | 1.00 (0.25-1), 5.0, 0.3 | 1.00 (0.25-1), 5.0, 0.4 |
| 48 | 4 | 1.00 (0.5-1), 2.5, 0.0 | 1.00 (0.5-1), 4.0, 0.1 | 1.00 (0.5-1), 4.0, 0.1 |

A 128 controls (S8 agents, unchanged code path; analogy's `unique` is `mapping_share`):

| B | k | scratch | b_only | analogy | raw | oracle | history | random | unique |
|---|---|---|---|---|---|---|---|---|---|
| 32 | 0 | 0.75 | 0.75 | 1.00 | 0.00 | 1.00 | 0.50 | 0.00 | 0.80 |
| 32 | 2 | 0.75 | 0.75 | 0.75 | 0.00 | 0.50 | 0.75 | 0.00 | 0.00 |
| 32 | 4 | 0.50 | 0.50 | 0.50 | 0.00 | 0.25 | 0.875 | 0.00 | 0.00 |
| 48 | 0 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 | 0.875 | 0.00 | 0.80 |
| 48 | 2 | 1.00 | 1.00 | 1.00 | 0.00 | 0.50 | 1.00 | 0.00 | 0.00 |
| 48 | 4 | 1.00 | 1.00 | 1.00 | 0.00 | 0.25 | 1.00 | 0.00 | 0.00 |

Damage world (k=0): scratch 0.50/0.875 (B 32/48), b_only 0.50/1.00, history 0.50/1.00, analogy
0.50/0.875 with `unique` 0.00, raw and random 0.00; partial at A 32/64/128 is 0.50/0.50/0.50 at
B 32 and 0.875/1.00/1.00 at B 48, `correct` "–" (there is no truth). The k=0/A=128 cells use the same
code path as S8; a test compares all seven S8 agents on one world at B 128 with a direct run.
The sample here is 10 worlds, not S8's 30, so the medians need not match S8's table.

CPU medians (µs per 4-task cell, measured under load from other tasks): A learning 1,035 (32),
1,003 (64), 1,095 (128); B learning at B 32/48 scratch 1,277/1,717, b_only 1,811/2,287, history
844/1,033; `find_renaming` 1,927,113/1,909,807 at k=0; `find_partial_renaming` 43,641/44,687 at
A 128 (24,395-26,016 at A 32). Planning k=0, B 32/48: analogy 695/692, partial 6,990/2,250, scratch
8,437/5,639, history 4,272/2,635, oracle 662/655.

What this shows: at B 32, k=0 the renaming still adds over scratch and b_only (1.00 vs 0.75 on
these 10 worlds), but `find_renaming` refuses every partial B (`unique` 0.00) and the analogy agent
falls back to exactly the scratch score. The pinned-only partial median does not exceed `b_only`:
at B 32 it is a tie at every k, and at B 48 scratch and b_only are at 1.00 (saturation), so those
cells are inconclusive. The tasks are regenerated in each k world, so a k-to-k row also changes the
task sample; only within-k comparisons (partial vs b_only) are clean. More A practice raises the
transferred count (2.5→3.5 at B 32, 3.5→7.0 at B 48 for k=0) without raising the score, so the A
amount is not the score bottleneck; the bottleneck is which B rules are pinned, because `correct`
falls from 0.3-0.7 at k=0 to 0.0-0.4 at k=2/4. The k=4 ambiguity predicted before the run is
visible: at A 64/128 a wrong renaming transfers 3-4 rules and is right in only 0-10 % of rows. Not
shown: a mechanism, general analogy, a partial transfer that scores candidate sets, or any
advantage on a saturated B.

Decision: the pinned-only transfer (`certain`) is a negative result; do not promote it. A partial
that scores candidate `allowed` sets instead of only pinned B rules is the smallest follow-up, and
only at B 32.
