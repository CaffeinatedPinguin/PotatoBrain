# S8 screening: analogy across a renamed world

`val` screening, not citable. Run 2026-12-14, commit `local` (uncommitted), dirty, image
`python:3.13.18-slim`; raw JSON in `lab/runs/s8-analogy-val.json`, command in the
[manifest](../results/skill/s8-analogy-val-manifest.txt). Every number below is in that JSON
(`summary` or per-seed rows) or in the manifest command.

A is `world("val", i)`; B is A after a seeded bit and operation permutation and the agent gets
neither. The damage world is `world("val", i + 100)`; its tasks are generated and depth-verified in
that world, with starts outside the B observation items. Every cell is frozen with
`skill_eval._run_tasks(learn=False)`: a deep copy per task, no observations, at most 8 applications.

Prior: the world family and that B is A under one bit and one operation renaming; only a unique
renaming transfers, else analogy learns B from scratch. Cost: 8! bit permutations per search.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Does the renaming add anything over the same family learner on B (`b_only`) and a family-aware B agent (`history`), and at what experience/search cost? 4,680 per-seed rows, 30 worlds, under the 15 min limit. |
| 1 | Supports "on this family analogy solves X frozen at B pairs Z against scratch Y and b_only W, at search cost C"; not a mechanism, general intelligence, `test`, or an architecture ranking. |
| 2 | Agents differ in what they learn, not only in the renaming: scratch is the B feature model, b_only the one-condition learner on B (feature-model fallback), history the family prior on B, analogy A rules plus the searched renaming, raw A rules at the same indices, oracle the true renaming, random the floor. Permuted bits and operations make zero coordinates and index order useless. |
| 3 | Controls: scratch, b_only, history, raw (S6), oracle (ceiling), random (floor); the planning agents share the planner and budget, and every cell gets the same B pairs. The damage world measures the false-renaming rate; it finds one at 16 pairs (0.10), so it does not guarantee that no false consistency is claimed. |
| 4 | B 8/16/32/48, A 128, depth 4. Scratch, b_only and history are 0 at 8/16 and 1.00 median at 48, so 48 is a ceiling; the discriminating point is 32. |
| 5 | Same worlds, observations, tasks and seeds; the planning agents share the planner and budget; A and B learning are timed apart, as are the search and planning. "Only the renaming differs" is false: the controls separate the B-only family learner from the A+renaming transfer. |
| 6 | Held out: B worlds and task starts outside practice; one family; `val` only, no `test`. |
| 7 | Per-seed rows and the per-cell summary are in the JSON; `mapping_share` is the share with exactly one renaming; 30 worlds × 3 seeds, no timeouts. |
| 8 | Not applicable: no residents or resets; per-cell cost, not summed with other components. |
| 9 | Next: at 32 B pairs repeat with A 0/32/128; if analogy falls to b_only with 0 A and rises with 128 A, the advantage is transferred A rules, not the family prior. |

## Results on `val` (frozen, 30 worlds, seeds 0-2)

Permuted B: median solved (min-max) over 90 rows per cell; `unique` is analogy's unique-renaming share.

| B pairs | scratch | b_only | analogy | raw | oracle | history | random | unique |
|---|---|---|---|---|---|---|---|---|
| 8 | 0.00 (0-0.25) | 0.00 (0-0.25) | 0.00 (0-0.25) | 0.00 | 1.00 | 0.00 | 0.00 | 0.00 |
| 16 | 0.00 (0-0.50) | 0.00 (0-0.50) | 0.00 (0-1.00) | 0.00 | 1.00 | 0.00 | 0.00 | 0.13 |
| 32 | 0.50 (0-1.00) | 0.50 (0-1.00) | 1.00 (0-1.00) | 0.00 | 1.00 | 0.50 (0-1.00) | 0.00 | 0.70 |
| 48 | 1.00 (0-1.00) | 1.00 (0-1.00) | 1.00 (0-1.00) | 0.00 | 1.00 | 1.00 (0.25-1.00) | 0.00 | 0.77 |

Damage world (`world(i+100)`), tasks verified there: false-renaming share 0.00, 0.10, 0.00, 0.00 at
8/16/32/48. Solved medians (min-max): scratch 0.00 (0-0.50), 0.00 (0-0.50), 0.50 (0-1), 1.00 (0-1);
b_only and analogy are equal to scratch at every size; history 0.00, 0.00, 0.50 (0-1), 1.00 (0.75-1);
raw and random 0.00. Analogy does not beat the B learners there, and the false mapping at 16 gains
nothing.

CPU medians (µs, same JSON summary) at 32/48 B pairs, per 4-task cell: A learning 1,131; B learning
scratch 1,252/1,706, b_only 1,728/2,240 (includes its rule learner), analogy 1,222/1,686, raw
1,233/1,674, oracle 1,217/1,677, history 843/1,032, random 4/5; search 1,856,787/1,862,716; planning
scratch 12,351/5,791, b_only 12,062/5,751, analogy 870/746, raw 8,658/8,043, oracle 682/689, history
3,240/1,353, random 44/44.

What this shows: at 32 B pairs the renaming adds over both the scratch model and the B-only family
learner (1.00 vs 0.50 each), so the effect is not the family prior alone. At 48 scratch, b_only and
history reach the median ceiling, so that comparison is inconclusive. The likely bottleneck is
renaming coverage (70-77 % of worlds at 32/48), not planning. Not shown: a mechanism, general
analogy, or a robust advantage at 48.
