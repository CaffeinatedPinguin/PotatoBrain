# p1 screening: resumable thinking against a per-decision limit

`val` screening for candidate selection, not citable; no number here is a result. Run 2026-12-14 on
branch `task/p1think`, `commit: local`, `dirty: yes`, image `python:3.13.18-slim`, Python 3.13.18.
Command and seeds: [manifest](../results/skill/p1-thinking-val-manifest.txt). Raw JSON stays in the
git-ignored `lab/runs/p1-thinking-val.json`; no archive is committed.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_thinking --split val --family detour --worlds 30 --tasks 1 \
  --seeds 0,1,2 --ticks 96 --out lab/runs/p1-thinking-val.json
```

## Design

`detour_world(split, index, 8)` gives a unique forced chain of eight steps: a detour bit moves away
from the goal and is restored at the end, six chain bits walk, and one fixed bit is never targeted.
`detour_tasks(..., 8, 1)` keeps a task only when BFS distance, `chain_bounds` and
`all_shortest_paths_detour` agree; 15 of 30 worlds have one task, so each cell has 45 task-runs over
three seeds. Practice is 96 pairs of the S0 practice order; the `model` (`ModelAgent`) observes them,
calls `prepare` once and does not observe during the test. The `ideal` control predicts with the
hidden rules directly.

A tick is one decision. `limit` searches from the current item every tick with `B` expanded nodes and
takes the existing exploratory action when no plan exists. `resume` keeps one BFS queue: it expands
`B` nodes per tick and waits (the tick counts, the world still changes) until a plan is found; in
that same tick it takes the first action, then executes the rest. It compares the item with the
search root only while searching and with the expected result only while executing; a mismatch
discards the tree and starts over. `full` runs BFS without a per-decision limit (the 8-bit space
caps it at 256 states) and stops at the first plan; it is the no-limit reference, not a fixed
256-node scan. `B = 4, 16, 64` is the cap for `limit` and `resume`; the realized average nodes per
tick is reported and is not forced equal, and `resume` stops expanding once a plan exists. A fixed
limit of 96 ticks per task. With probability `p = 0, 1/16, 1/4` per tick one random bit is flipped;
the draw is precomputed per task and shared by every variant. It chooses uniformly among the bits
some operation targets; the inert bits are excluded because flipping one would make the goal
unreachable and would confound thinking with an impossible task.

Thinking is not run in parallel with acting beyond `resume`. A forward tree is rooted at the item
seen when the search starts, so any action changes the root and every stored prediction and queue
entry refers to an old state. Acting during thinking would need re-rooting, a partial-plan
revalidation or speculative execution; that is the next test, not this screening.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: does a search that resumes across ticks solve a depth-8 forced chain that the same per-decision cap cannot, and what does an independent changing world do to it? The design fixes the cap `B`, not the realized average; both are reported. In a fixed world with perfect rules resuming must beat truncation; that is a sanity check, not the result. Three probabilities, three budgets, 30 worlds and three seeds fit the 15 min CPU limit. |
| 1 | It would support "on detour depth 8, with this model and 96 practice pairs, variant X solves Y at cost C at p"; not a mechanism, general intelligence, `test` performance or an architecture ranking. |
| 2 | Starts are outside practice and the chain is forced, so a one-step selector cannot start. A random walk can still hit the goal; that is why `limit` is reported per seed and why the next test removes the random fallback. Operation indices are permuted and the goal is not a fixed state across worlds. The ideal control separates search from model error. |
| 3 | Controls: ideal rules, full search (256 nodes) and the per-decision limit; the limit's fallback is the existing random exploratory policy. The full variant is the reference for "the same plan". |
| 4 | B=4 and 16 are the discriminating cells; B=64 is a near-ceiling condition, not a ranking. p=1/4 may help the random fallback, so a flat or rising limit curve is not evidence for truncation. A floor at B=4 or a ceiling at B=64 is inconclusive. |
| 5 | Same cap `B`, tasks, event draws, tick limit, action set and (for learned) the same model and practice for every variant. Realized nodes/tick and nodes/task are reported; they are not forced equal. Ideal differs in knowledge, so it is a control, not a fair competitor. CPU, nodes and ticks are reported separately. |
| 6 | Held out: 15 world instances and starts outside practice; one family and one depth. Only `val`; no `test`, no new family. |
| 7 | Per-seed rows are in the run JSON; the table aggregates 45 task-runs per cell. The fixed 96-tick limit makes failures explicit; no learning curves and no timeouts. `limit` B=4 at p=0 solves 2/6/3 of 15 per seed (ideal) and 3/5/5 (learned), so the aggregate hides a wide seed spread; `resume` solves 15/15 in every seed. |
| 8 | Not a resident and no episode resets. It shows the tick cost of waiting and the act CPU per tick; it says nothing about retention, other skills or a lifelong budget. |
| 9 | Next: match the realized average, e.g. `limit` B=2 against `resume` B=4 at p=0 and 1/4. If resuming still wins, the gain is resumability; if not, it was the larger effective search budget. |

## Results on `val` (45 task-runs per cell; ticks are solved tasks only, waiting included)

`nodes` are expanded states; `max` is the maximum in one tick; CPU is think time. The ideal control
at p=0 solves 0.244/0.444/1.000 (limit B=4/16/64) and 1.000 for resume at every B (13.1/9.0/8.0
ticks); full solves 1.000 in 8.0 ticks. At p=1/16 and 1/4 the ideal limit B=4 rises to 0.844 and
0.933, B=16/64 reach 1.000, and resume stays 1.000 at every B (21.3 ticks at B=4, p=1/4).

| knowledge | p | variant | B | solved | ticks mean/max | nodes/tick mean/max | nodes/task | CPU/tick µs | CPU/task µs |
|---|---|---|---|---|---|---|---|---|---|
| learned | 0 | limit | 4 | 0.289 | 70.8 / 94 | 3.99 / 4 | 353.8 | 106.5 | 9446.5 |
| learned | 0 | limit | 16 | 0.556 | 61.4 / 91 | 15.77 / 16 | 1211.0 | 410.2 | 31500.4 |
| learned | 0 | limit | 64 | 1.000 | 8.0 / 8 | 16.32 / 26 | 130.5 | 413.5 | 3308.2 |
| learned | 0 | resume | 4 | 1.000 | 13.1 / 14 | 1.74 / 4 | 22.8 | 46.7 | 610.1 |
| learned | 0 | resume | 16 | 1.000 | 9.0 / 9 | 2.53 / 16 | 22.8 | 66.9 | 601.7 |
| learned | 0 | resume | 64 | 1.000 | 8.0 / 8 | 2.85 / 26 | 22.8 | 84.7 | 677.3 |
| learned | 0 | full | 256 | 1.000 | 8.0 / 8 | 16.32 / 26 | 130.5 | 425.0 | 3399.7 |
| learned | 1/16 | limit | 4 | 0.800 | 47.9 / 95 | 3.94 / 4 | 226.9 | 106.1 | 6107.6 |
| learned | 1/16 | limit | 16 | 0.978 | 34.2 / 91 | 14.97 / 16 | 531.8 | 393.9 | 13996.5 |
| learned | 1/16 | limit | 64 | 1.000 | 8.1 / 10 | 16.07 / 26 | 129.6 | 415.5 | 3351.5 |
| learned | 1/16 | resume | 4 | 1.000 | 16.8 / 32 | 2.45 / 4 | 41.1 | 68.5 | 1150.1 |
| learned | 1/16 | resume | 16 | 1.000 | 9.0 / 12 | 3.51 / 16 | 31.6 | 92.7 | 834.7 |
| learned | 1/16 | resume | 64 | 1.000 | 8.1 / 10 | 3.83 / 26 | 30.9 | 102.3 | 824.9 |
| learned | 1/16 | full | 256 | 1.000 | 8.1 / 10 | 16.07 / 26 | 129.6 | 420.1 | 3388.8 |
| learned | 1/4 | limit | 4 | 0.911 | 36.5 / 94 | 3.89 / 4 | 162.6 | 105.2 | 4395.8 |
| learned | 1/4 | limit | 16 | 1.000 | 20.3 / 62 | 13.79 / 16 | 279.7 | 356.3 | 7229.6 |
| learned | 1/4 | limit | 64 | 1.000 | 8.7 / 11 | 15.68 / 37 | 135.9 | 426.7 | 3697.7 |
| learned | 1/4 | resume | 4 | 1.000 | 21.3 / 46 | 2.95 / 4 | 62.7 | 79.5 | 1690.5 |
| learned | 1/4 | resume | 16 | 1.000 | 9.9 / 18 | 4.78 / 16 | 47.2 | 123.6 | 1219.8 |
| learned | 1/4 | resume | 64 | 1.000 | 8.7 / 11 | 5.01 / 37 | 43.4 | 128.4 | 1112.9 |
| learned | 1/4 | full | 256 | 1.000 | 8.7 / 11 | 15.68 / 37 | 135.9 | 382.6 | 3315.6 |

## What it shows and what it does not

- **Fixed world, known in advance.** With 96 practice pairs the learned model solves 45/45 under
  `resume` and `full` at p=0; the ideal acceptance test finds the same plan and trajectory for
  `resume` and `full`. `limit` solves 0.244/0.444/1.000 (ideal) and 0.289/0.556/1.000 (learned) at
  B=4/16/64. At B=4 `resume` is not only more successful but cheaper: 22.8 nodes/task and 610 µs/task
  against 353.8 and 9446 µs/task; at B=64 it uses 22.8 against 130.5 nodes/task.
- **Changing world.** `resume` stays at 1.000 at every p and B. At B=4, p=1/4 it needs 21.3 ticks,
  62.7 nodes/task and 1690 µs/task; `limit` B=4 solves 0.911 at 162.6 nodes/task and 4396 µs/task.
  `limit` B=16 reaches 1.000 at p=1/4 but costs 279.7 nodes/task and 7230 µs/task, against 47.2 and
  1220 for `resume` B=16. The limit's random fallback still benefits from external flips (0.289 ->
  0.800 -> 0.911 at B=4), so its p>0 curve is not pure truncation; even so, it does not match
  `resume` at the same B=4.
- **Cost.** Learned think CPU per tick is 47-80 µs at `resume` B=4, 67-124 at B=16 and 85-128 at
  B=64, all below the 0.4 ms practical average. `limit` B=16 is 356-410 and B=64 413-427 µs/tick, at
  or over that budget. Per task, `resume` is 610-1690 µs against 3308-31500 µs for `limit`. The cap
  `B` is equal, but the realized average nodes/tick is not (1.74 vs 3.99 at B=4, p=0); a matched
  average is the next test.
- **Not shown.** No mechanism, general intelligence or architecture ranking. One family, one depth,
  15 tasks and one practice size; depth 8 has one possible start per world, so these are feasibility
  points, not a generalization test. `val` only, no `test`. The ideal control has perfect knowledge and
  is not a fair competitor. The event excludes inert bits; the goal would be unreachable otherwise.
  `full` is BFS without a per-decision limit, capped by the 8-bit space, not a true unlimited search.
  The random fallback is confounded with the world change: p>0 helps `limit` by random-walk luck, so
  the p>0 comparison is a lower bound for resumability.

## Next

Repeat p=0 and 1/4 with a fixed operation cycle instead of the random action of `limit`, same tasks,
draws and tick limit, and compare at equal nodes per task: the realized averages per tick cannot be
matched through B alone, because `resume` expands nothing while it executes a plan. Count restarts, so
a remaining difference is attributed to tree loss. Limitation today: `resume` has no fallback action;
when its queue is exhausted without a plan it waits until the tick limit.
