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

## p1b: what resuming itself buys (one-shot vs resumable × wait vs explore)

`val` extension of p1, not citable: same world (`detour_world(split, index, 8)`), 15 verified tasks,
96 practice pairs, precomputed event draw, seeds, budgets and 96-tick limit. Two probabilities,
p=0 and 1/4, the fixed and the changing endpoint; p=1/16 is not run (p1 reports it only for `limit`,
`resume` and `full`). Raw JSON: `lab/runs/p1b-thinking-val.json`; command:
[p1b manifest](../results/skill/p1b-thinking-val-manifest.txt). The question is what resuming adds
when executing a remembered plan is identical. Two factors, one at a time:

- search persistence: `oneshot_*` starts a fresh BFS every tick with `B` nodes and throws the tree
  away; `resume_*` keeps one queue and spends `B` nodes per tick;
- fallback: `*_wait` returns no action (the tick and the world event still happen); `*_explore`
  takes the existing exploratory action of `limit` (a random untried operation).

The cells are `oneshot_wait`, `oneshot_explore`, `resume_wait`, `resume_explore`; `resume_wait` is
the p1 `resume`. A found plan is executed through the same path in every cell: take the first
operation, compare the next item with the expected result, and on a mismatch discard and restart from
the current item. `limit` (fresh search every tick, no plan held) and `full` (256-node BFS) are the
p1 references. Restarts count a retained plan/tree discarded on a root/expected mismatch, not a
one-shot's planned fresh search.

Consequences written before the run:

- `oneshot_wait` with `B` below the one-tick BFS cost re-expands the same prefix and, at p=0, never
  finds a plan: B=4 is 0 by construction. A pilot left B=4/16 at 0 at p=0, so B=64 was added as the
  smallest measured one-tick budget (~23 expansions); that is the crossover, not a repeat. At p=1/4
  the event can move the item into range, so those cells are luck, not resumption.
- `resume_explore` pays a restart whenever its exploration action changes the item; `resume_wait`
  keeps the tree only while the item is unchanged, and a world event changes it too.
- At `B=64` one tick reaches the first plan, so `oneshot_*` and `resume_*` should coincide; that is
  a consistency check, not a ranking. B=16 repeats the B=4 pattern at a larger budget.

P1c is not built here for scope, not because it is worthless. P1c-search would keep the retained
tree while the agent takes actions the model predicts to be no-ops, re-rooting it on the new state if
an action changes it; it needs no learning during the test. P1c-learn would also need `_play` to call
`observe` and the model to update from those observations. This screening builds neither: the first
is a new re-rooting variant, the second needs online learning in `_play`.

### Research validity (before)

| # | Answer |
|---|---|
| 0 | Information value: separate resumability from the fallback policy and from plan execution (which is shared by construction). If `oneshot_wait` and `resume_wait` differ at B=4 while `oneshot_*` and `resume_*` coincide at B=64, p1's advantage comes from keeping the tree across ticks. Four variants and the two references at two probabilities, three budgets, 30 worlds and three seeds stay within a 20 min CPU limit (p1 used 15 min). |
| 1 | It would support "on detour depth 8, with this model and 96 practice pairs, variant X solves Y at cost C at p, and its restarts are R"; not a mechanism, general intelligence, `test` performance or an architecture ranking. |
| 2 | Starts are outside practice, the chain is forced and starts one draw; a random fallback can still hit the goal (that is why `limit` is reported) and external events can carry `oneshot_wait` closer at p>0, so the p>0 floor is a lower bound, not pure resumption. The ideal control separates search from model error; the shared plan execution is asserted by a test, not assumed. |
| 3 | Controls: ideal rules, `full` (256-node BFS), and `limit` (the p1 one-shot reference). The exploratory action is exactly the existing one, so the fallback factor changes nothing else. |
| 4 | B=4 is the discriminating budget; B=16 repeats the pattern, and B=64 is the crossover where one tick reaches the first plan (~23 expansions), a consistency check. `oneshot_wait` B=4 at p=0 is a floor by construction, reported as such, not as evidence against one-shot search; p=1/4 shows the event can lift that floor. |
| 5 | Same cap `B`, tasks, event draws, tick limit, action set and (for learned) the same model and practice for every variant; `resume_wait` is the unchanged p1 `resume`. Ideal differs in knowledge, so it is a control, not a fair competitor. CPU, nodes and ticks are reported separately. |
| 6 | Held out: 15 world instances and starts outside practice; one family and one depth. Only `val`; no `test`, no new family. |
| 7 | Per-seed rows are in the run JSON; the table aggregates 45 task-runs per cell. Failures are explicit at the fixed 96-tick limit; no learning curves and no timeouts. Restarts are reported per task. |
| 8 | Not a resident and no episode resets. It shows the tick cost of waiting/acting and the act CPU per tick; it says nothing about retention, other skills or a lifelong budget. |
| 9 | Next: if resuming wins only because it waits, the smallest follow-up is a matched realized search budget at p=0; if `resume_explore` loses to `resume_wait` at p=1/4, the cost is tree loss on acting, which a re-rooting or revalidation change would have to remove. If the grid is flat at B=64, further work on the search mode has no information value in this world. |

### Results on `val` (learned; 45 task-runs per cell)

The ideal control reproduces the solved-rate grid (`oneshot_wait` 0.000/0.000/1.000 and `resume_wait`
1.000 at B=4/16/64, p=0); the learned model is shown because its cost is the one paid. Restarts count
a retained tree lost on a root/expected mismatch and are shown for `resume_*` only:
`oneshot_*` counts only a lost plan, not a tree rebuilt each tick, so its column is `–`.

| p | B | one-shot wait | one-shot explore | resumable wait | resumable explore |
|---|---|---|---|---|---|
| 0 | 4 | 0.000 | 0.289 | 1.000 | 1.000 |
| 0 | 16 | 0.000 | 0.556 | 1.000 | 1.000 |
| 0 | 64 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1/4 | 4 | 0.600 | 0.911 | 1.000 | 1.000 |
| 1/4 | 16 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1/4 | 64 | 1.000 | 1.000 | 1.000 | 1.000 |

Costs at the discriminating budget B=4 (ticks are solved tasks only, waiting included; nodes are
expanded states; CPU is think time per task):

| p | variant | B | solved | ticks mean/max | nodes/task | CPU/task µs | restarts/task (resume) |
|---|---|---|---|---|---|---|---|
| 0 | oneshot_wait | 4 | 0.000 | - | 384.0 | 12238.6 | – |
| 0 | oneshot_explore | 4 | 0.289 | 70.8 / 94 | 353.5 | 14423.1 | – |
| 0 | resume_wait | 4 | 1.000 | 13.1 / 14 | 22.8 | 799.0 | 0.00 |
| 0 | resume_explore | 4 | 1.000 | 17.7 / 51 | 43.2 | 1260.2 | 2.09 |
| 0 | limit | 4 | 0.289 | 70.8 / 94 | 353.8 | 10782.0 | – |
| 0 | full | 256 | 1.000 | 8.0 / 8 | 130.5 | 3591.0 | – |
| 1/4 | oneshot_wait | 4 | 0.600 | 48.1 / 88 | 266.5 | 9004.9 | – |
| 1/4 | oneshot_explore | 4 | 0.911 | 36.5 / 94 | 162.0 | 4633.9 | – |
| 1/4 | resume_wait | 4 | 1.000 | 21.3 / 46 | 62.7 | 2177.6 | 4.47 |
| 1/4 | resume_explore | 4 | 1.000 | 23.4 / 57 | 79.2 | 2959.4 | 10.16 |
| 1/4 | limit | 4 | 0.911 | 36.5 / 94 | 162.6 | 5192.5 | – |
| 1/4 | full | 256 | 1.000 | 8.7 / 11 | 135.9 | 3737.0 | – |

At B=16 the split repeats: p=0 `oneshot_wait` stays 0.000 while `resume_wait` solves 1.000 in 9.0
ticks and 22.8 nodes/task; p=1/4 `oneshot_wait` reaches 1.000 at 27.5 ticks mean (91 max) and 378.1
nodes/task. At B=64 every grid cell is 1.000 (22.8 nodes/task at p=0, 43.4 at p=1/4), against
130.5/135.9 nodes for `limit`/`full`.

### What p1b shows and what it does not

- **Resuming, not plan execution.** With the same fallback, a fresh B-node search from zero cannot
  reach the depth-8 goal at B=4 or B=16: p=0 `oneshot_wait` is 0.000 against 1.000 for `resume_wait`,
  and `oneshot_explore` is 0.289/0.556 against 1.000 for `resume_explore`. At B=64 both are 1.000.
  The test asserts that all four take the same eight actions on a task and end at the goal, so the
  p1 win at small B is the tree kept across ticks, not the execution of a remembered plan.
- **Waiting vs exploring depends on the search.** With resuming, waiting is the cheaper fallback in
  a fixed world: p=0 B=4 13.1 ticks, 22.8 nodes/task and 0 restarts against 17.7 ticks, 43.2 nodes
  and 2.09 restarts for exploration; both solve 1.000. Under events it is not free (4.47 restarts at
  p=1/4), and exploration doubles that to 10.16 and adds 26 % nodes (79.2 against 62.7), yet still
  solves 1.000. With one-shot search the order reverses: waiting never finds at p=0 (0.000) while
  exploration finds 0.289 at B=4 and 0.556 at B=16, because a fresh search has no tree to protect
  and only an action can move the item into its range.
- **The event can replace resuming by luck.** `oneshot_wait` B=4/16 is 0.000 at p=0 and 0.600/1.000
  at p=1/4; at B=16 it pays 27.5 ticks mean (91 max) and 378.1 nodes/task. The p>0 floor is a lower
  bound produced by the shared event draw, not evidence that one-shot search resumes anything.
- **Holding a plan is a separate saving.** `limit` and `full` re-search every tick and cost 130.5 /
  135.9 nodes/task, while the B=64 grid holds the plan after finding it (full is the 256-node
  reference and has no B=64 cell) and costs 22.8 / 43.4. At B=4/16 `oneshot_explore` is almost
  identical to `limit` (353.5 vs 353.8 nodes/task at B=4, p=0) because it seldom finds a plan to
  hold; the saving appears only once the per-tick budget reaches the first plan.
- **Cost.** The cheapest successful small-budget cell is `resume_wait`: 799 µs/task at p=0 and
  2178 µs at p=1/4, against 3591/3737 for `full` and 14423/4634 for `oneshot_explore` B=4. CPU
  roughly follows nodes/task; exact microseconds are noisy between runs.
- **Not shown.** One family, one depth, 15 tasks, 96 practice pairs, `val` only, no `test`; not a
  mechanism, general intelligence or ranking. The ideal control is not a fair competitor; the
  aggregate hides the per-seed spread (rows are in the JSON). P1c-search and P1c-learn are both out
  of this task's scope: the first needs a re-rooting variant, the second online learning in `_play`.
- **Decision.** Keep resumable search for a small per-tick budget; one-shot search is viable only
  when one tick covers the first plan (B=64 here) or when external change or exploration moves the
  item. Waiting is the cheaper fallback for resumable search at both probabilities, but it loses its
  tree to events; exploration only pays for one-shot search. P1c-search and P1c-learn remain open,
  not rejected: the first needs a re-rooting variant, the second online learning during the test.

### Next for p1b

Match the realized search budget at p=0 (`limit` B=2 against `resume` B=4) to separate resumability
from the larger effective search, then test P1c-search (re-rooting) before P1c-learn (observations
during the test).

## p1c: imposed routine while thinking (reuse vs restart)

`val` extension of p1/p1b, not citable: `detour_world(split, index, 8)`, 15 verified tasks, 96
practice pairs, seeds 0,1,2, 96-tick limit; [p1c manifest](../results/skill/p1c-thinking-val-manifest.txt);
raw JSON `lab/runs/p1c-ideal.json`, `lab/runs/p1c-learned.json`.

Each tick, after the agent's action, the world applies with probability `q` one fixed routine
operation (not chosen; shared draw): a seeded active operation (all eight at depth 8), a no-op
while its condition is off; `q = 1/16, 1/4`. At the same cap `B = 4, 16, 64`: `resume_wait` (a)
waits and discards tree and plan on a mismatch; `reuse` (b) does the same but, if the new item is
already a node of the retained tree, re-roots there, keeps the predicted subtree and the plan
suffix when the goal is inside, else restarts; `full` (c) runs one 256-node BFS per decision.
The transfer is the predicted edges below the new state (valid: `predict(item, op)` depends only
on the item and the model is frozen) plus the plan suffix; dropped nodes can be found again, and
an empty re-rooted subtree falls back once (a restart). Changes/task = routine fires that changed
the item; reuse share = re-rooted / all tree invalidations (goal-reaching or tree-less changes
are not invalidations).

### Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: does re-rooting after an imposed state-changing routine beat restart at the same cap, and when is it valid? One event flag and two q, seconds of CPU. Known: with ideal rules and a world-operation routine a change from an expanded node lands in the tree; open: realized cost, failed re-roots, learned CPU. |
| 1 | Supports "detour depth 8, this model, q, B: variant X solves Y in T ticks, N nodes, R restarts, share S"; not a mechanism, general intelligence, `test` or ranking. |
| 2 | The routine is a predictable world operation (the point of reuse), not leakage: not chosen, shared draw, only active-target ops (the fixed bit never changes, the goal stays reachable). It is often inert, so changes << q*ticks. Starts outside practice; ideal separates search from model error. |
| 3 | Controls: ideal rules, `full`, and `resume_wait` with the same cap, tasks, draws, ticks, actions and (learned) the p1 96-pair model. |
| 4 | Ceiling risk: a mid-chain restart costs ~6 ticks at B=4 and routines fire rarely, so all cells may solve 1.000; then only cost compares and success is inconclusive. B=4 discriminates, B=64 nears one-tick search; q=1/16 is near baseline, q=1/4 the main pressure. |
| 5 | Same cap, tasks, routine, draws, ticks, actions and model for a/b; `full` is a no-limit reference. Realized nodes/tick and nodes/task are reported; re-root filtering is CPU-only in think time. Ideal differs in knowledge. Seeds 0,1,2 change only the exploratory rng/tie-break; resume/reuse/full never explore, so the three seeds are identical copies (45 runs = 15 tasks x 3); per-seed rows are in the JSON. |
| 6 | Held out: 15 worlds, starts outside practice; one family, one depth, one routine per task; `val` only, no `test`. |
| 7 | Per-seed rows in the JSON; 45 task-runs per cell; failures explicit at 96 ticks; no timeouts. Nothing fails at q<=1/4; per-task rows are not recorded. |
| 8 | No resident, no episode resets: think CPU/tick for ideal and learned queues, re-root cost; nothing on retention or other skills. |
| 9 | Next if success saturates: raise imposed changes/task (higher q, a routine that fires on most states, or a shorter tick limit) until restart fails tasks reuse keeps, then repeat with learned; the p1 bit flip is the untested negative boundary. |

### Results on `val` (ideal; 45 task-runs per cell; ticks are solved tasks only)

Every cell solved 1.000 (ideal and learned): success is inconclusive, the table is cost. `full`:
8.07/8.20 ticks mean (9/10 max), 134.3/134.7 nodes/task, 28/35 max/tick (cap `B` never exceeded).

| q | B | variant | solved | ticks mean/max | nodes/task | max/tick | restarts/task | changes/task | reuse share | CPU/task µs |
|---|---|---|---|---|---|---|---|---|---|---|
| 1/16 | 4 | resume_wait | 1.000 | 13.20 / 14 | 23.1 | 4 | 0.07 | 0.13 | – | 84.7 |
| 1/16 | 4 | reuse | 1.000 | 13.20 / 14 | 23.1 | 4 | 0.00 | 0.13 | 1.000 | 86.8 |
| 1/16 | 16 | resume_wait | 1.000 | 9.33 / 12 | 27.1 | 16 | 0.13 | 0.13 | – | 92.0 |
| 1/16 | 16 | reuse | 1.000 | 9.27 / 12 | 25.7 | 16 | 0.07 | 0.13 | 1.000 | 99.7 |
| 1/16 | 64 | resume_wait | 1.000 | 8.07 / 9 | 26.1 | 28 | 0.20 | 0.20 | – | 86.3 |
| 1/16 | 64 | reuse | 1.000 | 8.20 / 11 | 25.2 | 32 | 0.00 | 0.20 | 1.000 | 138.2 |
| 1/4 | 4 | resume_wait | 1.000 | 14.93 / 23 | 29.7 | 4 | 0.53 | 0.80 | – | 153.5 |
| 1/4 | 4 | reuse | 1.000 | 13.47 / 15 | 23.5 | 4 | 0.00 | 0.67 | 1.000 | 91.7 |
| 1/4 | 16 | resume_wait | 1.000 | 9.80 / 12 | 34.5 | 16 | 0.80 | 1.00 | – | 182.8 |
| 1/4 | 16 | reuse | 1.000 | 10.13 / 14 | 27.7 | 16 | 0.07 | 0.93 | 1.000 | 107.5 |
| 1/4 | 64 | resume_wait | 1.000 | 8.20 / 10 | 39.0 | 35 | 0.80 | 1.00 | – | 128.2 |
| 1/4 | 64 | reuse | 1.000 | 8.60 / 17 | 30.0 | 35 | 0.13 | 1.13 | 0.929 | 113.5 |

Learned (96 pairs) reproduces every ideal value; CPU 612-1100 µs/task for `resume_wait`/`reuse`,
3306-3335 for `full` (7-9x ideal, noisy); q=1/4, B=4: 900 vs 645 µs/task.

### What p1c shows and what it does not

- **Re-rooting is valid and available.** Every invalidation at B=4 was re-rooted (share 1.000);
  the 0-0.07 failed re-roots/task at B=16/64 (share 0.929 at q=1/4, B=64; restarts 0-0.13 with the
  remaining-budget fallback) are new states missing from the retained subtree: a re-root drops nodes
  reached through other parents, and expansion stops as soon as the goal is found.
- **The gain is cost, not success.** At q=1/4, B=4 `reuse` removes 0.53 restarts/task and cuts
  nodes 21 % (23.5 vs 29.7), ticks 10 % (13.5 vs 14.9) and learned CPU 645 vs 900 µs/task; at
  q=1/4, B=16/64 nodes fall 20-23 % but mean ticks are slightly worse (10.1 vs 9.8; 8.6 vs 8.2,
  max 17 vs 10). At q=1/16 the gain is only a few percent: nodes equal at B=4, 25.7 vs 27.1 and
  25.2 vs 26.1 at B=16/64, ticks equal or worse at B=64 (8.20 vs 8.07), 0.13-0.20 changes/task. All
  solve 1.000 and learned equals ideal (7-9x CPU).
- **Decision and limits.** No failed task, no success separation; one family/depth, `val` only,
  seeds not independent, ideal not a competitor. Re-rooting is the right default for an imposed
  action the model predicts, but the retained subtree can lack the new state even after the current
  node was expanded: share 1.000 at B=4, 0.929 at q=1/4, B=64. It does not show a resident must think through a modelled routine (restart
  still solves everything). Next: raise the imposed change rate (higher q, a routine firing on
  most states, a shorter tick limit) until `resume_wait` loses tasks `reuse` keeps, then learned.
