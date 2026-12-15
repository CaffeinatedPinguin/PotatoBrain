# P3 screening: subgoals discovered from simpler tasks on a long horizon

`val` screening for candidate selection, not an experiment entry and not citable; no number here
is a result. Run 2026-12-14 on branch `task/p3hier`, `commit: local`, `dirty: yes`, image
`python:3.13.18-slim`, Python 3.13.18, about 2 s CPU. Command and seeds:
[manifest](../results/skill/p3-hierarchy-val-manifest.txt). Raw JSON stays in the git-ignored
`lab/runs/`; no archive is committed.

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_hierarchy --split val --worlds 10 --tasks 8 --seeds 0,1,2 \
  --budget 128 --discovery-depths 2,3,4,5 --discovery-tasks 8 --min-support 2 \
  --commit local --dirty yes --image python:3.13.18-slim \
  --out lab/runs/p3-hierarchy-val.json
```

## Design

The P2b 16-bit chain: 8 chain bits set in a forced order, 1 trigger and 7 spare bits, plus 8
distractor rules on spare bits; the operation pool has `depth + 16` slots and `Goal` sorts its
bits. An evaluation task is a depth-8 start/goal pair and the goal fixes every bit. The same
per-task node budget B = 128 applies to every planner.

- **Prefix discovery (main).** 8 tasks at each depth 2..5 are constructed by the evaluator as
  prefixes of the depth-8 chain: bits after the depth already have their goal values. Solving them
  flat yields, for every intermediate state, the literals `(bit, value)` that differ from the task
  start. A condition reached by at least two tasks is kept (3-4 per world); the hierarchy reaches
  them from the least to the most specific and then plans to the full goal. Here **subgoals = parts
  of the goal; the order = the chain order**, both supplied by the nested prefix tasks.
- **Goal-split control.** No discovery: the goal delta is split into four disjoint parts of two
  literals and the parts are shuffled with a seeded random order. The hierarchy reaches them in
  that order and then the full goal. It uses only the start and the goal; it removes the chain
  order but keeps the "split the goal" idea.
- **Random-task discovery control.** The same number of tasks (32 per world) with random starts and
  random goals reached by a random 1..5 operation walk. These tasks are not prefixes of the hard
  task; the same discovery rule and hierarchy are used.
- **Flat forward/backward** get the same start, goal and budget and ignore both libraries.
- **Oracle** reaches the true states after 2, 4 and 6 chain steps; it is privileged and only shows
  a ceiling.

The resident receives no macros, recipes, chain order or bit roles. `discover` sees only
`predict`, the start and the goal, and every evaluation task starts outside every prefix discovery
start. The prefix tasks are crafted with the chain roles; the two controls are what test whether
the result survives without that construction.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Does discovery add anything beyond splitting the goal, at the same budget? The goal-split (no discovery) and random-task controls are compared with the prefix hierarchy; a difference below 0.2 is inconclusive (`practical-limits.md`, `skill-acquisition.md`), so only a gap of at least 0.2 counts as an effect. 10 worlds, 3 task seeds, 8 tasks, ideal rules, a few seconds of CPU. |
| 1 | Supports a solved-rate and node comparison on this family at B = 128 with the stated controls; it does not support a mechanism, general intelligence, `test` or an architecture ranking. The 0.2 threshold decides whether a difference is interpretable. |
| 2 | Discovery reads only predictions and items; it never sees rules, bit roles or the horizon. The prefix tasks themselves are crafted by the evaluator from the chain prefixes, so their success is not evidence that a resident can discover the order; the random-task control removes that construction. Evaluation starts are outside the prefix discovery starts. The oracle's true states are marked and never given to the resident. |
| 3 | Controls: flat forward/backward; goal-split without discovery; random-task discovery; prefix discovery; true-state oracle. The goal-split control is the strong simple baseline that the spec's comparison needs; a random agent is not useful on a forced chain. |
| 4 | B = 128 is chosen below the depth-8 flat threshold (the run confirms both flat planners are at the floor) and above the 4-step legs; the run reports whether the hierarchical planners separate by at least 0.2. A ceiling or floor makes the comparison inconclusive, not negative. |
| 5 | Same evaluation worlds, start/goal pairs and per-task budget for the five planners; the prefix discovery tasks (depths 2..5) are not those evaluation pairs. The prefix and goal-split planners use different subgoal sets (nested prefixes vs disjoint random parts) on the same evaluation pairs; the random discovery uses its own random tasks. The oracle has more information and is a ceiling, not a peer. |
| 6 | Held out: 10 worlds, 3 task seeds, 8 tasks at depth 8; prefix discovery uses depths 2..5; random-task discovery is a different task family (random starts/goals). No `test`, no new world family. |
| 7 | Per-world discovery cost and per-(world, seed, planner) rows are in the run JSON; the table pools 240 evaluation pairs. Failures are budget hits, not timeouts. These are task seeds, not model seeds. |
| 8 | Not applicable: no residents and no episode resets. Discovery is one pass per world for each source; the costs and library sizes are reported. |
| 9 | Next: a task family where the simpler tasks do not mirror the hard task's goal parts; the goal-split baseline stays the control. A budget/horizon change would need a flat floor that no longer holds. |

## Results on `val` (10 worlds, 8 tasks, 3 seeds; 240 tasks per planner; B = 128)

| planner | solved | nodes/task | ms/task |
|---|---|---|---|
| flat forward | 4/240 (1.7 %) | 127.4 | 1.01 |
| flat backward | 0/240 (0.0 %) | 128.0 | 1.07 |
| prefix discovery | 85/240 (35.4 %) | 115.2 | 1.19 |
| goal-split (no discovery, random order) | 77/240 (32.1 %) | 110.8 | 0.94 |
| random-task discovery | 5/240 (2.1 %) | 127.3 | 1.14 |
| oracle (true states) | 240/240 (100 %) | 20.4 | 0.35 |

Discovery costs: prefix 320 tasks, 241 solved (75.3 %), 65.4 nodes/task, 0.62 ms/task, 745
applications, 39 candidates, 36 conditions; random-task 320 tasks, 319 solved (99.7 %), 5.4
nodes/task, 0.07 ms/task, 465 applications, 121 candidates, 22 conditions (mostly one literal).
The prefix library is 3-4 nested conditions per world; the random-task library is 1-4 single
literals per world.

## What it shows and what it does not

- **Flat floor.** Forward solves 4/240 (1.7 %) and backward 0/240, both at the node limit; B = 128
  still meets the precondition, so no budget or horizon change was needed.
- **Goal split already explains the gain.** The no-discovery goal-split control solves 77/240
  (32.1 %) at 110.8 nodes/task; the prefix discovery solves 85/240 (35.4 %). The 8/240 (3.3 points)
  difference is below 0.2, so it is **inconclusive**: this table does not show that discovered
  subgoals add anything over splitting the goal.
- **Discovery from other tasks is at the flat floor.** Random-start/random-goal discovery solves
  5/240 (2.1 %) against flat forward 4/240 (1.7 %); the 0.4-point difference is below 0.2, so it is
  **inconclusive** and the general discovery mechanism is not supported.
- **Same pairs, different subgoals.** Prefix and goal-split are scored on the same evaluation
  start/goal pairs, but with different subgoal sets (nested prefixes vs disjoint random parts);
  the table does not separate the order from the particular parts. Only the evaluation pairs are
  shared; the prefix discovery tasks are the crafted depth 2..5 tasks, not those pairs.
- **Ceiling.** True state waypoints solve 240/240 at 20 nodes. The gap to the best hierarchical
  planner is consistent with the hypothesis that literal conditions are too weak; the oracle also
  uses denser information (full states), so this is a hypothesis, not an isolated effect.
- **Not shown.** No mechanism, general intelligence, `test` or architecture ranking; one world
  family, one horizon, one budget, ideal rules, no learned model. The four forward successes are
  near the limit; a different seed or task set moves them. The prefix tasks are crafted and the
  random tasks are easy; the goal-split uses the goal item, which the resident sees.
- **Cost.** Prefix discovery is 320 short tasks and 0.62 ms/task; random-task discovery 0.07
  ms/task; both are paid once per world. The table and the controls total about 2 s CPU.

## Next

Repeat on a task family where the simpler tasks do not mirror the hard task's goal parts, and keep
the goal-split and random-task controls. If the prefix gain disappears there, the resident needs
goal decomposition, not discovery; if it survives, the discovery rule has a real transfer effect.
A learned state abstraction is the next representation to try; the true-state oracle is its ceiling.
