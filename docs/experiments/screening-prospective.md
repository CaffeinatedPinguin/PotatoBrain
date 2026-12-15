# Prospective needs pilot (pg1): subgoals, preparation, unfinished intentions

`val` screening, not citable. Run 2026-12-15 (review-fix r2 rerun), commit `local`, dirty, image
`python:3.13.18-slim` (Python 3.13.18), 51.69 s process CPU inside the test-suite container
(timing under shared load, not citable). Command, settings, seeds and limits:
[manifest](../results/skill/prospective-val-manifest.txt); raw JSON stays in git-ignored
`lab/runs/`.

## Design (before the run)

**Question.** On the N1 two-needs S0 world, can one resident (a) derive subgoals and paths from
predicted consequences, (b) prepare for the next need before urgency, (c) keep unfinished
intentions across interruptions and resume them, and (d) think in the background within a per-tick
CPU/node budget, and does that improve need survival over reactive planning at a fair cost?

**What is new compared with existing experiments.** N1 (`lab/skill_needs.py`) treats plans as free
and complete (`PlanCache.path` computes full refill paths on demand) and compares only need choice.
p1/p1b/p1c (`lab/skill_thinking.py`) compare per-decision budgets and resumable search against one
goal, not two decaying needs, preparation or background thinking. I0 (`lab/skill_i0.py`) shares a
per-tick budget over planning paths but has no prospective intentions/background preparation or
breaks; SAVE-1 (`lab/skill_save.py`) stores suspended plans across save/resume, not in-life
interruptions. This is the first task asking whether consequence-derived subgoals, preparation of a
future need's plan and prospective memory across breaks pay for their planning cost.

**Sources read (facts used).**
- McDaniel & Einstein (2007), *Prospective memory: an overview and synthesis of an emerging field*,
  and McDaniel et al. (2004) on delayed execution of intentions, read through
  <https://en.wikipedia.org/wiki/Prospective_memory>: prospective memory is remembering to perform
  a planned action/intention at a future point; delayed-execute tasks are hurt by delays or
  interruptions, while reminders can remove the interruption cost.
- Gollwitzer (1999), *Implementation intentions: Strong effects of simple plans*, American
  Psychologist 54, 493-503, read through <https://en.wikipedia.org/wiki/Implementation_intention>:
  if-then plans specify when/where/how and link a future cue to the intended response.
- Zilberstein (1996), *Using Anytime Algorithms in Intelligent Systems*, AI Magazine 17(3), 73-83,
  read through <https://en.wikipedia.org/wiki/Anytime_algorithm>: interruptible algorithms can
  stop with a partial result and continue later from where they left off.
- Sutton (1991), Dyna, read through the model-based section of
  <https://en.wikipedia.org/wiki/Reinforcement_learning> (the original PDF could not be fetched as
  text): a learned model supplies simulated/modelled transitions in addition to real experience.
  Only this summary was read; no claim beyond it is made.

**One mechanism selected.** `lab/skill_prospective.py` reuses the S0 world, `needs_task`, `select_need`
and a frozen `FeatureModelAgent` trained on the same 96-pair practice stream. A resumable
`RefillPlanner` does bounded two-stage BFS from predicted consequences. The need refill semantics
supplies the two stage conditions (leave need bit 0, return it to 1); the intermediate subgoal state
and both paths are chosen from the predictor's consequences, not hardcoded as a state. The resident
keeps an `Intention` record (base item, resumable planner or remaining plan, expected next item).
Per tick it spends at most `BUDGET=16` expanded nodes: it thinks for the active need, executes one
ready plan step, and uses leftover budget to prepare the other need's refill plan from the predicted
end state of the current plan (background thinking). Target need choice is level-only (`greedy`:
lower level, ties to need 0); prepared plan length is not used for choice, and a prepared plan is
adopted only when its need is selected and its base equals the current item. Seeded breaks (offset
8-15, period 20/24/28, length 2/3) are other-activity blocks shared by all variants for a
`(world, seed)`. With prospective memory (`prospective`, `random_prep`) unfinished plans/searches
survive breaks and thinking continues during them; `no_pm` forgets old intentions at break start and
plans fresh during the break with the same budget (memory-only ablation in opportunity, restart from
scratch); `reactive` plans only when a need level is `<= URGENT=2` and does not prepare; `random_prep`
picks a random background target need; `current` is the existing N1 `plan` policy with eager
`PlanCache` (unbounded planning per decision, no preparation/prospective memory), the strong control;
`ceiling` is a marked exact true-rules finite-horizon DP over the full operation set with the same
decay, refill, horizon and break schedule (6400 states x 120 ticks x 8 operations, verified against
brute force), privileged and not resident-reachable.

**Review-fix r2 changes (before this rerun).** (1) Replaced the old true-rules eager `ceiling` with
the exact DP ceiling above and removed the claims that the task is not saturated or that the
mechanism is rejected; when gaps stay below 0.2 the result is reported as inconclusive
(floor/saturation). (2) Removed the dead partial plan-length branch in target choice; level-only
selection is documented and tested. (3) Narrowed the subgoal claim: need semantics supplies the
leave/return conditions, predictions select the intermediate state and paths. (4) Made `no_pm` a
memory-only ablation that can think fresh in breaks like the other preparation arms (same budget);
resumed intentions are counted only for memory-enabled arms. (5) Counted executed-action mismatches
in `current`, added exhaustive model mismatches (`128/61440`), and gave every row an explicit
`memory_unit` (`intention_cells`, `plan_cache_entries`, `not_applicable`) so memory counts in
different units are not compared as one column.

**Criteria fixed before running (and kept for the r2 rerun).** Settings: `MAX_LEVEL=4`, `TICKS=120`,
`PRACTICE=96`, `BUDGET=16`, `URGENT=2`, 30 `val` worlds, seeds 0-2. Primary outcomes: `alive` share
and need `failures`; secondary: preparation cost (`prep_nodes`, `prep_ticks`, `prep_cpu_us`),
recovery after breaks (`recovery_ticks`, `recovery_nodes`, `resumed_intentions`), adoption of
prepared intentions, per-tick CPU/nodes, memory cells with units, and separate
experiences/replays/updates. Selection rule: any difference below 0.2 is inconclusive; if the
ceiling and controls do not separate by 0.2, report inconclusive floor/saturation, not a rejection;
a negative result is valid; `val` only, `test` and `train` refused.

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Value: separates bounded consequence-derived planning, preparation, and prospective memory on decaying needs, which existing N1/p1/I0 experiments do not test; cost is 30 worlds x 3 seeds x 6 variants, ~52 s CPU, below a broad sweep. |
| 1 | Claim if positive would be that bounded background preparation and kept intentions improve need survival/failures over reactive planning at reported cost. It would not show general intelligence, planning optimality, or transfer to new task families. |
| 2 | Shortcuts/leakage: the resident sees item, levels and predicted consequences, never world rules; breaks/rules are not given. `ceiling` alone gets true rules and is marked. Controls expose shortcuts: `reactive` checks whether urgency-only planning already suffices; `random_prep` checks whether any background compute helps; `no_pm` isolates memory with equal break thinking; `current` checks a strong unbounded planner. |
| 3 | Controls: reactive (no preparation/PM), random preparation target, no-PM with equal break thinking, existing N1 eager planner as strong control, and marked exact true-rules DP ceiling. All learned arms share world, task, practice stream, frozen model, action set, ticks, breaks and seeds. |
| 4 | Ceiling/floor: `ceiling` is the exact full-information DP with the same breaks/dynamics, not the constrained eager policy; if ceiling and reactive/current do not separate by 0.2 (or all arms cluster), the result is inconclusive (floor/saturation), not a rejection or architecture choice. |
| 5 | Fair comparison: same information, action set, worlds, breaks and practice; `prospective`/`random_prep`/`no_pm`/`reactive` share the 16-node per-tick cap; `current` intentionally has unbounded eager planning as strong control. Experiences (96 practice + life actions), replays/updates (0, frozen), memory cells with units and CPU are reported apart. |
| 6 | Generalization: held out are `val` worlds 0-29 only, new seeds 0-2 for break schedules/random preparation; one task family, one budget/level/ticks/break distribution. No `test`, no new task family. |
| 7 | Outcomes: per-world/per-seed rows in JSON, per-seed means and ranges in this document; no timeouts; deterministic arms repeat across seeds except seeded breaks/random target. |
| 8 | Lifelong cost: one 120-tick uninterrupted episode per world/seed with a frozen model (no episode resets inside); cost includes preparation nodes/ticks/CPU, total CPU/tick, memory cells with units and practice experiences; no model learning/replay during life. |
| 9 | Next test if inconclusive: raise discriminating difficulty (e.g. smaller per-tick budget or shorter deadline/longer required plan) until the exact ceiling and bounded arms separate by >=0.2 without ceiling/floor saturation, pre-registered on `val`; keep the same controls. |

## Results on `val` (30 worlds, seeds 0-2, 120 ticks; 90 runs per variant)

Per-seed rows are means over the 30 worlds; summary values are medians over the three seeds unless
the row says range over all 90 runs. `alive` is the share of ticks with both need levels above 0;
`failures` counts a need reaching 0; `refills` counts refills. Costs are reported separately:
`prep_nodes`/`prep_ticks` are background preparation nodes/ticks, `adopted` counts prepared
intentions adopted, `resumed`/`forgotten` count break resumptions/forgotten old intentions,
`recov_nodes` counts post-break planning nodes before the next action, `cpu/tick` is total decision
CPU, `mem_max` is maximum stored memory in its row's unit (`intention_cells` for resident arms,
`plan_cache_entries` for `current`, `not_applicable` for the offline DP ceiling); these memory units
are not directly comparable across variants. The packed `ceiling` value comes from the exact DP
(privileged, no resident CPU or memory); its listed actions/failures/refills come from rolling out
the optimal policy on the same breaks.

| variant | alive (range) | failures | refills | prep_nodes | prep_ticks | prep_us | adopted | resumed | forgotten | recov_nodes | nodes/tick | cpu_us/tick | mem_max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reactive | 0.4139 (0.1583-0.4917) | 49.93 | 52.33 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 2.63 | 3.83 | 1.074 | 37.77 | 4.93 |
| random_prep | 0.4067 (0.1583-0.4833) | 51.47 | 52.97 | 115.6 | 52.83 | 3055.7 | 28.13 | 2.20 | 0.0 | 0.0 | 1.479 | 54.80 | 8.77 |
| no_pm | 0.4067 (0.1583-0.4833) | 51.50 | 53.00 | 129.8 | 55.53 | 3596.9 | 49.43 | 0.0 | 7.00 | 0.0 | 1.180 | 47.29 | 8.67 |
| prospective | 0.4067 (0.1583-0.4833) | 51.50 | 53.00 | 122.6 | 52.40 | 3421.6 | 51.33 | 2.00 | 0.0 | 0.0 | 1.071 | 44.50 | 8.67 |
| current (strong N1) | 0.4267 (0.0250-0.4917) | 44.27 | 50.03 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.311 | 15.70 | 9.07 |
| ceiling (marked exact DP) | 0.4547 (0.1750-0.4917) | 28.07 | 52.37 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 (N/A) | 0.0 (N/A) | 0 (N/A) |

Per-seed rows (means over worlds; `life_exp` equals life experiences/actions):

| variant | seed | alive | failures | prep_nodes | adopted | resumed | forgotten | recov_nodes | cpu_us/tick | mem_max | life_exp |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reactive | 0 | 0.4208 | 50.00 | 0.0 | 0.0 | 0.0 | 2.63 | 4.00 | 37.90 | 4.93 | 107.20 |
| reactive | 1 | 0.4111 | 49.63 | 0.0 | 0.0 | 0.0 | 2.77 | 3.83 | 37.77 | 4.93 | 105.70 |
| reactive | 2 | 0.4139 | 49.93 | 0.0 | 0.0 | 0.0 | 2.30 | 3.57 | 37.60 | 4.93 | 106.53 |
| random_prep | 0 | 0.4133 | 51.70 | 118.1 | 28.23 | 1.80 | 0.0 | 0.0 | 54.80 | 8.73 | 108.23 |
| random_prep | 1 | 0.4047 | 50.90 | 114.9 | 28.13 | 2.27 | 0.0 | 0.0 | 53.61 | 8.77 | 106.70 |
| random_prep | 2 | 0.4067 | 51.47 | 115.6 | 23.90 | 2.20 | 0.0 | 0.0 | 56.25 | 8.77 | 107.53 |
| no_pm | 0 | 0.4133 | 51.70 | 129.8 | 49.77 | 0.0 | 6.53 | 0.0 | 47.29 | 8.63 | 108.23 |
| no_pm | 1 | 0.4047 | 50.93 | 129.8 | 49.43 | 0.0 | 7.47 | 0.0 | 46.59 | 8.67 | 106.73 |
| no_pm | 2 | 0.4067 | 51.50 | 129.7 | 49.30 | 0.0 | 7.00 | 0.0 | 47.73 | 8.70 | 107.57 |
| prospective | 0 | 0.4133 | 51.70 | 123.5 | 51.80 | 1.80 | 0.0 | 0.0 | 44.50 | 8.63 | 108.23 |
| prospective | 1 | 0.4047 | 50.93 | 122.1 | 50.80 | 2.43 | 0.0 | 0.0 | 43.89 | 8.67 | 106.73 |
| prospective | 2 | 0.4067 | 51.50 | 122.6 | 51.33 | 2.00 | 0.0 | 0.0 | 44.66 | 8.70 | 107.57 |
| current | 0 | 0.4325 | 44.53 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 15.70 | 9.07 | 108.23 |
| current | 1 | 0.4211 | 44.27 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 15.47 | 8.93 | 106.73 |
| current | 2 | 0.4267 | 44.23 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 16.01 | 9.07 | 107.57 |
| ceiling | 0 | 0.4569 | 28.00 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 108.23 |
| ceiling | 1 | 0.4517 | 28.07 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 106.73 |
| ceiling | 2 | 0.4547 | 28.13 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 107.57 |

Separate accounting: every learned arm has `practice_experiences=96` (`ceiling=0`), `life_experiences`
= `actions` (median 107.57 over 90 runs; reactive 106.53), `replays=0`, `updates=0` because the model
is frozen after practice (no life updates/replays); prepared/resumed intentions are counted
separately. Executed-action `mismatches` are measured and are 0 for all resident arms and for
`current` on these runs; exhaustive model prediction mismatch over all item-operation pairs is
128/61440 (the model is not exact globally; `ceiling` uses true rules and has no model prediction,
so its mismatch field is N/A/0 by construction). `subgoals` median: reactive 99.4, prospective 99.4,
no_pm 110.2, random_prep 148.1 (current/ceiling 0, eager path/DP).

## What it shows and what it does not

- **Inconclusive due to floor/saturation, not a rejection.** All learned arms lie in 0.4067-0.4267;
  the exact full-information DP ceiling is 0.4547. `ceiling - current = 0.0281`,
  `ceiling - reactive = 0.0408`, `current - prospective = 0.0200`,
  `prospective - reactive = -0.0072`, `prospective - no_pm = 0.0`,
  `prospective - random_prep = 0.0`. Every gap is below 0.2, so no arm is selected and this pilot
  does not reject the prospective mechanism; it is inconclusive because the arms are clustered and
  below the 0.2 resolution threshold. We make no claim that the task is "not saturated".
- **The mechanisms operated as designed.** Bounded subgoals/paths were derived from predictions;
  prospective adopted 51.3 prepared intentions vs 28.1 for random_prep and 0 for reactive;
  preparation cost 122.6 nodes / 52.4 ticks / ~3422 us prep CPU (non-citable timing). With no_pm
  isolated to memory plus fresh break thinking, it forgot 7.0 old intentions and resumed 0, while
  prospective resumed 2.0; no_pm spent more planning nodes in total (141.6 vs 128.5 and prep nodes
  129.8 vs 122.6) to replan from scratch, yet post-break `recov_nodes` is 0 for both because break
  thinking lets no_pm replan before the break ends. Alive stayed 0.4067 in both; preparation and
  memory preservation did not translate into survival at this budget/level.
- **Ceiling and model.** The exact DP ceiling (alive 0.4547, failures 28.07) is above `current`
  (0.4267, 44.27), but the 0.0281 gap is still below 0.2 and the ceiling itself is below 1.0, so the
  comparison remains inconclusive (floor/saturation). The frozen model has 128/61440 exhaustive
  prediction mismatches yet 0 measured executed-action mismatches in resident/current, showing the
  model is not exact globally but produced no executed mismatch here. `current` has lower CPU/tick
  (15.70 vs 44.50 for prospective) because it plans eagerly without the per-tick cap; it is a strong
  control, not a budget-matched resident.
- **Failures, cost, memory.** Prospective has more failures (51.5) than current (44.3) and reactive
  (49.9), while spending background compute (122.6 prep nodes, 52.4 prep ticks), about 44.50 us/tick
  vs 37.77 reactive and 15.70 current; memory cells max 8.67 (intention_cells) vs 4.93 reactive and
  9.07 (plan_cache_entries) current — different units, not directly comparable. Timing is measured
  in the test container under shared load and is not citable.
- **What is not shown.** One S0 needs family, 30 val worlds, 3 seeds, one level/tick/practice/
  budget/break distribution, frozen model with no learning/replay in life, no new task family, no
  test run. This inconclusive val pilot does not reject prospective mechanisms in general.
- **Decision.** Inconclusive (floor/saturation); do not select or reject this mechanism for M1.5
  integration from this pilot. Next smallest discriminating test: pre-register a harder family
  (for example tighter budget or shorter deadline/longer forced refill chains) where the exact
  ceiling and bounded arms separate by >=0.2 without ceiling/floor saturation, then repeat the same
  controls (reactive, random_prep, no_pm with equal break thinking, current, exact ceiling).

## Research validity (after)

0-2 hold: per-seed rows and ranges are reported, the resident uses only observations/predictions,
the only true-rule agent is the marked exact DP ceiling; inconclusive floor/saturation is reported
without over-claiming. 3-5: controls share worlds/stream/action set/seeds/breaks; `current` is a
strong unbounded control, the exact ceiling is true-rule full-action DP, costs are separated, memory
units are explicit, executed mismatches measured and exhaustive model mismatches reported; timing
is not citable. 6-9: only `val` and one family/seeds were used; per-seed outcomes and no timeouts
are recorded; cost and lifelong limits are stated; the next smallest discriminating test is fixed
above.
