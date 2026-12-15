# W12 screening: context memory with accumulated evidence, W1 + W2

`val` screening, not citable. Run 2026-12-14, branch `task/w12`, commit `local`, `dirty: yes`, image `python:3.13.18-slim` (Python 3.13.18), about 166 s in the gate container. Raw JSON stays in the git-ignored `lab/runs/`; command and seeds are in the [manifest](../results/skill/w12-evidence-val-manifest.txt).

## Design

A is `world("val", i)`, B is `target_world("val", i, 4)` (`k = 4`); noise is W2's failure (an action returns its item unchanged with probability `e`). Chosen before the run: `e = 0, 0.2, 0.35` (between W2's `.25` and `.4`, not at a prediction ceiling or floor) and `EVIDENCE = 4`. The shared stream per `(world, scenario, e)` has 64 practice pairs repeated 8 times in each of `A1`, `B`, `A2` (512 experiences per phase, shuffled per phase), then phase `N`: 64 new practice pairs (the second half of the practice items) repeated twice (128 experiences), unseen before. `steady` is A -> A -> A and every context or switch there is false; `change` is A -> B -> A -> N. Fresh probes are 64 pairs on the 128 non-practice items, never observed; probes and frozen tasks use true rules.
Agents: `evidence` (W1 `ContextAgent` where one pair must contradict its stored result 4 times before a context opens or is restored; an agreeing observation resets the pair counter), `majority` (W2 counters, ties newest), `overwrite` (last result wins, `ModelAgent`), `context` (W1 `ContextAgent` unchanged, wrapped only to count switches), `ideal` (true rules of the checked world, ceiling). 12 worlds, seeds 0-2, 4 tasks per world, depth 4, at most 8 applications, chunks 32/64/128/256/384/512 per phase.
Metrics: extra contexts (`contexts - 1`) and switches in `steady`; prediction on A and current pairs; experiences in `A2` to reach median 0.8; current B accuracy and A tasks solved in B; fresh-probe accuracy before/after `N`; frozen task rates; learn CPU mean/max, max single observe; held contexts, pairs, counters and log.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | Value: does requiring evidence before a context switch remove W1's noise collapse without losing A recovery, and what does pair memory hide versus fresh knowledge? Supports this family and costs, not a mechanism or `test`. |
| 2-3 | No `e`, scenario, change or label reaches agents; streams are identical across variants and seeds; fresh probes are outside practice and never observed; `ideal` is the ceiling. Controls: majority, overwrite, W1 unchanged. |
| 4-7 | `e = 0` correctness; `e = 0.2/0.35` between W2's ceiling and task floor; `ideal` marked. Same pairs, order, observations, tasks, seeds and planner budget. Held out: 12 worlds, starts outside practice, unseen items and pairs, `val` only; rows and curves in JSON. |
| 8-9 | No episode resets; cost is experiences, learn CPU mean/max and held state. Next: discriminate evidence from majority/window at the task floor. |

## Results on `val` (medians of 36 world-seed runs)

Steady A -> A -> A (`e = 0` is 0/0 for every learner; `ideal` always one context):

| e | agent | extra contexts med/max | switches med/max |
|---|---|---|---|
| .2 | evidence | 2/2 | 8/10 |
| .2 | context (W1) | 15.5/21 | 158/211 |
| .2 | majority / overwrite | 0/0 | 0/0 |
| .35 | evidence | 2/3 | 6/8 |
| .35 | context (W1) | 13.5/18 | 217.5/310 |
| .35 | majority / overwrite | 0/0 | 0/0 |

Change A -> B -> A -> N (`pred A` = A pairs at A2 end; `fresh` before/after N; `exp A2` = first A2 chunk reaching 0.8, total = 1024 + it; `B cur/ret` = current B accuracy at B end / A tasks solved in B; `tasks` = B end / A2 end / N end; `ideal` is 1.000 in every cell):

| e | agent | pred A | fresh before/after | B cur/ret | tasks B/A/N | exp A2 |
|---|---|---|---|---|---|---|
| 0 | evidence | 1.000 | 1.000/1.000 | 1.000/.250 | 1/1/1 | 128 |
| 0 | majority/overwrite/context | 1.000 | 1.000/1.000 | 1.000/.250 | 1/1/1 | 32 |
| .2 | evidence | .891 | .734/.852 | .836/.125 | .25/.50/.75 | 64 |
| .2 | majority | .969 | .883/.906 | .891/.250 | .50/1.00/1.00 | 32 |
| .2 | overwrite | .922 | .813/.883 | .906/.250 | .50/.50/.75 | 64 |
| .2 | context | .766 | .664/.570 | .727/0 | .25/.25/0 | 32 |
| .35 | evidence | .813 | .633/.758 | .719/.250 | 0/.25/.50 | 256 |
| .35 | majority | .852 | .750/.789 | .820/.250 | 0/.25/.25 | 64 |
| .35 | overwrite | .820 | .625/.773 | .852/0 | .25/0/.25 | 128 |
| .35 | context | .773 | .594/.367 | .609/0 | 0/0/0 | >512 |

Cost over change runs (learn ms mean/max, max single observe in us, pairs and log held at end; `majority` holds 128 extra counters, `ideal` learns in 1.4 ms):

| e | agent | learn ms mean/max | step us max | pairs | log |
|---|---|---|---|---|---|
| 0 | evidence / context | 6.77/7.85 - 6.20/7.20 | 1678-1794 | 146.5 | 1620-1664 |
| .2 | evidence | 7.87/10.59 | 2287 | 228 | 1400.5 |
| .2 | majority / overwrite | 7.36/9.71 - 4.00/5.10 | 110-442 | 128 | 0 |
| .2 | context | 46.68/63.77 | 1842 | 553 | 1664 |
| .35 | evidence | 8.31/11.73 | 1762 | 233 | 1350.5 |
| .35 | majority / overwrite | 7.23/9.00 - 3.95/4.68 | 111-121 | 128 | 0 |
| .35 | context | 57.76/105.49 | 1589 | 546 | 1664 |

## What it shows and what it does not

- Evidence accumulation removes W1's noise collapse: at `.2/.35` steady it keeps median 2 extra contexts and 8/6 switches against W1's 15.5/13.5 extra contexts and 158/217.5 switches; at `e = 0` all keep one context and zero false switches.
- It is not free and not a win over simple controls: at `e = 0` returning to A takes 128 A2 experiences against 32 for majority/overwrite/context. At `.2` and `.35` evidence is behind majority on pred A (.891 vs .969; .813 vs .852) and fresh after N (.852 vs .906; .758 vs .789), but every prediction/fresh difference is below 0.2 and therefore inconclusive. Task cells are near floor at `.35` (mostly 0-.25) and majority reaches 1.000 on A2/N tasks at `.2`; those task comparisons cannot separate architectures.
- W1 context collapses under noise (14.5 contexts and 217.5 switches at `.35` steady, 17 and 242.5 in change; fresh drops .594 -> .367, tasks 0 and never recovers 0.8), so evidence fixes the W1-specific failure but majority/overwrite already avoid it with less state and CPU. Evidence holds ~228 pairs and a 1.4k log and learns at 7.9-8.3 ms mean against overwrite 4.0 ms; W1 context learns at 47-58 ms.
- Fresh probes separate pair memory from knowledge: at `.2` evidence predicts A pairs at .891 but fresh at .852 after N (.734 before); W1 context is .766 seen vs .570 fresh; majority is .969 seen / .906 fresh and overwrite .922 / .883.
- Not shown: one family, `k = 4`, one depth (4), one pair schedule, one no-op noise model, `val` only, 12 worlds and 3 seeds. No `test` split, resident or architecture ranking. Reviewer other than the implementer is still required.

## Research validity (after)

0-1: the screening answers on this family that evidence rescues W1 context from noise but does not beat majority/overwrite; it does not show a mechanism or general intelligence. 2-3: streams are shared and pre-generated, labels never reach agents, probes/tasks use true rules, ideal is the ceiling; majority/overwrite/W1 are strong controls. 4-5: `e=.2/.35` avoid a prediction ceiling/floor but tasks hit the floor at `.35` and majority hits the ceiling at `.2`; fairness is same stream/budget, `EVIDENCE=4` fixed before the run. 6-7: held out only new worlds, starts, items and fresh pairs in one family; per-run rows and curves are in raw JSON, timings are one container run. 8: no residents; experiences, CPU and memory are separate. 9: the smallest discriminating test is an `e = .25` point with window/majority and evidence at matched task budgets, plus a larger EV threshold sweep chosen before the run.
