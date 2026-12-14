# S6 screening: transfer between partially shared worlds

`val` screening, not citable. Run 2026-12-14, branch `task/s6transfer`, commit `local`, `dirty: yes`,
image `python:3.13.18-slim` (Python 3.13.18). Record: [manifest](../results/skill/s6-transfer-val-manifest.txt);
raw JSON in the git-ignored `lab/runs/`.

## Design

A is `world("val", index)`. B keeps A's rules and replaces exactly `k` operations (`k = 0, 2, 4, 8`);
for `0 < k < 8` a replacement keeps the target bit and changes condition/value; `k = 8` is an
independent world with coincidental matches replaced, so no operation is shared. `k` and the changed
list never reach an agent. Both agents are `ModelAgent`: `scratch` observes B only; `transfer` observes
128 A pairs then the same B pairs. B experience is 8-64 pairs (a prefix), so transfer has 136-192 real
experiences. After practice the agent is frozen: deep-copied per task, no test observations. Depth 4;
starts are outside both A and B practice and every bit is a rule target. 30 worlds, seeds 0-2, same tasks.

## Research validity (before)

| # | Answer |
|---|---|
| 0-1 | New knowledge: does a prior from A reduce B experience when B shares 6 or 4 operations, and when does it hurt? Supports per-world frozen shares and costs, not a mechanism, general intelligence or `test`. |
| 2-3 | Agents see items, operations and results only; `k` is not an input and starts are outside both practice sets. The strong control is the same model from scratch; S0/S1 screens cover random and the other agents. |
| 4-7 | B 8-64 and `k` 0/2/4/8. `k = 0` is the ceiling/correctness condition, `k = 8` a floor; both are marked. Same observations, order, tasks, seeds and planner budget; only the A block differs and its cost is reported. Held out: starts outside both practices and world instances; one family; only `val`, no `test`. Per-seed rows are in the JSON. |
| 8-9 | No residents or episode resets; cost is observe/build and planning CPU of this run. Next: if transfer leads at `k = 2` and trails at `k = 8`, raise B experience until the curves meet. |

## Results on `val` (frozen median; 3 seeds, 30 worlds, 120 tasks per cell)

Each cell is `scratch/transfer`; `A+B` is transfer's real experience count; all 4 tasks per world exist.

| k | B=8 | B=16 | B=32 | B=48 | B=64 | A+B |
|---|---|---|---|---|---|---|
| 0 | 0.042/1.000 | 0.108/1.000 | 0.433/1.000 | 0.792/1.000 | 0.967/1.000 | 136-192 |
| 2 | 0.033/0.642 | 0.067/0.658 | 0.333/0.683 | 0.650/0.717 | 0.883/0.767 | 136-192 |
| 4 | 0.058/0.308 | 0.117/0.333 | 0.458/0.375 | 0.833/0.442 | 0.942/0.558 | 136-192 |
| 8 | 0.025/0.000 | 0.117/0.000 | 0.433/0.000 | 0.742/0.017 | 0.942/0.033 | 136-192 |

Costs over B=8-64, `s/t`: observe 0.8-5.6/11.4-16.3 ms and build 2.3-64.8/109.9-365.2 ms per 30 worlds;
plan solved/unsolved 1.0-3.0/0.8-9.1 and 2.5-13.0/6.8-21.0 ms per task; nodes solved/unsolved
39-143/27-296 and 103-506/258-679.

## What it shows and what it does not

- `k = 0`: transfer solves 1.000 from 8 B pairs (A fully determines B), a ceiling and correctness
  condition; scratch needs 64 pairs for 0.967.
- `k = 2`: transfer leads at 8-48 B pairs (0.642 vs 0.033; 0.658 vs 0.067; 0.683 vs 0.333; 0.717 vs
  0.650) and trails at 64 (0.767 vs 0.883): the stale rules cap it near 0.77.
- `k = 4`: transfer helps at 8/16 (0.308/0.333 vs 0.058/0.117); scratch passes at 32 and reaches
  0.942 at 64 against 0.558.
- `k = 8`: transfer stays at 0.000-0.033 and hurts; at 64 scratch is 0.942 against 0.033. The harmful
  prior costs 18-21 ms and 579-679 nodes on unsolved tasks against 2.6-8.7 ms and 104-341; build
  grows to 182-365 ms against 2.3-63 ms. The correct prior is not free either: build ~110 ms at k=0.
- Not shown: one model, one depth, one A size, one family; no mechanism or architecture ranking.
  Exact item memory from A is excluded from starts, but remains in the model. k=0 ceiling and k=8 floor
  cannot rank. CPU is from one container run; solved-task costs are noisy where few tasks solve.
- Next: `k = 4`, A experience 16/32/64 and B 8/16/32, to locate the crossover.

## Research validity (after)

Points 0-2 hold: frozen separates transfer from in-test learning and `k` never reaches the agent.
3-5: the from-scratch model is the strong control, the A block the only difference; ceilings and
floors are marked. 6-8: only `val`, one family, per-seed rows in the JSON, no resident. 9: next test.
