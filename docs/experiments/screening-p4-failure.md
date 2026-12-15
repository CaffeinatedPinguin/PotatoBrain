# P4 screening: is a memory of failed plans worth its size?

`val` screening for the decision whether a resident keeps a failure memory; not citable. Run
2026-12-14, commit `local` (uncommitted), dirty, image `python:3.13.18-slim`, Python 3.13.18;
command in the [manifest](../results/skill/p4-failure-val-manifest.txt), raw JSON in
`lab/runs/p4-failure-val.json` (git-ignored).

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_failure --out lab/runs/p4-failure-val.json \
  --commit local --dirty yes --image python:3.13.18-slim
```

## Design

`ModelAgent` (feature model plus BFS, `MAX_NODES = 256`) gets practice pairs, then four verified
depth-4 tasks per world, at most 8 applications, learning during the test. A separate base
`ModelAgent` is fed the same observations; its prediction at each executed step defines errors.

- `replan` (a): observe and replan.
- `general` (c): count failures and confirmations per `(operation, predicted flip pattern)`; withhold
  only while failures outnumber confirmations, so a confirmation lifts it.
- `ideal` (d): true rules, the no-model-error control.
- A failed-pair memory (b) would duplicate the exact table, so it is not run.

An error is a base prediction that differs from the observed result; repeats are the same operation
and predicted/actual flip patterns at different states. `suppressed` counts withheld `general`
predictions the base made; `suppressed_correct` how many the base would have got right (invisible to
the agent).

## Research validity (before)

| # | Answer |
|---|---|
| 0 | Does a non-destructive failure memory add over observing? The code predicts (b) is a no-op; (c) is the counted variant. 30 worlds × 3 seeds × 4 practices × 3 variants is under 20 min. |
| 1 | Supports "here (c) changes solved by X at cost C and withholds S correct predictions"; not a mechanism, general intelligence, `test` or ranking. |
| 2 | Agents see only `(item, goal)` and observed transitions, never the rules; starts are outside practice. Exact pairs are experience, not leakage; the base model is an instrument; `ideal` is an oracle. |
| 3 | Controls: `ideal` (ceiling), `replan` (current), the base model (same error definition for all); (b) is the exact table by code. |
| 4 | Practice 0/8/16/32; `replan` 0.150-0.758 and `ideal` 1.000, so the cells are below the ceiling; 32 is closest to it. |
| 5 | Same worlds, tasks, practice, actions, seeds, node budget and learning protocol. The base model is attached to every variant; a suppression changes the trajectory, so decisions and nodes are reported. |
| 6 | Held out: 30 world instances and starts outside practice; one family; `val` only. |
| 7 | Per-seed rows over 30 worlds; the table gives median and min-max of three seeds. Errors and repeats are counted; no timeouts or curves. Seeds are agent seeds. |
| 8 | Not applicable: no residents or resets. Cost is failure entries and step/node counters, not summed with other components. |
| 9 | Next: stop for this family; a task-level or smarter memory is a different experiment. |

## Results on `val` (30 worlds, 4 tasks, median of 3 seeds)

`solved` over 120 tasks per seed; `exp/dec/nodes` over 30 worlds and one seed; `err/rep` are
base-model counts; `suppressed (correct)` is withheld count/correct share; `memory` is distinct entries.

| practice | replan solved (min-max) | general solved (min-max) | ideal | replan err/rep | general err/rep | general suppressed (correct) | replan exp/dec/nodes | general exp/dec/nodes | general memory |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.150 (0.133-0.233) | 0.117 (0.092-0.167) | 1.000 | 201/27 | 213/26 | 44 (28) | 918/918/19967 | 929/929/17114 | 319 |
| 8 | 0.333 (0.267-0.333) | 0.208 (0.167-0.308) | 1.000 | 273/47 | 282/48 | 105 (63) | 1100/860/27069 | 1136/896/19085 | 376 |
| 16 | 0.400 (0.383-0.433) | 0.250 (0.250-0.333) | 1.000 | 209/24 | 214/20 | 88 (75) | 1305/825/30350 | 1358/878/23520 | 374 |
| 32 | 0.758 (0.733-0.783) | 0.583 (0.542-0.625) | 1.000 | 65/2 | 74/1 | 19 (17) | 1605/645/20611 | 1688/728/29056 | 326 |

`ideal` is 1.000; its base model errs 0/162/140/68 and repeats 0/47/29/3 on the oracle path, so only
its solved rate is the control. `replan` and `ideal` have 0 failure entries and 0 suppressed by
construction; `repeated` is measured, not zero by construction.

## Research validity (after)

The run supports only the bounded claim in item 1. 0/1: the counted memory has a lower median at every
practice and withholds many correct predictions; this is not a mechanism, `test` or ranking result.
2/3: no variant reads the rules; exact pairs are experience; `ideal` 1.000 and `replan` 0.150-0.758
bound the cells, and the base model gives one error definition. 4/5: no ceiling or floor; same
worlds, tasks, practice, seeds and budget; the base model follows each trajectory, so decisions and
nodes are reported apart. 6/7: one family, 30 worlds, starts outside practice, per-seed rows in the
JSON. 8: no residents; cost is entries and step/node counters. 9: stop for this family; smarter or
task-level memory is not ruled out.

## What it shows and what it does not

- **The counted memory does not help.** Its median is lower at every practice (0.117 vs 0.150, 0.208 vs
  0.333, 0.250 vs 0.400, 0.583 vs 0.758); the seed ranges overlap at practice 0 and 8 and separate at 16
  and 32. It is non-destructive, not the old permanent ban.
- **Many withheld predictions were correct.** Median correct and median withheld: 28 and 44, 63 and 105,
  75 and 88, 17 and 19 (two separate medians, not a measured share).
- **Repeats of the variant are not measured.** `err/rep` count the base model on each trajectory,
  including steps `general` withheld, so they do not show whether the variant repeats fewer errors.
- Confirmations also count exact observed pairs, which weakens the suppression.
- **Cost.** More decisions at every practice (929/896/878/728 vs 918/860/825/645); nodes are lower at
  0/8/16 and higher at 32 (29,056 vs 20,611); memory 319-376 entries against 74-282 errors.
- **Regime.** `ideal` is 1.000; practice 8 is the most suppressed (105, 63 correct) and loses 0.125;
  at 32, 17 of 19 suppressed were correct.
- **Bound.** No mechanism, general intelligence, `test` or ranking; one family, depth 4, four tasks per
  world, `val` only; smarter, task-level or cross-task memory is not ruled out. For this family, depth
  and practice range, a resident does not need a failure memory.
