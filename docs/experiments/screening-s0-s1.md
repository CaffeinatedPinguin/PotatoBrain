# S0/S1 screening: composed skills and reusing experience

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

`val` screening for candidate selection, not an experiment entry and not citable; no number here is a result.
Run 2026-12-13, commit `6ae4360`, image `python:3.13.18-slim`, Python 3.13.18; the manifest's
`dirty: no` is declared, not a git check; the command records current `HEAD` and dirty state, so check out
`6f7c560` to reproduce (`6ae4360` is local and not published; `lab/` is identical at `6f7c560`); [archive](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/skill/s0s1-val-20261213.tar.xz) (`s0s1-val.json`, 30 worlds, 10 tasks, seeds 0-2).

```sh
DIRTY=unknown
if STATUS=$(git status --porcelain 2>/dev/null); then [ -z "$STATUS" ] && DIRTY=no || DIRTY=yes; fi
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13.18-slim \
  python -m lab.skill_eval --split val --worlds 30 --tasks 10 --depths 2,4,8 \
  --practice 0,32,128,512 --agents random,greedy,table,history,model --seeds 0,1,2 \
  --commit "$(git rev-parse HEAD)" --dirty "$DIRTY" \
  --image python:3.13.18-slim --out lab/runs/s0s1-val.json
```

## Research validity (after; no "before" was written)

The pilot started without the "before" review, so R1 stays open and the run stays a screening. Checklist:

| # | Answer |
|---|---|
| 0 | It tells us whether 3 seeds separate the candidates below the ceiling. At 128 practice and above, the ceiling, not the seed count, prevents separation of `model` from `history`, so a larger `val` matrix on this task is not worth the compute. |
| 1 | It would support "at 128 practice and above, `history` and `model` reach the `val` ceiling on this task"; it does not support a mechanism, general intelligence or `test` performance. |
| 2 | Agents see only `(item, goal)` and observed transitions, with no privileged fields. `greedy_true` is an oracle and solves 88.3% at depth 2; `hamming_equals_depth` is 100%/63.7%/3.0%, and at depth 2 it is 100% by construction (every shortest path flips the two differing bits). Depth 2 therefore tests no detour; depth 4 with a forced chain and a Hamming-increasing step is the intervention, while depth 8 has no forced-chain task here. |
| 3 | Controls are random, learned `greedy`, `table`, `history` and `model`; task checks add a random walk, `greedy_true` and `fixed_ops`. `history` is family-aware but partial. |
| 4 | There is a ceiling from 128 practice (`history` and `model` 1.0) and a floor at depth 8 practice 0 for random/table/greedy. Comparisons at the ceiling are inconclusive, not negative; the discriminating test raises depth and lowers practice. |
| 5 | Observations, practice pairs, action set and plan budget are equal. Priors are not: `history` knows the family, `model` gets object features, `table` gets neither; they are reported separately and not treated as one ranking. |
| 6 | Held out are the task starts outside the practice items and 10 tasks per world and depth; the rule family, operations and observation format are fixed. Only `val`; no new family, no `test`. |
| 7 | Per-seed rows are in the archive and the table shows median and min-max of 3 seeds. The archive has no learning curves or timeout records; unsolved tasks are only counted. Model seeds are not episode seeds. |
| 8 | Not applicable: there are no residents, no continual learning and no episode resets to study. Cost is recorded per act/observe and as peak RSS of this run, not summed with other components; deferred until a resident loop exists. |
| 9 | The task with chain = depth on every shortest path and a Hamming-increasing step has 0/300 support at depth 8 here. At depth 4, 8/300 tasks have min chain = depth and 109/300 have Hamming < depth, but the intersection is 0/300: all 8 forced-chain tasks have Hamming = depth. The test therefore needs another world or generator; depth 4 remains the only candidate. |

## Fraction solved on `val` (median and min-max of 3 seeds)

`history` is identical across seeds in every cell; its spread is zero. The archive reports 300 tasks per depth (30 worlds ×10) and 0 worlds without tasks.

| practice | depth | model | history | greedy | table |
|---|---|---|---|---|---|
| 0 | 2 | 0.340 (0.337-0.387) | 0.300 | 0.073 (0.063-0.097) | 0.070 (0.063-0.083) |
| 0 | 4 | 0.460 (0.437-0.493) | 0.540 | 0.023 (0.020-0.030) | 0.010 (0.007-0.023) |
| 0 | 8 | 0.627 (0.587-0.643) | 0.690 | 0.000 | 0.000 (0.000-0.007) |
| 32 | 2 | 0.817 (0.813-0.840) | 0.857 | 0.067 (0.060-0.093) | 0.067 (0.063-0.087) |
| 32 | 4 | 0.863 (0.860-0.863) | 0.867 | 0.033 (0.013-0.047) | 0.017 (0.003-0.017) |
| 32 | 8 | 0.920 (0.917-0.923) | 0.930 | 0.003 (0.000-0.010) | 0.003 (0.000-0.007) |
| 128 | 2 | 1.000 | 1.000 | 0.110 (0.107-0.120) | 0.090 (0.083-0.117) |
| 128 | 4 | 1.000 | 1.000 | 0.033 (0.033-0.057) | 0.030 (0.020-0.033) |
| 128 | 8 | 1.000 | 1.000 | 0.007 (0.000-0.013) | 0.010 (0.007-0.013) |
| 512 | 2 | 1.000 | 1.000 | 0.183 (0.140-0.213) | 0.180 (0.160-0.207) |
| 512 | 4 | 1.000 | 1.000 | 0.113 (0.107-0.117) | 0.097 (0.090-0.110) |
| 512 | 8 | 1.000 | 1.000 | 0.027 (0.020-0.030) | 0.090 (0.070-0.103) |

`random` medians are 0.050, 0.003 and 0.000 at depths 2, 4 and 8 (largest seed 0.063); task controls
solve `random_walk_control` 0.057/0.003/0.000, `fixed_ops` 0.103/0.030/0.007 and `greedy_true`
0.883/0.387/0.000, leaving 11.7% of depth-2 tasks unsolved; learned `greedy` stays at 0.000-0.213.

## What "depth" and "chain" measure

`chain_lengths` is over shortest paths: min chain = depth in 0.333/0.027/0 tasks and max in
0.333/0.027/0.000 at depths 2/4/8; `hamming_equals_depth` is 1.000/0.637/0.030. At depth 2 every
shortest path flips the two differing bits, so no step increases Hamming distance, but a two-step
chain is still forced in 33% of tasks: depth 2 tests no detour, not "no chain". Depth 4 forces the
chain in 2.7% of tasks; at depth 8 no shortest path reaches the depth.

## Candidate selection and hypotheses (not results)

- `model` beats `history` only at depth 2, practice 0 (0.340 vs 0.300, the only `cells_beaten` cell); the 0.04 median gap is a candidate, not a finding.
- From 128 practice both are at 1.000; the screening cannot rank them, so no larger matrix on this task.
- The transition-table median stays at 0.067-0.180 at depth 2 and 0.000-0.097 elsewhere. At 512
  pairs it knows half of the 1024 practice-item pairs (a quarter of the 2048 item-operation pairs);
  starts are outside the practice set and the table grows during the test, so this is not pure
  generalisation.
- Next candidate: a depth-4 forced chain with a Hamming-increasing step in another world or generator
  (0/300 here), with practice below saturation.

## Priors and limits

- `history` propagates pinned targets but does not run a full permutation/Hall search; `normalized`
  divides by it, so values above 1.0 are possible (`model` 1.16 at depth 2, practice 0).
- `model` gets object features and `table` neither features nor family, so this is not pure generalisation; 3 seeds on `val`, no threshold, no `test`, no `EXP-NNN`.
