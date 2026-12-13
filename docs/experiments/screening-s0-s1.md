# S0/S1 screening: composed skills and reusing experience

`val` screening, not an experiment entry; numbers are never cited as results. Run 2026-12-13,
`python -m lab.skill_eval`, 30 worlds, 10 tasks, seeds 0-2; [raw report](../results/skill/s0s1-val-20261213.tar.xz).

## Research validity (written after the run)

- Claim: how much practice on other objects helps each agent on held-out tasks. Nothing about residents yet.
- Controls: random, greedy, a table of seen transitions, `history` (knows the rule family, the strongest reference),
  `model` (general feature model).
- Built-in advantage: `history` knows the family; `model` gets the features of an object.
- Shortcuts: see the findings.

## Fraction of tasks solved (median of 3 seeds)

| practice | depth 2: model / history | depth 4 | depth 8 |
|---|---|---|---|
| 0 | 0.34 / 0.30 | 0.46 / 0.54 | 0.63 / 0.69 |
| 32 | 0.82 / 0.86 | 0.86 / 0.87 | 0.92 / 0.93 |
| 128 and more | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |

The transition table stays at 0-0.18 and random at 0-0.05.

## Findings

- Generalising from experience matters; remembering transitions alone does not.
- The task saturates from 128 practice steps.
- "Depth" is a verified minimum number of operations, not a chain of dependent steps: the dependency chain equals the
  depth in 33% of tasks at depth 2, 3% at depth 4 and none at depth 8.
- At depth 2 a greedy agent with the true rules solves 88% of tasks.
- Next discriminating step, before S2: a task where the chain is forced and practice does not saturate it.
