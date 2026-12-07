# EXP-005: E3a and E3b controls under the corrected view rule

- Status: done
- Hypothesis: none (environment validity check, acceptance A2 and A4)
- Date registered: 2026-12-07

## Question and threshold

EXP-004 ran with an incomplete occlusion fix: a cell touching the sight line only at a corner, including
the cells beside a diagonal neighbour, did not occlude. The view rule is now: every cell whose closed
unit square meets the segment between the two cell centres must be free. This changes E3a observations,
so the validity check is repeated. EXP-004 and its results are kept.

The conditions are those of [EXP-004](EXP-004-grid-controls.md), for E3a and E3b at sizes 5, 9 and 15:
reference SPL at least 0.95; control normalized score at most 0.5, with `random` the median SPL over agent
seeds 0 to 9; the cell is invalid if `reference - random` is below 0.2. It passes only if all six cells do.

## Setup

`SPLIT=test START=1000 EPISODES=1000 EXPERIMENT=EXP-005 bash lab/grid_matrix.sh`, one process at a time in
`python:3.13.18-slim`. No training and no tuning. E3b is unchanged by the fix and is rerun on the new block.

## Seeds

Validation: `val` 0 to 999. Test: `test` episodes 1000 to 1999 of each size, not used before.

## Result

Run once on commit `e4fcbd5` with a clean tree. All six cells passed: reference SPL 1.000; control normalized
score 0.306, 0.035, 0.000 (E3a 5, 9, 15) and 0.067, 0.024, 0.009 (E3b). Tables, cost and manifests:
[results](../results/lab-007-grid-controls.md).

## Verdict

Passed. E3a under the corrected view rule and E3b can be used for the next ladder steps.

## Limits
Scripted controls only. A stronger control without planning, such as a wall follower, is a further
improvement and is not part of this check.

## Research validity (after)

The review rule was added after this experiment was registered and started, so there is no "before" section.
Answers: [LAB-007 report](../results/lab-007-grid-controls.md#przegląd-zasadności-34). Reviewer of the
environment and view rule: an independent agent and the owner.
