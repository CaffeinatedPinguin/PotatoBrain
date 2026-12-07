# EXP-004: do E3a and E3b isolate spatial memory and planning?

- Status: done
- Hypothesis: none (environment validity check, acceptance A2 and A4)
- Date registered: 2026-12-07

## Question and threshold

For every environment (E3a, E3b) and size (5, 9, 15) on `test`:

- A2: the observation-only reference (`memory` on E3a, `planner` on E3b) has SPL at least 0.95.
- A4: the control without the capability (`memoryless` on E3a, `greedy` on E3b) has a normalized score at most 0.5,
  where normalized = `(spl - random) / (reference - random)` and `random` is the median SPL over 10 agent seeds.
- The cell is invalid if `reference - random` is below 0.2.

The experiment passes only if all six cells meet all three conditions.

## Setup

`python -m lab.grid_run` in `python:3.13.18-slim`, one process per run. Scripted agents are deterministic, so they run
once; the random agent runs with agent seeds 0 to 9. No training and no tuning.

## Seeds

Validation (development): episodes `val` 0 to 999. Test: episodes `test` 0 to 999 of each size.

## Result

Run once on commit `ea501b0` with a clean tree. All six cells passed: reference SPL 1.000, control normalized score
0.319, 0.032, 0.000 (E3a 5, 9, 15) and 0.070, 0.030, 0.007 (E3b). Tables, cost and manifests:
[results](../results/lab-007-grid-controls.md).

## Verdict

Passed. E3a and E3b can be used for the next ladder steps.

## Limits

Scripted controls only: nothing about learned agents. `greedy` is the control named by the specification; a stronger
control without planning, such as a wall follower, was not tested.

## Later note (2026-12-07)

The view rule used here was incomplete (corner contacts did not occlude), found in the owner's review.
The result stands for that rule only; the corrected rule is checked in
[EXP-005](EXP-005-grid-controls-corner-view.md).
