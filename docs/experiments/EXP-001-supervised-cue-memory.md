# EXP-001: supervised GRU 64 holding a cue

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

- Status: done
- Hypothesis: H1
- Date registered: 2026-12-07

## Question and threshold
H1: a supervised GRU 64 on E1 reaches a normalized score of at least 0.9 at delay 20 and at least 0.5
at delay 60 on `test`. Normalized = (gru − random) / (scripted memory − random).

Per delay: `confirmed` if the whole 95 % bootstrap interval of the median is at or above the
threshold, `rejected` if the whole interval is below it, otherwise `inconclusive`. H1 is confirmed if
both delays are confirmed, rejected if either is rejected, otherwise inconclusive.

## Setup
- Environment E1, 4 cues. Agent: GRU 64, CPU PyTorch training, NumPy evaluation.
- Trained delays 5, 20, 60. Delay-20 models are also evaluated at unseen delays 10, 40, 90.
- 4000 updates, batch 64, Adam lr 0.01, one thread. No early stopping.
- 10 model seeds (100–109) per delay.
- Linear probe on the hidden state, descriptive.
- Learning curves (validation accuracy every 50 updates) are kept; the first update at 0.95 or higher
  is reported as speed of acquisition, descriptive only.
- Export check per ADR 0008.
- Command: `METHOD=supervised SPLIT=test EXPERIMENT=EXP-001 UPDATES=4000
  SEEDS="100 101 102 103 104 105 106 107 108 109" bash training/exp_run.sh`.

Screening that chose the budget (`val`, seeds 0–2): with 2000 updates one of three delay-60 seeds
did not learn (0.27); with 4000 all three reached 1.000. The owner approved 4000 before any `test` run. Screening manifests:
[screening archive](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-004/screening-20261207.tar.xz).

## Seeds
- Train: E1 `train`, episodes from seed × 10 000 000 (1 000 000 000 and up).
- Probe fit: `train` episodes from 900 000 000.
- Validation: `val` episodes 0–511 for curves.
- Test: `test` episodes 0–1999, not used before this experiment.

## Research validity (before)
The review rule arrived after registration; this section was added before any `test` run and changes no
hypothesis, threshold, setup or seed.

- Claim: a supervised GRU 64 can keep one of four cues (2 bits) over these delays. Not memory capacity.
- Shortcuts: the cue is always on tick 0 and the question always on the last tick, so the network may rely
  on position and the zero initial state. No intervention on the position is run here.
- Controls: scripted one-cue memory (upper bound) and random; a reactive agent is at chance by construction.
- Difficulty: screening is saturated at 1.000, so this is a basic capability check and cannot rank
  architectures.
- Fairness and held-out data: unseen delays 10, 40, 90 and fresh episode seeds of the same generator; no new
  task family.
- Outcomes: per-seed scores, learning curves, probe, export differences and CPU cost.
- Next discriminating test: the capacity, retention and interference ladders of the limit experiments.

## Result

Commit `bb55de7`, clean tree. Median normalized score 1.000 with interval 1.000-1.000 at delays 5, 20 and 60.
Zero export disagreements; six delay-60 runs exceed 1e-4, explained in the
[report](../results/lab-004-supervised-memory.md) with tables, learning speed and cost.

## Verdict

H1 confirmed. The task is saturated: it checks a basic capability and cannot compare architectures.

## Limits
One task, one network size, four cues. Nothing about planning, spatial memory or on-line learning.

## Research validity (after)

See [the report](../results/lab-004-supervised-memory.md#przegląd-zasadności-34).
