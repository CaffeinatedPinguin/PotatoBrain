# EXP-001: supervised GRU 64 holding a cue

- Status: planned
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
[screening archive](../results/lab-004/screening-20261207.tar.xz).

## Seeds
- Train: E1 `train`, episodes from seed × 10 000 000 (1 000 000 000 and up).
- Probe fit: `train` episodes from 900 000 000.
- Validation: `val` episodes 0–511 for curves.
- Test: `test` episodes 0–1999, not used before this experiment.

## Result
## Verdict
## Limits
One task, one network size, four cues. Nothing about planning, spatial memory or on-line learning.
