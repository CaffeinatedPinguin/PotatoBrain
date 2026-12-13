# EXP-002: RL from random weights against supervised training

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

- Status: done
- Hypothesis: H2
- Date registered: 2026-12-07

## Question and threshold
H2: H1 holds (EXP-001), and the same network trained only by RL from random weights has a normalized
score below 0.5 at delay 20 on `test`.

H2 is `confirmed` if H1 is confirmed and the whole 95 % bootstrap interval of the RL median at delay
20 is below 0.5. It is `rejected` if H1 is rejected, or the whole interval is at or above 0.5.
Otherwise it is `inconclusive`.

## Setup
- Same environment, network, delays, budget (4000 updates, batch 64, lr 0.01), seeds, evaluation
  and export check as EXP-001.
- RL: reward only at the end of the episode, discount 0.99, entropy bonus 0.01, value loss weight
  0.5, no cue or target given to the trainer.
- Command: `METHOD=rl SPLIT=test EXPERIMENT=EXP-002 UPDATES=4000
  SEEDS="100 101 102 103 104 105 106 107 108 109" bash training/exp_run.sh`.

Known before registration: screening on `val` (seeds 0–2, 4000 updates) scored 1.000 at delays 5, 20
and 60, and a pilot reached 0.95 at delay 60 in 500–550 updates. The outcome is therefore expected to
reject H2. H2 and its threshold are left as proposed; they are not adjusted to the screening. Evidence:
[screening archive](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-004/screening-20261207.tar.xz) and the
[RL pilot](../results/lab-005-rl-pilot.md).

## Seeds
As in EXP-001; RL training episodes are drawn from `train` starting at seed × 10 000 000.

## Research validity (before)
The review rule arrived after registration; this section was added before any `test` run and changes no
hypothesis, threshold, setup or seed.

- Claim: whether reward-only training from random weights learns E1. Not delayed credit assignment in general.
- Shortcuts: one decision at a fixed tick and a cue at a fixed tick; the zero initial state can mark both.
- Controls: the same as EXP-001, plus the E2 and E2b pilots as evidence that these tasks are easy.
- Difficulty: screening is saturated, so a rejection of H2 is expected and says little about harder tasks.
- Fairness: supervised training receives the correct label, RL only the reward; updates and episodes are
  matched, information is not.
- Outcomes: per-seed scores, learning curves and CPU cost.
- Next discriminating test: an environment where earlier actions change later states.

## Result

Commit `bb55de7`, clean tree. RL median normalized score 1.000 with interval 1.000-1.000 at delays 5, 20 and
60; zero export disagreements, largest difference 1.03e-5. Tables, learning speed and cost:
[report](../results/lab-005-rl-exp002.md).

## Verdict

H2 rejected. The task is saturated for both methods, so it does not rank them by final score.

## Limits
E1 gives one decision with the cue shown on the first tick. It may not isolate credit assignment, so a
rejection says RL learns this task, not that RL learns delayed credit in general.

## Research validity (after)

See [the report](../results/lab-005-rl-exp002.md#przegląd-zasadności-34).
