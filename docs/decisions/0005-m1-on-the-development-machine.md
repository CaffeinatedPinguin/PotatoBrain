# 0005 — M1 runs on the development machine

- Status: accepted
- Date: 2026-12-07
- Evidence: owner instruction; issues #5, #6, #12 and #13

## Context
The Dell Wyse 5070 is the target deployment platform, but M1 is about abilities of agents.

## Decision
All of M1 (training, inference, tests, benchmarks) runs locally on the owner's Ryzen 3700X, in
Docker. Nothing runs on the Wyse and no task needs access to it. Wyse validation is a separate,
later stage approved by the owner. The 50 % CPU limit of the target simulation does not apply to
training experiments.

## Alternatives
Measure on the Wyse inside M1: rejected by the owner.

## Consequences
H4 and Wyse compatibility stay unverified after M1. A runtime chosen in M1 may need to change after
the Wyse validation. The CPU-only, low-resource design target remains.
