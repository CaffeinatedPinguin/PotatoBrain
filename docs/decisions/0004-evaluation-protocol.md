# 0004 — Evaluation protocol

- Status: proposed
- Date: 2026-12-07
- Evidence: [vision](../specs/vision.md) section 15 reports few seeds and no independent evaluation

## Context
Small tuning runs produced numbers that could not support conclusions.

## Decision
Separate `train`, `val` and `test` seed namespaces; threshold written before the `test` run; at
least 10 model seeds with median and 95 % bootstrap interval; supervised test before blaming an
architecture for an RL failure; every task has a control agent that lacks the ability and fails.

## Alternatives
Compare single runs and judge by eye.

## Consequences
Each conclusion costs more compute; environments must stay tiny.
