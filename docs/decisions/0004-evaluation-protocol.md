# 0004 — Evaluation protocol

- Status: proposed
- Date: 2026-12-07
- Evidence: [vision](../specs/vision.md) section 15 reports few seeds and no independent evaluation

## Context
Small tuning runs produced numbers that could not support conclusions.

## Decision
Separate `train`, `val` and `test` seed namespaces. Two levels: screening (3 model seeds, `val` only)
chooses candidates and proves nothing; the final (finalists and their reference, at least 10 model
seeds, `test`, median and 95 % bootstrap interval) decides a hypothesis, against a threshold written
before the run. Official results come from a known commit and a clean tree. Supervised test before
blaming an architecture for an RL failure; every task has a control agent that lacks the ability and
fails.

## Alternatives
Compare single runs and judge by eye; 10 seeds for every question, which makes exploration too
expensive.

## Consequences
A candidate rejected in screening may have been unlucky; environments must stay tiny.
