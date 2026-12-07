# 0003 — Written from scratch

- Status: accepted
- Date: 2026-12-07
- Evidence: owner instruction in the planning session of 2026-12-07; it replaces the code audit asked
  for in section 17 of the [vision](../specs/vision.md)

## Context
The repository has older branches of another project, with their own world, learner and decisions.

## Decision
This line starts from `main` and is written from scratch. No code and no decision record is carried
over. The older branches stay untouched.

## Alternatives
Port selected old modules after an audit: rejected by the owner.

## Consequences
Parts such as the recurrent learner and checkpoints are written and tested again. The experience in
section 15 of the [vision](../specs/vision.md) informs hypotheses only.
