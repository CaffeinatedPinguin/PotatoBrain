# 0008 — A checkpoint export is judged by its decisions

- Status: accepted
- Date: 2026-12-07
- Evidence: screening on `val` (3 seeds, not an experiment result), see Context

## Context
ADR 0007 requires `training.parity` (outputs and hidden state, tolerance 1e-4) for every trained
checkpoint. In LAB-004 screening, supervised E1 models at long delays exceeded that tolerance
(largest output difference 0.47, hidden state 0.35) while every greedy decision matched. A float64
reference run showed NumPy float32 and PyTorch float32 drifting from it by similar amounts, which
points to sensitivity of the trained recurrence rather than an export defect.

## Decision
This replaces only the parity clause of ADR 0007; the rest of ADR 0007 stands.
- Primary criterion: PyTorch and NumPy take the same greedy decision in every evaluated episode.
- Output and hidden-state differences are still measured and reported for every checkpoint.
- Any NaN or Inf is a failure.
- A difference above 1e-4 does not fail the run by itself, but the report must explain it.

- `training.parity` keeps its 1e-4 limit and non-zero exit as a diagnostic; it is no longer the gate.

## Alternatives
- Keep 1e-4 as a hard gate: rejects checkpoints that behave identically.
- Raise the tolerance: hides the size of the drift.

## Consequences
Agreement is shown only for the evaluated episodes. A task that depends on logit values, not only on
the chosen action, needs its own criterion.
