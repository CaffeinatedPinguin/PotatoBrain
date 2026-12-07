# 0006 — NumPy and CPU PyTorch, pinned, in Docker; training apart from runtime

- Status: accepted
- Date: 2026-12-07
- Evidence: owner approval; versions checked on the package indexes the same day

## Context
LAB-002 and LAB-003 need to run a GRU. The laboratory itself uses the standard library only.

## Decision
`numpy==2.5.5` and `torch==2.15.0+cpu` are allowed with pinned versions, only inside Docker.
Training dependencies are separate from runtime dependencies (`bench/Dockerfile`, targets `runtime`
and `train`). PyTorch does not become a requirement of the simulation engine by default. `lab/` stays
standard library only. Technology is chosen from benchmark results, in LAB-003. Any other dependency
still needs the owner's OK.

## Alternatives
One image with everything: it would let PyTorch slip into the runtime unnoticed.

## Consequences
Two images to build; the build needs network, runs use `--network none`.
