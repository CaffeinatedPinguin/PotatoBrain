# Decision records

One decision per file, `NNNN-short-name.md`, from [template.md](template.md). Status:
`proposed` (waits for the owner), `accepted`, `rejected` or `superseded by NNNN`. An accepted
record is not rewritten; a new record supersedes it. A claim about model behaviour needs a link to
an experiment.

| ADR | Decision | Status |
|---|---|---|
| [0001](0001-laboratory-before-world.md) | laboratory before world; evidence decides | accepted |
| [0002](0002-observation-only-agent-interface.md) | one model-agnostic, observation-only agent interface | accepted |
| [0003](0003-start-from-scratch.md) | written from scratch; no old code or decisions | accepted |
| [0004](0004-evaluation-protocol.md) | split seeds, pre-registered thresholds, 10 replicates | proposed |
| [0005](0005-m1-on-the-development-machine.md) | all of M1 runs on the Ryzen 3700X; Wyse validation later | accepted |
| [0006](0006-numpy-and-pytorch-cpu.md) | pinned NumPy and CPU PyTorch in Docker; training apart from runtime | accepted |
| [0007](0007-train-in-pytorch-infer-in-numpy.md) | train offline in CPU PyTorch, infer in NumPy | accepted |
| [0008](0008-export-judged-by-decisions.md) | export judged by decisions; differences reported | accepted |
| [0009](0009-after-m1.md) | after M1: M1.5 integrated intelligence, measurable completion and observation value; M2-0 not approved | proposed |
