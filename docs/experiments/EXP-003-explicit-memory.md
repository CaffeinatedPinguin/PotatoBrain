# EXP-003: explicit memory next to the GRU

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

- Status: run complete, 5b export check failed for one seed
- Hypothesis: H3
- Date registered: 2026-12-07

## Question and threshold
H3 as in [acceptance.md](../specs/acceptance.md): explicit memory closes at least half of the gap `1 - GRU score`
on E1 at delay 60, separately for 5a and 5b; not applicable when the GRU scores at least 0.9.

The baseline is the official EXP-001 delay-60 result (median 1.000), so H3 is expected to be not applicable. The
run is still made: LAB-006 requires 5a and 5b to be evaluated on E1 including delay 60.

Owner decision 2026-12-07 (variant A): delay 60 only, 20 trainings instead of 60, H3 unchanged. A local draft of
this entry with the full three-delay matrix existed (commit `2dd5816`); it was never pushed and no run used it.

## Setup
- 5a writes the cue symbols when `is_cue` is set (a given rule). 5b writes through a learned scalar gate; the trainer
  receives no information about what to write. Memory: 4 float32 values, private, zero at reset.
- Same environment, GRU 64, delay 60 only, no unseen delays, budget (4000 updates, batch 64, lr 0.01), seeds and
  test episodes as EXP-001. The GRU has 4 more inputs than the baseline.
- Diagnostics, not part of the threshold: memory reset, hidden reset and memory swap just before the question, the
  mean 5b gate on cue and distractor ticks, updates to 0.95, cost.
- Commands: `VARIANT=5a SPLIT=test EXPERIMENT=EXP-003 UPDATES=4000 SEEDS="100 101 102 103 104 105 106 107 108 109"
  bash training/mem_exp_run.sh`, the same with `VARIANT=5b`, then `python -m training.mem_exp_summary` with the
  EXP-001 runs as `--baseline`.

## Seeds
As in EXP-001.

## Research validity (before)
- Claim: whether each variant learns E1. Nothing about capacity, about choosing what matters among many items, or
  about benefit over a plain GRU, which is already at the ceiling.
- Shortcuts: 5a is handed the write rule, so success shows only that the network can read the memory. 5b can copy the
  `is_cue` flag into its gate; that is one learned rule on one flag, not selective memory in general. Both can also
  solve the task through the GRU alone and ignore the memory.
- Controls: the plain GRU of EXP-001, scripted memory and random. Resets can push the network out of its training
  distribution, so use of the memory is judged together with the swap: a donor's memory is a real value from
  another episode. A swap still leaves the GRU state and the memory in disagreement, so "keeps its own answer"
  means the GRU state decides, not that the memory is unused in training.
- Difficulty: saturated; the experiment cannot rank the variants.
- Fairness: same experience and updates; the memory variants have more parameters and inputs.
- Generalization: none measured; this run says nothing about other delays.
- Outcomes: per-seed scores, curves, gate values, export differences and cost.
- Next discriminating test: a G-1 rung on which the GRU drops (proposed to the owner after calibration).

## Result
Run on 2026-12-08 at commit `4b8c8e0`; raw runs: [archive](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-006/exp003-test-20261208.tar.xz).

- 5a: 10 of 10 seeds score 1.000; no decision disagreement between the NumPy export and PyTorch.
- 5b: median 1.000; 9 seeds score 1.000. Seed 100 scores 0.629 and **fails the export check** (ADR 0008): 2 of 2000
  decisions differ, largest output difference 1.6. The original exploratory diagnosis finds the difference consistent
  with amplified rounding; a separate test checks the export mapping on a random model (every array by name, shape and
  value, float64 outputs atol 1e-12). That diagnosis reran no training or registered run; it replayed inference on the
  same checkpoint only, and the pre-export weights of the registered run were never saved.
- The official summary refuses a test set with a decision disagreement, so none was written.
- Memory reset and a swap just before the question leave the answers of the 1.000 runs unchanged: the GRU state
  alone is enough there.

Later diagnostics (they change neither the results nor the criteria above):

- [lab-006-diagnosis.md](../results/lab-006-diagnosis.md): the original diagnosis, no training.
- [lab-006-export-check.md](../results/lab-006-export-check.md)
  ([#74](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/74)): seed 100 5b was retrained once as a diagnostic
  reconstruction on training data, saving the pre-export state; the checkpoint is byte-identical to the original and
  all exported arrays equal it. Evaluation used `val` only; the `test` block was not run again.
- [lab-006-trace.md](../results/lab-006-trace.md)
  ([#79](https://github.com/CaffeinatedPinguin/PotatoBrain/pull/79)): step-by-step trace on `val`; one episode at a
  time both implementations agree, batched runs differ.

## Verdict
H3 not applicable by its own rule (EXP-001 GRU median 1.000 at delay 60). The export check of 5b is not passed (seed 100).
Owner decision 2026-12-14: LAB-006 is closed as a completed study with a negative export-check result for 5b; the
export is not counted as passed, and ADR 0008 and the acceptance criteria are unchanged.

## Limits
Saturated task, one delay; says nothing about the value of the memory.
