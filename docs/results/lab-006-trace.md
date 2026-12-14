# LAB-006: NumPy and PyTorch trace on `val`

2026-12-14. Diagnostic only: no training, no change to [EXP-003](../experiments/EXP-003-explicit-memory.md)
or its verdict, no `test` read; option 2 of the owner's PR 74 decision. Numbers come from the
report; none is estimated. LAB-006 stays open.

## Method

`training/mem_trace.py --checkpoint <checkpoint.npz> --delay 60 --episodes 2000 --out <report>.json`
replays `training.data.batch("val", 0, 2000, 60)` (the `mem_e1_eval` data path) through the NumPy
runtime (`runtime/memory.py`) and the PyTorch mirror (`training/mem_model.py`) with the same float32
checkpoint. Per tick it records the largest absolute difference of the 5b gate, written memory,
hidden state and output; per differing episode it lists the first tick above 1e-7, 1e-4 and 1e-1 for
each array and the six observation values of that tick. It also replays every episode alone (batch 1)
in NumPy and PyTorch float32, because float32 matrix-product reduction order differs between batch 1
and the batch, and reports differing-decision counts with episode numbers for numpy batch/torch
batch, numpy 1/torch batch, numpy 1/numpy batch, torch 1/torch batch and numpy 1/torch 1. The
runtime is float32-only, so the float64 NumPy side is `training.mem_diag._numpy_trace`, tested
against the runtime at atol 1e-6 and against `torch.float64` at atol 1e-12. Sensitivity: at the first
tick of any drift above 1e-7, each hidden and memory value of the episode moves by one float32 ulp
toward +inf, then -inf, in the NumPy path and continues as a single episode; both are compared with
the unperturbed single-episode run from the same tick, not with the batched trace. The report gives
the final output difference and whether the decision changed.

## Result

Run at commit `7ac1047` in `ala-bench:train` (image `sha256:e44b50994f2d`), checkpoint SHA-256
`e6e892382b18ec43c389bf567b4c4c1e455cc9229403a53699417563a2f9feb4` (byte-identical to the original), 2000 `val`
episodes. The raw report is not in Git.

| Comparison (float32) | Different decisions | Episodes |
|---|---|---|
| NumPy batch vs PyTorch batch (the ADR 0008 check as run) | 2/2000 | 1086, 1690 |
| NumPy one episode vs PyTorch one episode | 0/2000 | — |
| NumPy one episode vs NumPy batch | 3/2000 | 22, 1086, 1690 |
| PyTorch one episode vs PyTorch batch | 1/2000 | 22 |
| NumPy one episode vs PyTorch batch | 1/2000 | 22 |

| Batched NumPy vs PyTorch | Value |
|---|---|
| largest float32 difference: gate / memory / hidden / output | 0.195 / 0.195 / 1.19 / 3.09 |
| float64: different decisions, largest output difference | 0/2000, 7.2e-9 |
| episode 1086, first tick above 1e-7 / 1e-4 / 1e-1 (hidden) | 1 / 37 / never |
| episode 1690, first tick above 1e-7 / 1e-4 / 1e-1 (hidden) | 1 / 32 / 53 |

The one-ulp probe changed nothing, but it says nothing: the first drift is at tick 0, where hidden state and memory
are zero, so one ulp moves them by a denormal that float32 sums absorb.

## Reading

- The difference is created by float32 summation order, not by wrong weights: it appears inside one runtime when
  only the batch size changes, and it disappears in float64.
- Small early differences grow over the 60 delay ticks in these episodes until the decision flips.
- One episode at a time, which is how a resident runs, the two runtimes agree on all 2000 `val` decisions.
- This does not pass the registered export check, which was run batched. Changing how the check is run, or
  accepting an exception, is an owner decision; the EXP-003 verdict is unchanged.

## Research validity (before)

0. Information value: differing episodes, first drift ticks, one-ulp decisions; minutes of inference,
   no training; it feeds the ADR 0008 export check.
1. Claim and limits: consistent with rounding, not export proof, not a capacity claim; one
   checkpoint, one delay, `val` only; accuracy differences below 0.2 are inconclusive and unused.
2. Shortcuts: no training, no `test`; the tick-0 cue is a task shortcut, not an artifact.
3. Controls: NumPy float64 against `torch.float64`, both already tested.
4. Difficulty: not a comparison, no ceiling or floor claim. 5. Fairness: same inputs for every path.
6. Generalization: one delay, new episodes. 7. Uncertainty: one tick, two ulp directions.
8. Lifelong cost: offline, says nothing about residents. 9. Next: export re-check only on owner OK.

## Research validity (after)

Differing decisions: 2/2000 batched, 0/2000 one at a time; first drift at tick 0; float64 disagreements 0/2000,
largest difference 7.2e-9; the one-ulp probe is uninformative. Supported: the seed 100 disagreement comes from
float32 rounding in this checkpoint. Unresolved: why this seed is so sensitive, and how other seeds behave one at
a time or batched. One checkpoint, one delay, `val` only. Not applicable: ceiling or floor, lifelong residents.
