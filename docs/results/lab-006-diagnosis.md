# LAB-006: diagnosis of seed 100 (5b, delay 60)

Exploratory, run after the registered EXP-003 result; no training, no change to the hypothesis or the verdict. The
tool is `training/mem_diag.py`; [raw reports](lab-006/diagnosis-20261213.tar.xz). The seed 100 `test` block was read
again for diagnosis only. LAB-006 stays open.

## Export discrepancy

- 2 of 2000 decisions differ between the NumPy export and PyTorch float32 (episodes 1250 and 1617). Each path agrees
  with a float64 reference in 1999 of 2000 decisions, and NumPy is the closer one.
- The model is chaotically sensitive: a 1e-6 perturbation early in the episode is amplified about a million times,
  against about 20-90 for the healthy 5b seed 101 and about 1 for 5a.
- Reading: rounding differences are amplified by this particular trained model. This is evidence against an export
  bug, not a proof; the export check of ADR 0008 is still not passed.

## Is explicit memory used earlier in the episode?

Yes, although swapping it before the question changes nothing. Accuracy on `val` when the memory read is zeroed
(control 1.00, 0.71 for seed 100):

| Run | zeroed from tick 0 | from tick 1 | from tick 5 | before tick 5 | before tick 20 |
|---|---|---|---|---|---|
| 5a s100 | 0.24 | 0.74 | 1.00 | 0.74 | 0.24 |
| 5a s101 | 0.26 | 1.00 | 1.00 | 0.40 | 0.26 |
| 5b s101 | 0.76 | 1.00 | 1.00 | 0.76 | 0.76 |
| 5b s100 | 0.67 | 0.60 | 0.60 | 0.60 | 0.63 |

In the 5a runs the network reads the memory in the first ticks and moves the content into the GRU state; later reads do
not matter. 5b s101 depends on it less.

## Limits

The cue is also in the observation at tick 0. Four runs, one delay. The interventions clamp or replace values, so they
show what the model can use, not what it would do after training without memory.
