# LAB-006: diagnosis of seed 100 (5b, delay 60)

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

2026-12-13. Exploratory, run after the registered EXP-003 result; no training and no change to the hypothesis,
threshold or verdict. LAB-006 stays open. Tool: `training/mem_diag.py`; raw reports:
[diagnosis-20261213.tar.xz](https://github.com/CaffeinatedPinguin/PotatoBrain/raw/eea3ce54da93b384faeca16f5dc9567aca2ebf49/docs/results/lab-006/diagnosis-20261213.tar.xz).

## Provenance

All numbers below come from those five reports (2000 episodes each, delay 60). The tool recorded commit
`199bd61a5e60059be647f1ba97df49014489a4d1` (local, not published; `lab/` and `training/` are identical at `b5bc53c`), image
`sha256:7456fccabe0c43e7effcb0d7ed6f3c19a6673848711a60145fb4389fde597b09` and `dirty=no`. The 5b seed 100
checkpoint `e6e892382b18ec43c389bf567b4c4c1e455cc9229403a53699417563a2f9feb4` was used on `test` (EXP-003) and
`val`; every report records its own checkpoint hash. Commands for that pair:

    python -m training.mem_diag <checkpoint.npz> --delay 60 --split val --episodes 2000 \
      --commit 199bd61a5e60059be647f1ba97df49014489a4d1 --dirty no --image sha256:7456fc --out <report>.json
    # the test run is the same with --split test --experiment EXP-003

## Export discrepancy (5b seed 100, `test`)

- 2 of 2000 decisions differ between the NumPy export and PyTorch float32 (episodes 1250 and 1617). Each path
  agrees with each float64 reference separately in 1999 of 2000 decisions.
- NumPy is the closer float32 path on `gate`, `memory`, `hidden` and `output` against both float64 references
  in this run: largest output error 1.479 against 1.535 and hidden 0.950 against 0.967 (values shown for
  `pytorch_float64`; `numpy_float64` gives the same verdict and the same numbers to those digits); the two
  references differ by at most 1.2e-9. On `val` the same checkpoint is closer for NumPy on three arrays but for
  PyTorch on `output` (3.986 against 3.510). Both float32 errors are saturated at O(1), so "closer" alone is weak
  evidence; the output paths already differ above 1e-6 at tick 0 and above 1e-2 at tick 38.
- The model is strongly sensitive: a 1e-6 perturbation at tick 1 leaves a final hidden difference of 1.24 on
  `val` (ratio 1.24e6, channel `both`, basis `max_of_hidden_and_memory`, where the hidden term is the maximum).
  The healthy 5b seed 101 stays at 1.04-243 and 5a at 0.18-1.22. Only one noise scale was used and the final
  difference is near the tanh bound, so this is "large, at least ~1e6 at 1e-6"; it is not a measured growth rate
  and saturation cannot be excluded. For 5b the perturbation is not read-only: a perturbed hidden enters the
  write gate at the same tick and every changed hidden feeds it later, so the stored memory changes too.
- Reading: the two float32 paths diverge sharply on this checkpoint, consistent with rounding differences
  amplified by the trained model. The export mapping is covered separately by
  `training/tests/test_mem_diag.py::DiagnosticTest::test_export_maps_every_array_and_float64_outputs`: a
  random torch model goes through the production export and every array then matches its torch parameter by
  name, shape and value while the float64 outputs agree (atol 1e-12), so a swapped or transposed array would
  fail. This says nothing about seed 100: its pre-export PyTorch parameters were never saved, so that run's
  export cannot be replayed and an export bug there is not excluded. The export check of ADR 0008 is still
  not passed.

## Is explicit memory used earlier in the episode?

Accuracy on `val` when the memory read is zeroed (control 1.00 for every run except 5b seed 100 = 0.71):

| Run | zeroed from tick 0 | from tick 1 | from tick 5 | before tick 5 | before tick 20 |
|---|---|---|---|---|---|
| 5a s100 | 0.24 | 0.74 | 1.00 | 0.74 | 0.24 |
| 5a s101 | 0.26 | 1.00 | 1.00 | 0.40 | 0.26 |
| 5b s101 | 0.76 | 1.00 | 1.00 | 0.76 | 0.76 |
| 5b s100 | 0.67 | 0.60 | 0.60 | 0.60 | 0.63 |

The table uses the batched path. Per-episode accuracy (`ordinary_accuracy`) is 0.7105 for 5b seed 100 (0.722
against 0.7215 on `test`); `matches_ordinary` is false, so the table's 0.71 and the `test` 0.72 are the batched
`control`.

- 5a: the first reads carry the answer. Zeroing from tick 0 leaves 0.2435 (seed 100) and 0.255 (seed 101), from
  tick 1 0.745 and 1.00, from tick 5 1.00. A donor-memory swap from tick 0 changes every 5a seed 100 answer to
  the donor's (`follow_donor` 1.00); a swap at tick 60 leaves all answers (`follow_donor` 0.00, `keep_own` 1.00).
  This is the content evidence for 5a.
- 5b seed 101: only the read at tick 0 matters (0.7565 without it, 1.00 when zeroed from tick 1); a swap at tick
  60 leaves all answers (`follow_donor` 0.00, `keep_own` 1.00). A donor swap from tick 0 is followed in only
  0.3235 (`keep_own` 0.4915), so no donor content is shown to be used.
- 5b seed 100, the diagnosed run: small and non-monotonic. Zeroing from tick 0 gives 0.6675, from ticks 1-40
  0.5955-0.647 (worse than zeroing the whole read), from tick 60 0.705; all are below the batched `control`
  0.7115. A donor swap at tick 60 keeps its own answers in 0.7095 and follows the donor in 0.1055; from tick 0 the
  donor is followed in 0.283 (`keep_own` 0.358). So this seed uses a weak early trace and needs no memory content
  at the question; the early read is necessary for 5a and 5b seed 101, and donor content is shown only for 5a.

## The `test` block

The seed 100 `test` block was read again for diagnosis, but no choice used it: no tuning, no change to the
hypothesis, threshold or verdict, and the mechanism is shown on `val`. It is therefore not marked burnt
([registry rule](../experiments/README.md)); it only confirms the two differing decisions.

## Research validity (after)

0. Information value: tests whether the two float32 paths diverge and locates the memory read on `val`; five
   reports, each about 100 inference traces of 2000 episodes, no training.
1. Claim and limits: the decision difference is consistent with amplified rounding; the export code maps
   every array correctly on a random model, but seed 100's pre-export weights were not saved, so an export
   bug in that run is not excluded; nothing about capacity or other delays.
2. Shortcuts and leakage: the cue is in the observation at tick 0, so a zero initial state and early reads can
   carry the answer; donor swaps and zero reads expose this for 5a, weakly for 5b.
3. Controls: scripted memory 1.00; `val` random 0.256 and reactive 0.2375, `test` 0.25 and 0.2315; plus donor
   swaps, zero reads, symbol masking and a frozen write; no control isolates "nonzero read" from "content"
   beyond the swaps.
4. Discriminating difficulty: saturated (control 0.71-1.00); this cannot rank variants, only describe one failure
   mode.
5. Fair comparison: same checkpoints and episodes for all paths; inference only, no training comparison.
6. Generalization: one delay (60), four checkpoints, one pathological seed; other delays untested.
7. Outcomes and uncertainty: per-run reports with the two decisions and per-episode detail; the growth ratio
   rests on one noise scale and one fixed alternating-sign vector.
8. Lifelong residents and cost: offline diagnosis; says nothing about an agent that learns without resets.
9. Next test: repeat the perturbation at 1e-9 and with the vector reversed to separate gain from saturation, or
   an owner decision on the export check; not run here.

## Limits

The cue is also in the observation at tick 0. Four `val` runs and one `test` run, one delay. The interventions
clamp or replace values, so they show what the model can use, not what it would do after training without
memory. The amplification uses one noise scale and one alternating-sign vector; on 5b the write gate makes the
perturbation change the write too. `matches_ordinary` is false for 5b seed 100, so its 0.71 control is the
batched figure.
