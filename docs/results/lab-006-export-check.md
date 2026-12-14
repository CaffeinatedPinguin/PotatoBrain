# LAB-006: seed 100 (5b, delay 60) export check

2026-12-14. Diagnostic only; it does not change thresholds, the EXP-003 entry or the verdict.
Context: [EXP-003](../experiments/EXP-003-explicit-memory.md) and
[lab-006-diagnosis.md](lab-006-diagnosis.md).

## What was done

- `training/mem_run.py` has an optional `--pre-export PATH` flag. It saves the raw PyTorch state
  dict with `torch.save` before `mem_model.to_weights` runs; without the flag the output is
  unchanged. Test:
  `training/tests/test_mem.py::PipelineTest::test_pre_export_flag_saves_torch_weights_before_export`
  checks both variants: every PyTorch parameter matches the exported checkpoint array by name,
  shape and value, and the flag defaults to `None`.
- The original archive commit `eea3ce54da93b384faeca16f5dc9567aca2ebf49` is present in Git and
  contains `docs/results/lab-006/exp003-test-20261208.tar.xz`.

## Result of the retraining

Seed 100 5b was retrained in `ala-bench:train` with `--variant 5b --delay 60 --seed 100 --batch 64
--lr 0.01 --data-start 1000000000 --updates 4000 --threads 1 --pre-export <path> --out <dir>`. Training used
training data; the parity evaluation used `val` only. Raw files stay outside Git.

- The checkpoint is byte-identical to the original one from the archive (SHA-256
  `e6e892382b18ec43c389bf567b4c4c1e455cc9229403a53699417563a2f9feb4`), although the image ID differs
  from the one in the original manifest.
- All 9 exported arrays equal the saved PyTorch state dict by name, shape and value.
- NumPy against PyTorch on 2000 `val` episodes: 2 of 2000 decisions differ; largest output difference
  3.09, hidden 1.19, memory 0.195 (tolerance 1e-4). The export check still fails.
- Ordinary `val` accuracy is 0.7105, as recorded before.

## What it shows and does not show

- For this checkpoint the export copied the trained parameters exactly, so the difference is not a
  wrong or missing weight. It arises when the two runtimes compute with the same weights.
- This agrees with the earlier diagnosis (amplified rounding) but does not prove it: the two forward
  passes were not traced step by step here.
- Only one seed was retrained. The `test` split was not evaluated again.

## Options for the owner

1. Keep the failed export check on record and treat seed 100 as numerically unstable (no code change).
2. Trace both forward passes on the two differing `val` episodes to find the first diverging step.
3. Change the 5b model or its number format and register a new run; this note does not register one.
