# LAB-003 — training cost and time to target (NumPy vs CPU PyTorch)

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

One offline E1 training run per configuration: the same cue-recall GRU-64 weights started from
`init_weights(seed, inputs, 4)` and the same `train` batches in both backends. Only `train` and
`val` splits are used. This is a pilot measurement, not a technology decision.

## What is measured

- One update is `trainer.update` for one `train` batch of 64 episodes; data generation and
  validation are timed separately.
- `updates_per_s`, `episodes_per_s` (training episodes) and CPU seconds per 100 updates.
- Time to target: updates and update wall time until the first validation with
  `accuracy >= 0.99`, or the 4000-update cap without reaching it.
- Peak resident memory of the process (`peak_rss_kib`).
- Parity of every time-to-target checkpoint: `training.parity` compares the runtime NumPy policy
  with `torch.nn.GRU` tick by tick (absolute tolerance 1e-4).

## Run the matrix

Start from a clean tree (`git status` empty); `--archive` refuses a dirty tree. Docker needs the
network for the image build; every run itself uses `--network none`.

```sh
git status --porcelain
bash training/run_matrix.sh
```

The script builds `ala-bench:runtime` and `ala-bench:train` from `bench/` like
`bench/run_matrix.sh`, records commit, tree state and image id, and writes every run to
`training/runs/<UTC timestamp>/<name>/` (`manifest.json`, `checkpoint.npz`, and `parity.json` for
`ttt-*`). `training/runs/` is ignored by git. Defaults, fixed up front, are:

- throughput `thr-<backend>-i<inputs>-t<threads>-r<rep>`: both backends × threads 1/2/4/8 ×
  inputs 6/101, delay 20, seed 0, 200 updates, eval-every 200, 3 repetitions (`REPEATS`);
- time to target `ttt-<backend>-d<delay>-s<seed>`: both backends × delay 5/20 × seeds 0/1/2,
  inputs 6, one thread, at most 4000 updates, eval-every 50, `--stop-at-target`;
- parity of every `ttt-*` checkpoint in the train image.

The script ends with `training.summarize` in `python:3.13-slim` and writes `summary.md` next to the
runs. A summarizer problem (see below) fails the script with a non-zero exit code.

Summarize a finished directory at any time (standard library only):

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13-slim \
  python -m training.summarize training/runs/<UTC timestamp>
```

It prints throughput medians over repetitions, one row per time-to-target run (target update or
`nie`, update wall time, final accuracy, parity max) and every time-to-target validation curve. It
refuses a missing manifest, broken JSON, NaN/Inf, a missing NumPy/torch partner or unequal run
counts, differing `init_weights_sha256` in one configuration, differing `train_data_sha256` at the
same `updates_done`, a missing or failed `parity.json` of a `ttt-*` run, and more than one commit.

## Archive an official run

From a clean tree and a known commit and image, add `--archive`; the archive holds every
manifest, every `parity.json`, the generated `summary.md` and only the `checkpoint.npz` of
`ttt-*-s0` runs:

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13-slim \
  python -m training.summarize training/runs/<UTC timestamp> \
    --archive docs/results/lab-003/<name>.tar.xz
```

The archive command additionally refuses `dirty` other than `no`, `commit` or `image`
`unknown`, more than one commit, and an output path that already exists. Keep the file under
`docs/results/lab-003/`.

## Tests

```sh
docker run --rm --network none -v "$PWD:/w" -w /w ala-bench:train \
  python -m unittest discover -s training/tests -t .
docker run --rm --network none -v "$PWD:/w" -w /w ala-bench:runtime \
  python -m unittest discover -s training/tests -t .
```

The runtime image has no torch, so its torch tests are skipped.
