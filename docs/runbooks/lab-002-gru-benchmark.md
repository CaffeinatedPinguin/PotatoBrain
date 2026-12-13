# LAB-002 — GRU-64 forward-pass benchmark (NumPy vs CPU PyTorch)

> Archives were removed from the tree on 2026-12-13. They remain in Git history: `git show eea3ce5:<path> > <file>`.

Inference only: no training and no technology decision. Both runtimes use the same weights,
input pool and initial hidden state (`bench/gru.py` builds them from one explicit seed).

## What runs

- Shape: 101 inputs, GRU with 64 hidden units, linear head with 6 outputs, `float32`.
- `shared` weights: one batched call for all `N` agents per tick.
- `individual` weights: one weight set per agent, a loop over agents with batch 1.
- One tick is the decision of all `N` agents; the hidden state carries over between ticks.
- `--agents 1` is a single inference.
- Both runtimes share the same API: `prepare(weights, layout)` builds every module, tensor and
  transpose once before warmup; the measured window only calls `step(x, h)` for one tick.
- Inputs are a fixed pool of 256 ticks (seed-derived); the loop indexes it modulo 256, so no
  input generation happens inside the measured window.
- After the measured loop, 50 untimed ticks from the initial state over the pool produce the
  parity payload for every agent (`parity_shape` and `parity_f32_b64`), which lets the summarizer
  compare the math of both runtimes.

## Images and commands

Build the two images from `bench/` (network is needed only for the build):

```sh
docker build --target runtime -t ala-bench:runtime bench/
docker build --target train -t ala-bench:train bench/
```

Run one manifest (`bench/runs/` is ignored by git):

```sh
docker run --rm --network none -v "$PWD:/w" -w /w ala-bench:runtime \
  python -m bench.run --runtime numpy --agents 20 --weights shared --threads 2 \
  --iterations 300 --warmup 50 --hz 0 --seed 0 --out bench/runs/numpy-a20-shared.json
```

Use `ala-bench:train` for `--runtime torch`; the runtime image has no torch on purpose.
Under Git Bash add `MSYS_NO_PATHCONV=1` to `docker run` and mount `$(pwd -W)`.

The whole matrix (both runtimes, threads 1/2/4/8, loads `1 shared`, `20 shared`,
`20 individual`, `256 shared`) is:

- every unpaced workload runs three times (`REPEATS=3`);
- every paced workload (10 Hz and 20 Hz for 10 s at one thread for `1 shared`, `20 shared` and
  `20 individual`) is run exactly once.

```sh
bash bench/run_matrix.sh
```

It builds both images, passes `--commit`, `--dirty` and the image id, writes JSON manifests to
`bench/runs/<UTC timestamp>/`, then writes `summary.md` there. Defaults are `ITERATIONS=5000`,
`WARMUP=200`, `REPEATS=3`, `PACED_SECONDS=10`; override them in the environment.

The matrix script does not archive anything. After a run from a clean tree, archive the directory
manually; archives are tracked under `docs/results/lab-002/`:

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13-slim \
  python -m bench.archive bench/runs/<UTC timestamp> docs/results/lab-002/<name>.tar.xz
```

`bench.archive` refuses, without writing the output file, when `bench.summarize` reports a
problem, when any manifest has `dirty` other than `no`, when `commit` or `image` is `unknown`,
when the manifests span more than one commit, or when the output file already exists. The archive
contains every manifest and the `summary.md` generated from them.

Summarize an existing directory or an archive written by `bench.archive` (standard library only,
so `python:3.13-slim` is enough):

```sh
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13-slim \
  python -m bench.summarize bench/runs/<UTC timestamp>
docker run --rm --network none -v "$PWD:/w" -w /w python:3.13-slim \
  python -m bench.summarize docs/results/lab-002/<name>.tar.xz
```

It prints markdown tables with medians over repetitions and a `runs` column in both the unpaced
and the paced table. It exits non-zero when a manifest contains NaN or Infinity, when a workload
lacks NumPy or torch runs or has unequal repetition counts, when a parity payload is missing,
mistyped or badly encoded, or when the runtimes disagree on `weights_sha256`, `inputs_sha256`,
`h0_sha256` or on any decoded `parity_f32_b64` value by more than `1e-4`. Every repetition of
both runtimes is compared, not only the first.

Tests:

```sh
docker run --rm --network none -v "$PWD:/w" -w /w ala-bench:train \
  python -m unittest discover -s bench/tests -t .
docker run --rm --network none -v "$PWD:/w" -w /w ala-bench:runtime \
  python -m unittest discover -s bench/tests -t .
```

## Manifest fields

| Field | Meaning |
|---|---|
| `commit`, `dirty`, `image` | Provenance passed by the caller; `unknown` is allowed for development runs. |
| `python`, `platform`, `cpu_model` | Interpreter and host identity. |
| `cpu_flags` | Present flags from a fixed list: sse4_2, avx, avx2, fma, f16c, avx512f. |
| `mem_total_kib`, `cpu_affinity`, `cpu_max` | `/proc/meminfo`, affinity CPU count, `/sys/fs/cgroup/cpu.max` (null if absent). |
| `versions` | `numpy` version and `torch` version (null when the runtime does not import torch). |
| `blas` | BLAS name and version from `numpy.show_config(mode="dicts")`, or null. |
| `config` | Runtime, agent count, weight layout, shape, precision, threads, iterations, warmup, pacing, seed. |
| `effective_threads` | Number of threads reported by the library; see the thread note below. |
| `weights_sha256`, `inputs_sha256`, `h0_sha256` | SHA-256 of the exact arrays, including shape; `inputs_sha256` hashes the 256-tick pool; equal across runtimes for the same seed and config. |
| `parity_shape`, `parity_f32_b64` | After the measured loop: every agent's final 6 outputs followed by its 64 hidden values (`parity_shape` = `[agents, 70]`), rows of little-endian float32, base64-encoded. The summarizer compares every value of every agent. |
| `wall_us_p50`, `wall_us_p95` | Percentiles of per-tick wall time in microseconds, measured after warmup. |
| `cpu_us_per_tick` | Whole-process CPU time per tick in microseconds. |
| `ticks_per_second` | Unpaced tick rate; null when pacing is used. |
| `rss_before_work_kib` | `ru_maxrss` after imports and data generation, before `prepare`. |
| `peak_rss_kib` | Peak resident set size of the process at the end. |
| `paced` | null, or `hz`, `ticks`, `expected_ticks`, `missed_deadlines`, `lateness_us_p95`, `cpu_fraction` (CPU time / wall time). |

With `--hz > 0` the run lasts `--seconds` and ignores `--iterations` for the measured loop;
data is still generated before the measured window. Without pacing, `--iterations` timed ticks
follow `--warmup` ticks, so no input generation happens inside the measured window.

Paced ticks follow a fixed schedule `start + i * period` with no drift and no re-anchoring. A
slot is skipped and counted as missed when the tick would start more than one period late; a
tick that starts on time but finishes more than one period after its slot is also missed. Thus
`ticks` can be smaller than `expected_ticks`, and `lateness_us_p95` is the finish time minus the
scheduled start. The first paced tick uses the input row after `--warmup`, and the pool wraps
modulo 256.

## Threads

Before NumPy is imported the CLI sets `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` for the
requested `--threads`; the torch path also calls `torch.set_num_threads`. NumPy exposes no public
API for the BLAS pool size, so its `effective_threads` is the process thread count from
`/proc/self/status` read after warmup. Small matrices may keep the pool from spawning threads, so
this number is an upper bound on the pool, not a proof that the pool reached `--threads`. For
torch, `effective_threads` is `torch.get_num_threads()`.

`cpu_us_per_tick` and `paced.cpu_fraction` are whole-process CPU time: they include idle
spinning of BLAS and OpenMP worker threads. With more threads they can therefore exceed the CPU
time of the useful work, and small batches (for example `--agents 1`) may not use more than one
thread at all. Treat them as process cost, not as a lower bound of the work.

## Limitations

- The measurements come from the development machine (WSL2, Ryzen 3700X) via Docker. Container
  CPU limits, WSL2 scheduling and Docker overhead are part of the result.
- Nothing here says anything about the Wyse target; that requires a separate run on that host.
- This is inference only. Training results and any technology choice belong to LAB-003, not to
  this benchmark.
- Compare runs only when the image id, commit, seed or tree state differ as little as possible.
