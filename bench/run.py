"""GRU-64 inference benchmark CLI: ``python -m bench.run``.

The NumPy runtime path never imports torch; the torch path exists only in the train image
(ADR 0006). Thread environment variables are set before NumPy is imported.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Callable

UNKNOWN = "unknown"
CPU_FLAGS = ("sse4_2", "avx", "avx2", "fma", "f16c", "avx512f")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bench.run", description=__doc__)
    parser.add_argument("--runtime", required=True, choices=("numpy", "torch"))
    parser.add_argument("--agents", type=int, default=1)
    parser.add_argument("--weights", choices=("shared", "individual"), default="shared")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--hz", type=float, default=0.0, help="0 means unpaced")
    parser.add_argument("--seconds", type=float, default=10.0, help="for --hz > 0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--commit", default=UNKNOWN)
    parser.add_argument("--dirty", choices=("yes", "no", UNKNOWN), default=UNKNOWN)
    parser.add_argument("--image", default=UNKNOWN)
    parser.add_argument("--out", required=True, help="output JSON manifest")
    return parser


def _validate(args: argparse.Namespace) -> str | None:
    if args.agents < 1:
        return "agents must be at least 1"
    if args.threads < 1:
        return "threads must be at least 1"
    if args.iterations < 1:
        return "iterations must be at least 1"
    if args.warmup < 0:
        return "warmup must be non-negative"
    if args.hz < 0:
        return "hz must be non-negative"
    if args.hz > 0 and args.seconds <= 0:
        return "seconds must be positive when hz > 0"
    return None


def _configure_numpy_threads(threads: int) -> None:
    """Must run before ``import numpy``; the OpenBLAS pool reads these once."""
    os.environ["OPENBLAS_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or UNKNOWN


def _cpu_flags() -> list[str]:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as stream:
            for line in stream:
                if line.lower().startswith("flags"):
                    present = set(line.split(":", 1)[1].split())
                    return [flag for flag in CPU_FLAGS if flag in present]
    except OSError:
        pass
    return []


def _mem_total_kib() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _cpu_max() -> str | None:
    try:
        with open("/sys/fs/cgroup/cpu.max", encoding="utf-8") as stream:
            value = stream.read().strip()
    except OSError:
        return None
    return value or None


def _cpu_affinity() -> int:
    getter = getattr(os, "sched_getaffinity", None)
    if getter is not None:
        return len(getter(0))
    return os.cpu_count() or 0


def _process_threads() -> int:
    """Thread count read from /proc/self/status; fallback when the kernel does not expose it."""
    try:
        with open("/proc/self/status", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return 1


def _peak_rss_kib() -> int:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows host
        return 0
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        value //= 1024
    return int(value)


def _to_numpy(value: object) -> "object":
    """Convert a torch tensor (if any) to NumPy without importing torch on the NumPy path."""
    detach = getattr(value, "detach", None)
    if detach is not None:
        value = detach()
    cpu = getattr(value, "cpu", None)
    if cpu is not None:
        value = cpu()
    return value


def _find_blas(config: object) -> dict[str, object] | None:
    """Locate the ``blas`` entry in ``numpy.show_config(mode="dicts")`` (shape may vary)."""
    if not isinstance(config, dict):
        return None
    for key, value in config.items():
        if key.lower() == "blas" and isinstance(value, dict):
            return value
        found = _find_blas(value)
        if found is not None:
            return found
    return None


def _blas_info() -> dict[str, str | None] | None:
    """BLAS name and version from NumPy's build configuration, or null."""
    import numpy as np

    try:
        blas = _find_blas(np.show_config(mode="dicts"))
    except (AttributeError, TypeError):
        return None
    if not blas or not blas.get("name"):
        return None
    version = blas.get("version")
    return {"name": str(blas["name"]), "version": None if version is None else str(version)}


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def _paced_loop(
    hz: float,
    seconds: float,
    tick: Callable[[int], None],
    *,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    cpu_clock: Callable[[], int] = time.process_time_ns,
) -> tuple[dict[str, object], list[int], int]:
    """Run on a fixed ``start + i * period`` schedule; never re-anchor after a late tick.

    A slot is skipped (counted as missed) when the tick would start more than one period late;
    a tick that starts in time but finishes more than one period after its slot is also missed.
    """
    period = 1.0 / hz
    expected_ticks = max(1, int(math.floor(seconds * hz + 1e-9)))
    started = clock()
    lateness_us: list[float] = []
    wall_ns: list[int] = []
    cpu_ns = 0
    missed = 0
    ticks = 0
    for index in range(expected_ticks):
        scheduled = started + index * period
        now = clock()
        if scheduled > now:
            sleep(scheduled - now)
        wall_start = clock()
        if wall_start - scheduled > period:
            missed += 1  # too late to be a meaningful tick: skip this slot
            continue
        cpu_start = cpu_clock()
        tick(index)
        cpu_ns += cpu_clock() - cpu_start
        finished = clock()
        wall_ns.append(int((finished - wall_start) * 1e9))
        lateness_us.append((finished - scheduled) * 1e6)
        if finished - scheduled > period:
            missed += 1
        ticks += 1
    elapsed = clock() - started
    paced: dict[str, object] = {
        "hz": hz,
        "ticks": ticks,
        "expected_ticks": expected_ticks,
        "missed_deadlines": missed,
        "lateness_us_p95": _percentile(lateness_us, 0.95) if lateness_us else 0.0,
        "cpu_fraction": (cpu_ns / 1e9) / elapsed if elapsed > 0 else 0.0,
    }
    return paced, wall_ns, cpu_ns


def _manifest(
    args: argparse.Namespace, versions: dict[str, str | None], effective_threads: int
) -> dict[str, object]:
    from . import gru

    return {
        "commit": args.commit,
        "dirty": args.dirty,
        "image": args.image,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_model": _cpu_model(),
        "cpu_flags": _cpu_flags(),
        "mem_total_kib": _mem_total_kib(),
        "cpu_affinity": _cpu_affinity(),
        "cpu_max": _cpu_max(),
        "versions": versions,
        "config": {
            "runtime": args.runtime,
            "agents": args.agents,
            "weights": args.weights,
            "inputs": gru.INPUTS,
            "hidden": gru.HIDDEN,
            "outputs": gru.OUTPUTS,
            "precision": gru.PRECISION,
            "threads": args.threads,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "hz": args.hz,
            "seconds": args.seconds,
            "seed": args.seed,
        },
        "effective_threads": effective_threads,
        "blas": _blas_info(),
    }


def _parity(
    step: object, inputs: "object", h0: "object", ticks: int = 50
) -> tuple[list[int], str]:
    """Every agent's 6 outputs and 64 hidden values after 50 untimed ticks from h0.

    The result is the row-major ``(agents, 70)`` float32 matrix as little-endian base64.
    """
    import base64

    import numpy as np

    from . import gru

    hidden = step.start(h0)  # type: ignore[attr-defined]
    outputs = None
    for tick in range(ticks):
        outputs, hidden = step.step(inputs[tick % gru.POOL_TICKS], hidden)  # type: ignore[attr-defined]
    output_rows = np.asarray(_to_numpy(outputs), dtype=np.float32)
    hidden_rows = np.asarray(_to_numpy(hidden), dtype=np.float32)
    parity = np.ascontiguousarray(
        np.concatenate((output_rows, hidden_rows), axis=1), dtype="<f4"
    )
    encoded = base64.b64encode(parity.tobytes()).decode("ascii")
    return list(parity.shape), encoded


def _measure(args: argparse.Namespace) -> dict[str, object]:
    import numpy as np

    from . import gru

    weights = gru.make_weights(args.seed, args.agents, args.weights)
    inputs = gru.make_inputs(args.seed, args.agents)
    h0 = gru.make_h0(args.seed, args.agents)

    versions: dict[str, str | None] = {"numpy": np.__version__, "torch": None}
    if args.runtime == "torch":
        import torch

        from .torch_impl import configure, prepare

        configure(args.threads)
        versions["torch"] = torch.__version__
        effective_threads: int | None = int(torch.get_num_threads())
    else:
        from .gru import prepare

        effective_threads = None  # read after warmup from /proc/self/status

    # Everything measured later is allocated now, except what prepare itself needs.
    rss_before_work_kib = _peak_rss_kib()
    step = prepare(weights, args.weights)

    hidden = step.start(h0)
    for tick in range(args.warmup):
        _, hidden = step.step(inputs[tick % gru.POOL_TICKS], hidden)

    if effective_threads is None:
        effective_threads = _process_threads()

    wall_ns: list[int] = []
    cpu_ns = 0
    paced: dict[str, object] | None = None
    ticks_per_second: float | None = None
    if args.hz > 0:

        def paced_tick(index: int) -> None:
            nonlocal hidden
            position = (args.warmup + index) % gru.POOL_TICKS
            _, hidden = step.step(inputs[position], hidden)

        paced, wall_ns, cpu_ns = _paced_loop(args.hz, args.seconds, paced_tick)
    else:
        for tick in range(args.warmup, args.warmup + args.iterations):
            position = tick % gru.POOL_TICKS
            wall_start = time.perf_counter_ns()
            cpu_start = time.process_time_ns()
            _, hidden = step.step(inputs[position], hidden)
            cpu_ns += time.process_time_ns() - cpu_start
            wall_ns.append(time.perf_counter_ns() - wall_start)
        elapsed_s = sum(wall_ns) / 1e9
        ticks_per_second = len(wall_ns) / elapsed_s if elapsed_s > 0 else 0.0

    wall_us = [value / 1000.0 for value in wall_ns]
    parity_shape, parity_f32_b64 = _parity(step, inputs, h0)
    manifest = _manifest(args, versions, effective_threads or 1)
    manifest.update(
        {
            "weights_sha256": gru.weights_sha256(weights, args.weights),
            "inputs_sha256": gru.array_sha256(inputs),
            "h0_sha256": gru.array_sha256(h0),
            "parity_shape": parity_shape,
            "parity_f32_b64": parity_f32_b64,
            "wall_us_p50": _percentile(wall_us, 0.50),
            "wall_us_p95": _percentile(wall_us, 0.95),
            "cpu_us_per_tick": cpu_ns / len(wall_ns) / 1000.0 if wall_ns else 0.0,
            "ticks_per_second": ticks_per_second,
            "rss_before_work_kib": rss_before_work_kib,
            "peak_rss_kib": _peak_rss_kib(),
            "paced": paced,
        }
    )
    return manifest


def _serialize(manifest: dict[str, object]) -> str:
    """JSON text; ``allow_nan=False`` rejects NaN/Infinity instead of writing invalid JSON."""
    return json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _write(path: str, text: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return an exit code; an invalid run never writes the output file."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exit_code:
        return int(exit_code.code)
    problem = _validate(args)
    if problem is not None:
        print(f"bench.run: {problem}", file=sys.stderr)
        return 2
    _configure_numpy_threads(args.threads)
    manifest = _measure(args)
    try:
        text = _serialize(manifest)
    except ValueError:
        print(
            "bench.run: a result is NaN or Infinity; no manifest written",
            file=sys.stderr,
        )
        return 1
    _write(args.out, text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
