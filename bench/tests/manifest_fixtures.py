"""Standard-library builders shared by the summarize and archive tests.

The tests must run in the runtime image, which has no torch, so nothing here imports numpy or
torch; parity payloads are built with :mod:`struct` directly.
"""

from __future__ import annotations

import base64
import struct

SHA = "a" * 64
COLUMNS = 70


def parity_values(agents: int, value: float = 0.25) -> list[float]:
    return [value] * (agents * COLUMNS)


def encode_parity(values: list[float]) -> str:
    """Row-major little-endian float32, base64 as ``bench.run`` writes it."""
    return base64.b64encode(struct.pack(f"<{len(values)}f", *values)).decode("ascii")


def manifest(
    runtime: str,
    *,
    agents: int = 3,
    weights: str = "shared",
    threads: int = 2,
    hz: float = 0.0,
    iterations: int = 5,
    warmup: int = 2,
    seed: int = 5,
    weights_sha256: str = SHA,
    inputs_sha256: str = SHA,
    h0_sha256: str = SHA,
    parity: list[float] | None = None,
    parity_shape: list[int] | None = None,
    parity_f32_b64: str | None = None,
    wall_p50: float = 10.0,
    wall_p95: float = 20.0,
    paced: dict[str, object] | None = None,
    dirty: str = "no",
    commit: str = "abc123",
    image: str = "sha256:image",
) -> dict[str, object]:
    values = parity_values(agents) if parity is None else parity
    return {
        "commit": commit,
        "dirty": dirty,
        "image": image,
        "config": {
            "runtime": runtime,
            "agents": agents,
            "weights": weights,
            "inputs": 101,
            "hidden": 64,
            "outputs": 6,
            "precision": "float32",
            "threads": threads,
            "iterations": iterations,
            "warmup": warmup,
            "hz": hz,
            "seconds": 1.0,
            "seed": seed,
        },
        "weights_sha256": weights_sha256,
        "inputs_sha256": inputs_sha256,
        "h0_sha256": h0_sha256,
        "parity_shape": [agents, COLUMNS] if parity_shape is None else parity_shape,
        "parity_f32_b64": encode_parity(values) if parity_f32_b64 is None else parity_f32_b64,
        "wall_us_p50": wall_p50,
        "wall_us_p95": wall_p95,
        "cpu_us_per_tick": 5.0,
        "ticks_per_second": 100_000.0,
        "rss_before_work_kib": 1000,
        "peak_rss_kib": 2000,
        "blas": {"name": "openblas", "version": "0.3"},
        "paced": paced,
    }


def paced_run(ticks: int = 20, expected: int = 20, hz: float = 20.0) -> dict[str, object]:
    return {
        "hz": hz,
        "ticks": ticks,
        "expected_ticks": expected,
        "missed_deadlines": max(0, expected - ticks),
        "lateness_us_p95": 100.0,
        "cpu_fraction": 0.5,
    }
