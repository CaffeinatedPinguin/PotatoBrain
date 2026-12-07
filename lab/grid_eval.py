"""Environment-agnostic evaluation loop for the grid environments (E3a and E3b).

Only the duck-typed interface is used: ``episode(split, index)`` returns an object with
``optimal`` and ``begin()``; the session exposes ``observation()`` and
``step(action) -> (reward, done)``.  ``agent.reset()`` runs before every episode.
"""

from __future__ import annotations

import hashlib
import struct
import sys
import time
from dataclasses import dataclass
from typing import Any

from .env import SPLITS


@dataclass(frozen=True)
class Result:
    success: float
    spl: float
    trace_sha256: str
    cpu_us_per_act: float
    peak_rss_kib: int


def _peak_rss_kib() -> int:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows-only fallback
        return 0
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value // 1024 if sys.platform == "darwin" else value)


def evaluate(
    environment: Any,
    agent: Any,
    split: str,
    episodes: int,
    allow_test: bool = False,
    start: int = 0,
) -> Result:
    """Run episodes ``start .. start + episodes - 1``; report the measured metrics.

    With ``start=0`` the trace is exactly the historical one.  ``cpu_us_per_act`` averages the
    agent's decision time over non-forced (query) steps only; forced tour steps still appear in
    the trace but count neither here nor in SPL.
    """
    if split not in SPLITS:
        raise ValueError(f"unknown split: {split!r}")
    if split == "test" and not allow_test:
        raise ValueError("split 'test' requires allow_test=True")
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if not isinstance(start, int) or start < 0:
        raise ValueError("start must be a non-negative integer")
    trace = hashlib.sha256(split.encode("ascii"))
    successes, spl_sum, acts, cpu_ns = 0, 0.0, 0, 0
    for index in range(start, start + episodes):
        episode = environment.episode(split, index)
        session = episode.begin()
        agent.reset()
        trace.update(b"episode" + struct.pack("<Q", index))
        reward, done, steps = 0, False, 0
        while not done:
            observation = session.observation()
            forced = bool(getattr(session, "forced", False))
            started = time.process_time_ns()
            action = agent.act(observation)
            elapsed = time.process_time_ns() - started
            if not forced:
                cpu_ns += elapsed
                acts += 1
            reward, done = session.step(action)
            if not forced:
                steps += 1
            agent.observe(reward, done)
            trace.update(bytes(observation) + struct.pack("<ii", action, reward))
        if reward == 1:
            successes += 1
            spl_sum += episode.optimal / steps
    return Result(
        successes / episodes,
        spl_sum / episodes,
        trace.hexdigest(),
        cpu_ns / acts / 1000.0,
        _peak_rss_kib(),
    )
