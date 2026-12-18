"""LOOP1 S0 organism-environment contract: brain stubs, runner, evaluator and save/restore.

World, body, brain and evaluator are separate objects with separate snapshots and RNGs.
The runner passes only the whitelisted ``Observation`` to the brain, never the world, body,
seed, hidden truth or evaluator.  ``test`` is refused by world construction and evaluation.
Random and reactive brains are test stubs, not a candidate architecture or a study.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path

from lab.loop1_world import (Body, CONSUME, Observation, World, evaluator_seed, rng_from_state,
                             rng_state)

OBSERVATION_KEYS = ("version", "sensor_patch", "own_needs", "last_outcome", "done")
COUNTER_KEYS = ("own_exp", "delivered_exp", "updates", "replays", "predictions", "decisions")
FORMAT, VERSION = "potato-loop1-state", 1
SCHEMA = {"name": "loop1-s0-state", "version": 1}


class StateError(ValueError):
    """Missing, corrupted, incompatible or unknown state."""


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha256_json(obj) -> str:
    return hashlib.sha256(canonical(obj)).hexdigest()


def component_hashes(runner: "Runner") -> dict:
    return {"world": sha256_json(runner.world.snapshot()),
            "body": sha256_json(runner.body.snapshot()),
            "brain": sha256_json(runner.brain.snapshot()),
            "evaluator": sha256_json(runner.evaluator.snapshot()),
            "all": sha256_json(runner.snapshot())}


class Brain:
    """Minimal observation-only brain interface with separate experience counters."""

    kind = "base"

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.counters = {name: 0 for name in COUNTER_KEYS}

    def _decide(self) -> None:
        self.counters["decisions"] += 1

    def _experience(self) -> None:
        self.counters["own_exp"] += 1
        self.counters["delivered_exp"] += 1

    def act(self, observation: Observation) -> int:
        raise NotImplementedError

    def observe(self, observation: Observation, action: int, next_observation: Observation,
                outcome: str, done: bool) -> None:
        raise NotImplementedError

    def snapshot(self) -> dict:
        return {"version": 1, "kind": self.kind, "seed": self.seed,
                "counters": dict(self.counters), "rng": rng_state(self.rng)}

    def restore(self, snap: dict) -> None:
        if snap.get("version") != 1 or snap.get("kind") != self.kind:
            raise ValueError("unsupported brain snapshot")
        self.seed = int(snap["seed"])
        counters = snap["counters"]
        if not isinstance(counters, dict) or set(counters) != set(COUNTER_KEYS):
            raise ValueError("bad brain counters")
        self.counters = {name: int(counters[name]) for name in COUNTER_KEYS}
        self.rng = rng_from_state(snap["rng"])


class RandomBrain(Brain):
    """Test stub: uniform legal action from its own seeded stream."""

    kind = "random"

    def act(self, observation: Observation) -> int:
        self._decide()
        return self.rng.randrange(6)

    def observe(self, observation, action, next_observation, outcome, done) -> None:
        self._experience()


class ReactiveBrain(Brain):
    """Test stub: memoryless move toward a visible matching resource and consume it."""

    kind = "reactive"

    def act(self, observation: Observation) -> int:
        self._decide()
        patch, needs = observation.sensor_patch, observation.own_needs
        side = math.isqrt(len(patch))
        radius = side // 2
        need = 0 if needs[0] <= needs[1] else 1
        code = 3 + need
        best = None
        for index, value in enumerate(patch):
            if value != code:
                continue
            dr, dc = index // side - radius, index % side - radius
            key = (max(abs(dr), abs(dc)), abs(dr) + abs(dc), index)
            if best is None or key < best[0]:
                best = (key, dr, dc)
        if best is None:
            return 4
        _, dr, dc = best
        if dr == 0 and dc == 0:
            return CONSUME
        if dr < 0:
            return 0
        if dr > 0:
            return 2
        if dc > 0:
            return 1
        return 3

    def observe(self, observation, action, next_observation, outcome, done) -> None:
        self._experience()


BRAIN_KINDS = {"random": RandomBrain, "reactive": ReactiveBrain}


def make_brain(kind: str, seed: int = 0) -> Brain:
    if kind not in BRAIN_KINDS:
        raise ValueError(f"unknown brain kind: {kind!r}")
    return BRAIN_KINDS[kind](seed)


class Evaluator:
    """Evaluator-only metrics and RNG; never passed to the brain."""

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.steps = self.alive_steps = self.moves = self.blocked = self.stays = 0
        self.invalid = self.no_resource = self.need_failures = 0
        self.consumes_A = self.consumes_B = 0

    def record(self, world: World, body: Body, action: int, outcome: str, done: bool) -> None:
        self.steps += 1
        self.alive_steps += int(body.alive)
        if outcome == "moved":
            self.moves += 1
        elif outcome == "blocked":
            self.blocked += 1
        elif outcome == "stayed":
            self.stays += 1
        elif outcome == "invalid":
            self.invalid += 1
        elif outcome == "no_resource":
            self.no_resource += 1
        elif outcome == "consumed_A":
            self.consumes_A += 1
        elif outcome == "consumed_B":
            self.consumes_B += 1
        if done and not body.alive:
            self.need_failures += 1

    def summary(self) -> dict:
        return {"steps": self.steps, "alive_steps": self.alive_steps, "moves": self.moves,
                "blocked": self.blocked, "stays": self.stays, "invalid": self.invalid,
                "no_resource": self.no_resource, "consumes_A": self.consumes_A,
                "consumes_B": self.consumes_B, "need_failures": self.need_failures}

    def snapshot(self) -> dict:
        return {"version": 1, "seed": self.seed, "rng": rng_state(self.rng),
                **self.summary()}

    def restore(self, snap: dict) -> None:
        if snap.get("version") != 1:
            raise ValueError("unsupported evaluator snapshot")
        self.seed = int(snap["seed"])
        self.rng = rng_from_state(snap["rng"])
        summary = self.summary()
        for name in summary:
            summary[name] = int(snap[name])
        self.__dict__.update(summary)

    @classmethod
    def from_snapshot(cls, snap: dict) -> "Evaluator":
        evaluator = cls(0)
        evaluator.restore(snap)
        return evaluator


def _chain(previous: str, item) -> str:
    return hashlib.sha256(bytes.fromhex(previous) + canonical(item)).digest().hex()


class Runner:
    """Separates world, body, brain and evaluator; records one transition per step."""

    def __init__(self, world: World, body: Body, brain: Brain,
                 evaluator: Evaluator | None = None):
        self.world, self.body, self.brain = world, body, brain
        self.evaluator = evaluator if evaluator is not None else Evaluator(
            evaluator_seed(world.split, world.index))
        self.trace_hash = hashlib.sha256(b"loop1-trace-v1").hexdigest()
        self.actions_hash = hashlib.sha256(b"loop1-actions-v1").hexdigest()

    def step(self) -> tuple[int, Observation, str, bool]:
        observation = self.world.observe(self.body)
        action = self.brain.act(observation)
        next_observation, done = self.world.step(self.body, action)
        outcome = next_observation.last_outcome
        self.brain.observe(observation, action, next_observation, outcome, done)
        self.evaluator.record(self.world, self.body, action, outcome, done)
        self.trace_hash = _chain(self.trace_hash,
                                 {"obs": observation.as_dict(), "action": action,
                                  "next": next_observation.as_dict()})
        self.actions_hash = _chain(self.actions_hash, action)
        return action, next_observation, outcome, done

    def run(self, ticks: int) -> list[int]:
        actions: list[int] = []
        for _ in range(ticks):
            action, _, _, done = self.step()
            actions.append(action)
            if done:
                break
        return actions

    def snapshot(self) -> dict:
        return {"format": FORMAT, "version": VERSION, "schema": SCHEMA,
                "world": self.world.snapshot(), "body": self.body.snapshot(),
                "brain": self.brain.snapshot(), "evaluator": self.evaluator.snapshot(),
                "trace_hash": self.trace_hash, "actions_hash": self.actions_hash}

    @classmethod
    def from_state(cls, state: dict, brain: Brain | None = None) -> "Runner":
        if (state.get("version") != VERSION or state.get("schema") != SCHEMA
                or state.get("format") != FORMAT):
            raise StateError("unsupported loop1 state version/schema")
        try:
            world = World.from_snapshot(state["world"])
            body = Body.from_snapshot(state["body"])
            evaluator = Evaluator.from_snapshot(state["evaluator"])
        except (KeyError, TypeError, ValueError) as error:
            raise StateError(f"bad loop1 state: {error}") from error
        if brain is None:
            snap = state.get("brain")
            kind = snap.get("kind") if isinstance(snap, dict) else None
            if kind not in BRAIN_KINDS:
                raise StateError(f"unknown brain kind: {kind!r}")
            brain = BRAIN_KINDS[kind]()
            try:
                brain.restore(snap)
            except (KeyError, TypeError, ValueError) as error:
                raise StateError(f"bad brain snapshot: {error}") from error
        trace, actions = state.get("trace_hash"), state.get("actions_hash")
        if not isinstance(trace, str) or not isinstance(actions, str):
            raise StateError("missing trace/action hash")
        runner = cls(world, body, brain, evaluator)
        runner.trace_hash, runner.actions_hash = trace, actions
        return runner


def swap_brain(state: dict, brain_factory) -> Runner:
    """Restore the same world/body/evaluator snapshots with a fresh brain (no old memory)."""
    brain = brain_factory()
    if not isinstance(brain, Brain):
        raise TypeError("brain_factory must return a Brain")
    return Runner.from_state(state, brain=brain)


def _record(runner: Runner) -> dict:
    state = runner.snapshot()
    return {"format": FORMAT, "version": VERSION, "schema": SCHEMA,
            "checksum": sha256_json(state), "state": state}


def _decode(raw: bytes) -> Runner:
    try:
        record = json.loads(raw.decode("utf-8"))
    except Exception as error:
        raise StateError(f"invalid JSON state: {error}") from error
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise StateError("unknown state format")
    if record.get("version") != VERSION or record.get("schema") != SCHEMA:
        raise StateError("unsupported state version/schema")
    state = record.get("state")
    if not isinstance(state, dict):
        raise StateError("missing state")
    if record.get("checksum") != sha256_json(state):
        raise StateError("state checksum mismatch")
    return Runner.from_state(state)


def _atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_state(path, runner: Runner) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = canonical(_record(runner)) + b"\n"
    previous = Path(str(path) + ".prev")
    if path.exists():
        try:
            old = path.read_bytes()
            _decode(old)
            _atomic(previous, old)
        except (OSError, StateError):
            pass
    _atomic(path, data)
    return path


def load_state(path) -> Runner:
    path = Path(path)
    errors = []
    for candidate in (path, Path(str(path) + ".prev")):
        try:
            return _decode(candidate.read_bytes())
        except (OSError, StateError) as error:
            errors.append(f"{candidate.name}: {error}")
    raise StateError("no complete state: " + "; ".join(errors))
