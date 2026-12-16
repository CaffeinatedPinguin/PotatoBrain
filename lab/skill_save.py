"""Versioned standard-library save/resume for an I0 resident, wrapped from outside.

Explicit whitelisted JSON tags (no pickle or code objects) hold models, exact memory, contexts,
suspended search/plan, plan caches, needs, all RNG states, counters, task state and environment
rules. Writes are atomic; a checksummed latest file falls back to the previous complete save.
"""
from __future__ import annotations

import base64, hashlib, json, os, random, tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from lab.skill import Rule, World
from lab.skill_agents import ModelAgent, RandomAgent
from lab.skill_belief import TrackedContext
from lab.skill_context import ContextAgent
from lab.skill_i0 import I0Agent, RandomI0, TrueRules, _Counted
from lab.skill_latent import Cause, LatentCauseAgent
from lab.skill_latent_life import LatentModel, _EmptyModel, _SFManager
from lab.skill_model import FeatureModelAgent
from lab.skill_needs import PlanCache
from lab.skill_sf import SuccessorSolve, SuccessorSolveSet
from lab.skill_sf_i0 import SFI0Agent
from lab.skill_thinking import Searcher, Thinker

FORMAT, VERSION = "potato-skill-resident-save", 1
SCHEMA = {"name": "skill-resident-state", "version": 1}


class SaveError(ValueError):
    """Missing, corrupted, truncated or unsupported save."""


@dataclass
class NeedsState:
    start: tuple
    bits: tuple
    item: tuple
    turn: int
    rng: random.Random
    levels: list
    failed: list
    satisfied: list
    alive: int = 0
    failures: int = 0
    refills: int = 0
    unknown: int = 0
    ticks: int = 0
    cache: PlanCache | None = None
    deferred: int = 0


@dataclass
class TaskState:
    index: int = 0
    item: tuple = ()
    goal: tuple = ()
    age: int = 0
    tasks: int = 0
    actions: int = 0


class Resident:
    """I0 agent plus environment, optional needs state and task state."""
    def __init__(self, agent, env: World, needs: NeedsState | None = None,
                 task: TaskState | None = None):
        self.agent, self.env, self.needs, self.task = agent, env, needs, task


_CLASSES = {"Resident": Resident, "NeedsState": NeedsState, "TaskState": TaskState,
            "I0Agent": I0Agent, "SFI0Agent": SFI0Agent, "RandomI0": RandomI0,
            "RandomAgent": RandomAgent, "ContextAgent": ContextAgent,
            "TrackedContext": TrackedContext, "ModelAgent": ModelAgent,
            "FeatureModelAgent": FeatureModelAgent, "TrueRules": TrueRules, "World": World,
            "Rule": Rule, "Thinker": Thinker, "Searcher": Searcher, "PlanCache": PlanCache,
            "SuccessorSolve": SuccessorSolve, "SuccessorSolveSet": SuccessorSolveSet,
            "_Counted": _Counted, "Cause": Cause, "LatentCauseAgent": LatentCauseAgent,
            "LatentModel": LatentModel, "_EmptyModel": _EmptyModel, "_SFManager": _SFManager}


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _rng(data) -> random.Random:
    if not isinstance(data, list) or len(data) != 3:
        raise SaveError("bad RNG state")
    try:
        rng = random.Random()
        rng.setstate((int(data[0]), tuple(int(x) for x in data[1]), data[2]))
        return rng
    except Exception as error:
        raise SaveError(f"bad RNG state: {error}") from error


def _pack(obj, seen: dict, nodes: list):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return {"$": "bytearray" if isinstance(obj, bytearray) else "bytes",
                "v": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, tuple):
        return {"$": "tuple", "v": [_pack(x, seen, nodes) for x in obj]}
    if isinstance(obj, list):
        return [_pack(x, seen, nodes) for x in obj]
    if isinstance(obj, set):
        return {"$": "set", "v": [_pack(x, seen, nodes) for x in sorted(obj)]}
    if isinstance(obj, deque):
        return {"$": "deque", "v": [_pack(x, seen, nodes) for x in obj]}
    if isinstance(obj, random.Random):
        key = id(obj)
        if key in seen:
            return {"$": "ref", "id": seen[key]}
        index = len(nodes)
        seen[key] = index
        version, internal, gauss = obj.getstate()
        nodes.append({"$": "rng", "v": [version, list(internal), gauss]})
        return {"$": "ref", "id": index}
    if isinstance(obj, dict):
        return {"$": "dict", "v": [[_pack(k, seen, nodes), _pack(v, seen, nodes)]
                                   for k, v in obj.items()]}
    name = type(obj).__name__
    if name not in _CLASSES:
        raise SaveError(f"unsupported type {name}")
    key = id(obj)
    if key in seen:
        return {"$": "ref", "id": seen[key]}
    index = len(nodes)
    seen[key] = index
    nodes.append(None)
    fields = {k: _pack(v, seen, nodes) for k, v in sorted(vars(obj).items())
              if not ((name == "PlanCache" and k in ("predict", "last_verify_ns"))
                      or (name == "I0Agent" and k == "last_verify_ns"))}
    nodes[index] = {"$": "obj", "cls": name, "f": fields}
    return {"$": "ref", "id": index}


def _unpack(payload: dict) -> Resident:
    nodes, memo = payload.get("objects"), {}
    if not isinstance(nodes, list):
        raise SaveError("missing object table")

    def unpack(value):
        if isinstance(value, list):
            return [unpack(x) for x in value]
        if not isinstance(value, dict):
            return value
        tag = value.get("$")
        if tag in ("tuple", "set", "deque"):
            values = (unpack(x) for x in value["v"])
            return {"tuple": tuple, "set": set, "deque": deque}[tag](values)
        if tag in ("bytes", "bytearray"):
            decoded = base64.b64decode(value["v"].encode("ascii"))
            return bytearray(decoded) if tag == "bytearray" else decoded
        if tag == "rng":
            return _rng(value["v"])
        if tag == "dict":
            return {unpack(k): unpack(v) for k, v in value["v"]}
        if tag == "ref":
            return ref(int(value["id"]))
        raise SaveError(f"bad value tag {tag!r}")

    def ref(index: int):
        if index in memo:
            return memo[index]
        if not 0 <= index < len(nodes) or not isinstance(nodes[index], dict):
            raise SaveError("bad object reference")
        node = nodes[index]
        if node.get("$") == "rng":
            memo[index] = _rng(node["v"])
            return memo[index]
        cls = _CLASSES.get(node.get("cls"))
        if cls is None:
            raise SaveError(f"unknown class {node.get('cls')!r}")
        obj = cls.__new__(cls)
        memo[index] = obj
        for name, value in node.get("f", {}).items():
            object.__setattr__(obj, name, unpack(value))
        return obj

    root = unpack(payload.get("root"))
    if not isinstance(root, Resident):
        raise SaveError("root is not a Resident")
    for obj in memo.values():
        if isinstance(obj, PlanCache):
            owner = getattr(obj, "owner", None)
            obj.predict = owner.predict if owner is not None else root.agent.predict
            for name, value in (("verify_nodes", 0), ("last_verify_nodes", 0),
                                ("last_verify_ns", 0)):
                if not hasattr(obj, name):
                    setattr(obj, name, value)
        elif isinstance(obj, _Counted) and isinstance(root.agent, I0Agent):
            obj.stats = root.agent.stats
            obj.tried = getattr(obj.model, "tried", obj.tried)
        elif isinstance(obj, I0Agent):
            for name, value in (("last_verify_nodes", 0), ("last_verify_ns", 0),
                                ("_tick_nodes", 0)):
                if not hasattr(obj, name):
                    setattr(obj, name, value)
        elif isinstance(obj, Thinker) and not hasattr(obj, "pending_verify"):
            obj.pending_verify = ()
        elif isinstance(obj, Searcher):
            for name, value in (("verify_cursor", 0), ("verify_phase", False)):
                if not hasattr(obj, name):
                    setattr(obj, name, value)
    return root


def _encode_state(resident: Resident) -> dict:
    nodes = []
    return {"objects": nodes, "root": _pack(resident, {}, nodes)}


def state_hash(resident: Resident) -> str:
    return hashlib.sha256(_canonical(_encode_state(resident))).hexdigest()


def _record(resident: Resident) -> dict:
    state = _encode_state(resident)
    return {"format": FORMAT, "version": VERSION, "schema": SCHEMA,
            "checksum": hashlib.sha256(_canonical(state)).hexdigest(), "state": state}


def _decode_bytes(raw: bytes) -> Resident:
    try:
        record = json.loads(raw.decode("utf-8"))
    except Exception as error:
        raise SaveError(f"invalid JSON save: {error}") from error
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise SaveError("unknown save format")
    if record.get("version") != VERSION or record.get("schema") != SCHEMA:
        raise SaveError("unsupported save version/schema")
    state = record.get("state")
    if not isinstance(state, dict):
        raise SaveError("missing state")
    if record.get("checksum") != hashlib.sha256(_canonical(state)).hexdigest():
        raise SaveError("checksum mismatch")
    try:
        return _unpack(state)
    except SaveError:
        raise
    except Exception as error:
        raise SaveError(f"corrupt state: {error}") from error


def _atomic_bytes(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save(path, resident: Resident) -> Path:
    """Write atomically; keep the last complete file as `.prev` before replacing it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _canonical(_record(resident)) + b"\n"
    previous = Path(str(path) + ".prev")
    if path.exists():
        try:
            old = path.read_bytes()
            _decode_bytes(old)
        except (OSError, SaveError):
            old = None
        if old is not None:
            _atomic_bytes(previous, old)
    _atomic_bytes(path, data)
    return path


def load_with_source(path) -> tuple[Resident, Path]:
    path = Path(path)
    errors = []
    for candidate in (path, Path(str(path) + ".prev")):
        try:
            raw = candidate.read_bytes()
        except OSError as error:
            errors.append(f"{candidate.name}: {error}")
            continue
        try:
            return _decode_bytes(raw), candidate
        except SaveError as error:
            errors.append(f"{candidate.name}: {error}")
    raise SaveError("no complete save: " + "; ".join(errors))


def load(path) -> Resident:
    return load_with_source(path)[0]


def load_exact(path) -> Resident:
    try:
        raw = Path(path).read_bytes()
    except OSError as error:
        raise SaveError(str(error)) from error
    return _decode_bytes(raw)
