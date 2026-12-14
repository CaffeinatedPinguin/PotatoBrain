"""A10: planning CPU, memory and node-budget effectiveness on deterministic val maps.

A* is compared with a bounded uninformed alternative (zero-heuristic A*, same node
cap). Measurements cover private map memory, node-budget success/SPL and exhaustion,
budget exhaustion and real stale-plan invalidation/replan on the Ryzen container only.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import sys
import time
import tracemalloc

from . import grid
from .env import derive_seed
from .rung6 import BoundedPlanner, e3_table_lines, result_checksum, run_e3

DEFAULT_NODE_BUDGETS = (64, 256, 1024, 4096, 16384)
DEFAULT_BUDGET_SIZES = (128, 512, 1024, 4096)
CLEAN_COMMAND = (
    'C=$(git rev-parse --verify HEAD) || exit 1; D=unknown; '
    'if S=$(git status --porcelain -- . ":(exclude)docs/results/lab-009/a10-val-manifest.txt"); then [ -z "$S" ] && D=no || D=yes; else exit 1; fi; '
    'mkdir -p lab/runs/lab-009 && docker run --rm --network none -v "$PWD:/w" -w /w '
    'python:3.13.18-slim python -m lab.a10 --commit "$C" --dirty "$D" '
    '--image python:3.13.18-slim --sizes 128,512,1024,4096 --budget-sizes 128,512,1024,4096 '
    '--pending 1,4,16,64 --budgets 64,256,1024,4096,16384 --repeats 20 --e3-episodes 50 '
    '--out lab/runs/lab-009/a10-val.json --manifest docs/results/lab-009/a10-val-manifest.txt')


class PrivateMap:
    """Dense private per-resident map: one byte per cell."""

    def __init__(self, size: int) -> None:
        if not isinstance(size, int) or size < 5:
            raise ValueError("map size must be an integer of at least 5")
        self.size, self.cells = size, bytearray(size * size)
    def __contains__(self, cell: tuple[int, int]) -> bool:
        return self.cells[cell[0] * self.size + cell[1]] != 0
    def memory_bytes(self) -> int:
        return sys.getsizeof(self.cells)


def _wall_map(size: int) -> PrivateMap:
    result = PrivateMap(size)
    result.cells = bytearray(b"\x01") * (size * size)
    return result


def val_map(size: int, index: int = 0, branching: int = 2, length: int | None = None) -> PrivateMap:
    """Val-derived corridor map; branching is maximum free degree 2, 3 or 4."""
    if branching not in (2, 3, 4):
        raise ValueError("branching must be 2, 3 or 4")
    length = size - 6 if length is None else length
    if not 8 <= length <= size - 6:
        raise ValueError("length must fit inside the map")
    rng = random.Random(derive_seed("a10-map", size, "val", index))
    result, row, col0 = _wall_map(size), rng.randrange(4, size - 4), 2

    def carve(r: int, c: int) -> None:
        result.cells[r * size + c] = 0

    for col in range(col0, col0 + length + 1):
        carve(row, col)
    if branching >= 3:
        for col in range(col0 + 3, col0 + length, 5):
            signs = (1, -1) if branching == 4 else ((1,) if rng.random() < 0.5 else (-1,))
            for sign in signs:
                for depth in range(1, 4):
                    carve(row + sign * depth, col)
    result.start, result.target, result.branching = (row, col0), (row, col0 + length), branching
    return result


def _stats(samples_ns: list[int]) -> dict[str, float]:
    micros = sorted(value / 1000.0 for value in samples_ns)
    middle = len(micros) // 2
    median = micros[middle] if len(micros) % 2 else (micros[middle - 1] + micros[middle]) / 2.0
    return {
        "mean_us": round(sum(micros) / len(micros), 3),
        "median_us": round(median, 3),
        "p95_us": round(micros[max(0, min(len(micros) - 1, math.ceil(0.95 * len(micros)) - 1))], 3),
        "max_us": round(micros[-1], 3),
    }


def _measure(make_planner, repeats: int) -> dict[str, object]:
    samples, plan = [], None
    for _ in range(repeats):
        planner = make_planner()
        started = time.process_time_ns()
        plan = planner.run()
        samples.append(time.process_time_ns() - started)
    tracemalloc.start()
    make_planner().run()
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"status": planner.status, "nodes": planner.nodes,
            "plan_length": len(plan) if plan is not None else None,
            **_stats(samples), "peak_kib": round(peak / 1024.0, 3)}


def _bypass_map(size: int) -> tuple[PrivateMap, tuple[int, int], tuple[int, int]]:
    result, row = _wall_map(size), size // 2
    for r in (row, row + 2):
        for col in range(2, size - 2):
            result.cells[r * size + col] = 0
    for col in (2, size - 3):
        for r in (row, row + 1, row + 2):
            result.cells[r * size + col] = 0
    return result, (row, 2), (row, size - 3)


def node_budget_curve(size: int, budgets: tuple[int, ...]) -> list[dict[str, object]]:
    """Success/SPL and exhaustion on four corridor tasks per node budget."""
    corridor = val_map(size, index=11, branching=4, length=size - 6)
    row, col0 = corridor.start
    tasks = [(f"{share:.2f}", (row, col0 + max(4, int((size - 6) * share))))
             for share in (0.25, 0.50, 0.75, 1.0)]
    rows = []
    for algorithm, heuristic in (("astar", None), ("bounded_bfs", lambda cell: 0)):
        for budget in budgets:
            found, spl, exhausted, samples, nodes = 0, 0.0, 0, [], []
            for _label, target in tasks:
                optimal = target[1] - col0
                planner = BoundedPlanner(corridor, size, corridor.start, 1, target, budget, heuristic)
                started = time.process_time_ns()
                plan = planner.run()
                samples.append(time.process_time_ns() - started)
                nodes.append(planner.nodes)
                if plan is not None and planner.status == "found":
                    found += 1
                    spl += optimal / max(1, len(plan))
                elif planner.status == "exhausted":
                    exhausted += 1
            rows.append({
                "size": size, "algorithm": algorithm, "budget": budget, "tasks": len(tasks),
                "found": found, "success": round(found / len(tasks), 3), "spl": round(spl / len(tasks), 3),
                "exhausted": exhausted, "mean_nodes": round(sum(nodes) / len(nodes), 1),
                **_stats(samples)})
    return rows


def stale_plan_demo(size: int) -> dict[str, object]:
    """Execute a real old plan against a mutated map, then replan and execute the detour."""
    bypass, start, target = _bypass_map(size)
    old = BoundedPlanner(bypass, size, start, 1, target, size * 20)
    old_plan = old.run()
    if old_plan is None:
        return {"size": size, "old_plan_length": None, "old_plan_reached_before": False,
                "old_plan_bumped": False, "old_plan_failed": True, "replanned_status": old.status,
                "new_plan_length": None, "detoured": False, "new_plan_reached": False}
    pos, heading, path = start, 1, [start]
    for action in old_plan:
        pos, heading, _bumped = grid.move(bypass, size, pos, heading, action)
        path.append(pos)
    reached_before = pos == target
    middle = path[len(path) // 2]
    bypass.cells[middle[0] * size + middle[1]] = 1
    pos, heading, bumped, reached = start, 1, False, False
    for action in old_plan:
        pos, heading, bumped = grid.move(bypass, size, pos, heading, action)
        if bumped or pos == target:
            reached = pos == target
            break
    new = BoundedPlanner(bypass, size, pos, heading, target, size * 20)
    new_plan = new.run()
    pos2, heading2, reached_new = pos, heading, False
    if new_plan is not None:
        for action in new_plan:
            pos2, heading2, bumped2 = grid.move(bypass, size, pos2, heading2, action)
            if bumped2 or pos2 == target:
                reached_new = pos2 == target
                break
    return {
        "size": size, "old_plan_length": len(old_plan), "old_plan_reached_before": reached_before,
        "old_plan_bumped": bumped, "old_plan_failed": not reached, "replanned_status": new.status,
        "new_plan_length": len(new_plan) if new_plan is not None else None,
        "detoured": bool(new_plan is not None and len(new_plan) > len(old_plan)),
        "new_plan_reached": reached_new,
    }


def run_benchmark(
    sizes: tuple[int, ...] = (128, 512, 1024, 4096),
    repeats: int = 15,
    pending_counts: tuple[int, ...] = (1, 4, 16, 64),
    lengths: list[int] | None = None,
    budget_sizes: tuple[int, ...] = DEFAULT_BUDGET_SIZES,
    node_budgets: tuple[int, ...] = DEFAULT_NODE_BUDGETS,
) -> dict[str, object]:
    if repeats < 1 or any(size < 32 for size in sizes + budget_sizes):
        raise ValueError("repeats must be >= 1 and map sizes >= 32")
    out: dict[str, object] = {
        "split": "val", "map_sizes": list(sizes), "budget_sizes": list(budget_sizes),
        "repeats": repeats, "node_budgets": list(node_budgets),
        "private_map_memory": {}, "plan_length": [], "branching": [],
        "pending_plans": [], "node_budget": [], "stale_plan": [],
    }
    for size in sorted(set(sizes) | set(budget_sizes) | {128, 512, 1024, 4096}):
        private = PrivateMap(size)
        out["private_map_memory"][str(size)] = {
            "buffer_bytes": size * size, "measured_bytes": private.memory_bytes()}
    for size in budget_sizes:
        out["node_budget"].extend(node_budget_curve(size, node_budgets))
    algorithms = (("astar", None), ("bounded_bfs", lambda cell: 0))
    for size in sizes:
        axis_lengths = lengths or sorted({max(8, int((size - 6) * share)) for share in (0.125, 0.375, 0.75)})
        for length in axis_lengths:
            private = val_map(size, index=0, branching=2, length=length)
            budget = max(256, length * 16)
            for algorithm, heuristic in algorithms:
                row = _measure(lambda p=private, h=heuristic, b=budget: BoundedPlanner(
                    p, size, p.start, 1, p.target, b, h), repeats)
                out["plan_length"].append({
                    "size": size, "requested_length": length, "algorithm": algorithm, "budget": budget, **row})
        length = max(16, (size - 6) // 2)
        for branching in (2, 3, 4):
            private = val_map(size, index=branching, branching=branching, length=length)
            budget = max(256, length * 16)
            for algorithm, heuristic in algorithms:
                row = _measure(lambda p=private, h=heuristic, b=budget: BoundedPlanner(
                    p, size, p.start, 1, p.target, b, h), repeats)
                out["branching"].append({
                    "size": size, "branching": branching, "algorithm": algorithm, "budget": budget, **row})
        corridor = val_map(size, index=9, branching=2, length=size - 6)
        for pending in pending_counts:
            def make_planners() -> list[BoundedPlanner]:
                span = max(1, (size - 6) // 2)
                return [BoundedPlanner(corridor, size, (corridor.start[0], corridor.start[1] + (i % span)),
                                       1, corridor.target, (size - 6) * 4) for i in range(pending)]
            planners, samples, calls = make_planners(), [], 0
            total = time.process_time_ns()
            while any(planner.status == "searching" for planner in planners):
                for planner in planners:
                    if planner.status == "searching":
                        started = time.process_time_ns()
                        planner.step(16)
                        samples.append(time.process_time_ns() - started)
                        calls += 1
            total_us = (time.process_time_ns() - total) / 1000.0
            completed = sum(planner.status == "found" for planner in planners)
            expanded = sum(planner.nodes for planner in planners)
            tracemalloc.start()
            memory_planners = make_planners()
            while any(planner.status == "searching" for planner in memory_planners):
                for planner in memory_planners:
                    if planner.status == "searching":
                        planner.step(16)
            _current, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            out["pending_plans"].append({
                "size": size, "pending": pending, "completed": completed, "expanded_nodes": expanded,
                "step_nodes": 16, "calls": calls, "total_cpu_us": round(total_us, 3),
                **_stats(samples), "peak_kib": round(peak / 1024.0, 3)})
        private = val_map(size, index=3, branching=2, length=size - 6)
        cancelled = BoundedPlanner(private, size, private.start, 1, private.target, (size - 6) * 4)
        cancelled.step(3)
        cancel_status = cancelled.cancel()
        resumed_plan = cancelled.resume().run()
        out["stale_plan"].append({
            "size": size,
            "resume": {"status_after_cancel": cancel_status, "status_after_resume": cancelled.status,
                       "resumed_nodes": cancelled.nodes,
                       "plan_length": len(resumed_plan) if resumed_plan is not None else None},
            "stale": stale_plan_demo(size)})
    return out


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _wide(rows, key_names, split_key, split_values, fields):
    buckets = {}
    for row in rows:
        buckets.setdefault(tuple(str(row[k]) for k in key_names), {})[str(row[split_key])] = row
    lines = ["\t".join(list(key_names) + [f"{label}:{field}" for label in split_values for field in fields])]
    for key, group in buckets.items():
        cells = list(key)
        for label in split_values:
            cells += [str(group.get(label, {}).get(field, "")) for field in fields]
        lines.append("\t".join(cells))
    return lines


def write_record(result: dict[str, object], out_path: str, manifest_path: str | None,
                 command: str, image: str, pilot: bool,
                 commit: str | None = None, dirty: str | None = None,
                 e3_result: dict[str, object] | None = None) -> dict[str, object]:
    commit = commit or "unknown"
    dirty = dirty or "unknown"
    if not pilot and (commit == "unknown" or dirty != "no"):
        raise RuntimeError("clean tree with known --commit and --dirty no required (or pass --pilot)")
    digest = result_checksum(result)
    metadata = {
        "commit": commit, "dirty": dirty, "image": image, "python": platform.python_version(),
        "platform": platform.platform(), "cpu_model": _cpu_model(), "pilot": "yes" if pilot else "no",
        "split": result["split"], "map_sizes": result["map_sizes"],
        "budget_sizes": result["budget_sizes"], "repeats": result["repeats"],
        "node_budgets": result["node_budgets"], "command": command, "result_sha256": digest,
        "output": out_path, "clean_command": CLEAN_COMMAND}
    if e3_result is not None:
        metadata["e3_episodes"] = e3_result["episodes"]
        metadata["e3_result_sha256"] = result_checksum(e3_result)
    record = dict(result)
    if e3_result is not None:
        record["e3"] = e3_result
    record["manifest"] = metadata
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    if manifest_path is not None:
        head = f"# LAB-009 A10 val run ({'noisy pilot' if pilot else 'clean-tree final'})"
        lines = [head] + [f"{key}: {metadata[key]}" for key in metadata]
        metrics = ("budget", "status", "nodes", "plan_length", "mean_us", "median_us", "p95_us", "max_us", "peak_kib")
        lines += ["## private_map_memory", "size\tbuffer_bytes\tmeasured_bytes"] + [
            f"{size}\t{row['buffer_bytes']}\t{row['measured_bytes']}"
            for size, row in result["private_map_memory"].items()]
        for title, keys in (("plan_length", ("size", "requested_length")), ("branching", ("size", "branching"))):
            lines += [f"## {title}"] + _wide(result[title], keys, "algorithm", ("astar", "bounded_bfs"), metrics)
        lines += ["## pending_plans"] + _wide(
            result["pending_plans"], ("pending",), "size", tuple(str(s) for s in result["map_sizes"]),
            ("completed", "expanded_nodes", "step_nodes", "calls", "total_cpu_us",
             "mean_us", "median_us", "p95_us", "max_us", "peak_kib"))
        lines += ["## node_budget"] + _wide(
            result["node_budget"], ("size", "algorithm", "tasks"), "budget",
            tuple(str(b) for b in result["node_budgets"]),
            ("found", "success", "spl", "exhausted", "mean_nodes", "mean_us", "median_us", "p95_us", "max_us"))
        lines += ["## stale_plan"] + [json.dumps(row, sort_keys=True, separators=(",", ":"))
                                      for row in result["stale_plan"]]
        if e3_result is not None:
            lines += ["## e3_rows"] + e3_table_lines(e3_result)
        with open(manifest_path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.a10")
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--image", default="python:3.13.18-slim")
    parser.add_argument("--commit")
    parser.add_argument("--dirty", choices=("yes", "no", "unknown"))
    parser.add_argument("--sizes", default="128,512,1024,4096")
    parser.add_argument("--budget-sizes", default="128,512,1024,4096")
    parser.add_argument("--pending", default="1,4,16,64")
    parser.add_argument("--budgets", default="64,256,1024,4096,16384")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--e3-episodes", type=int, default=0)
    parser.add_argument("--split", default="val")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args(argv)
    result = run_benchmark(
        tuple(map(int, args.sizes.split(","))), args.repeats,
        tuple(map(int, args.pending.split(","))),
        budget_sizes=tuple(map(int, args.budget_sizes.split(","))),
        node_budgets=tuple(map(int, args.budgets.split(","))),
    )
    e3_result = run_e3(args.e3_episodes, args.split) if args.e3_episodes else None
    raw = list(argv) if argv is not None else sys.argv[1:]
    command = "python -m lab.a10 " + " ".join(raw)
    try:
        write_record(result, args.out, args.manifest, command, args.image, args.pilot,
                     commit=args.commit, dirty=args.dirty, e3_result=e3_result)
    except RuntimeError as problem:
        print(f"lab.a10: {problem}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
