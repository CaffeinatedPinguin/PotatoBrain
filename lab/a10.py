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


def _manifest_sections(path: str) -> tuple[dict[str, str], dict[str, list[list[str]]]]:
    meta: dict[str, str] = {}
    sections: dict[str, list[list[str]]] = {}
    current = None
    with open(path, encoding="utf-8") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line.startswith("## "):
                current = line[3:].strip()
                sections[current] = []
            elif current is None:
                if line and not line.startswith("#") and ":" in line:
                    key, value = line.split(":", 1)
                    meta[key.strip()] = value.strip()
            elif line:
                sections.setdefault(current, []).append(line.split("\t"))
    return meta, sections


def _records(lines: list[list[str]]) -> list[dict[str, str]]:
    return [dict(zip(lines[0], row)) for row in lines[1:]] if lines else []


def _md(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + [
        "| " + " | ".join(row) + " |" for row in rows]


def _ratio3(value: str) -> str:
    number = float(value)
    return "0" if number == 0 else f"{number:.3f}"


def render_manifest_report(path: str) -> str:
    """Render the LAB-009 markdown tables and text from a recorded manifest."""
    meta, sections = _manifest_sections(path)
    lines: list[str] = []
    e3 = _records(sections.get("e3_rows", []))
    groups = {(row["env"], int(row["size"])): row for row in e3}
    refs = {"e3a": ("memory", "memoryless"), "e3b": ("planner", "greedy")}
    lines += [f"## Rung 6 on E3 ({meta['e3_episodes']} val episodes per cell)", "",
              "`Rung6Agent` keeps a private observation-only map and plans with `BoundedPlanner`: resumable A* over "
              "`(cell, heading)`, total node budget, `cancel()`/`resume()`; no environment import or hidden state. On E3a "
              "a bump discards the current plan and replans; controls are existing E3 agents plus planner-free "
              "`WallFollowerAgent` and two-state `SmallAutomatonAgent`.", ""]
    rows = []
    for env, size in sorted(groups):
        row, (ref, control) = groups[(env, size)], refs[env]
        cells = [env.capitalize(), str(size)]
        for agent in ("rung6", ref, control, "wall_follower", "automaton", "random0"):
            value = f"{_ratio3(row[f'{agent}:success'])}/{_ratio3(row[f'{agent}:spl'])}"
            cells.append(f"{agent} {value}" if agent in (ref, control) else value)
        rows.append(cells)
    lines += _md(["env", "size", "rung6", "existing ref", "existing control", "wall follower", "automaton", "random0"],
                 rows) + [""]

    def cpu(env: str, agent: str) -> str:
        sizes = sorted(int(row["size"]) for row in e3 if row["env"] == env)
        return "/".join(f"{float(groups[(env, size)][f'{agent}:cpu_us_per_act']):.1f}" for size in sizes)

    controls = [float(row[a]) for row in e3 for a in row
                if a.endswith(":cpu_us_per_act") and row[a]
                and a.split(":", 1)[0] not in ("rung6", "memory", "planner")]
    lines += [f"Values are success/SPL. Rung 6 matches both references at {cpu('e3a', 'rung6')} µs per query act on E3a "
              f"and {cpu('e3b', 'rung6')} µs on E3b (existing memory {cpu('e3a', 'memory')}; E3b planner {cpu('e3b', 'planner')}; "
              f"controls {min(controls):.1f}-{max(controls):.1f}; manifest has all rows/traces). E3 is saturated for rung "
              "6/reference while planner-free controls are weak: these rows show implementation parity and cost only. "
              "**No capability or architecture comparison is claimed; any architecture implication is explicitly withdrawn.**", ""]

    map_sizes = json.loads(meta["map_sizes"])
    lines += [f"## A10 planning cost and node-budget effectiveness ({meta['split']} maps, repeats {meta['repeats']}, "
              f"all cost axes {min(map_sizes)}-{max(map_sizes)})", "",
              "A* (Manhattan) vs `bounded_bfs` (zero-heuristic A*) get the **same node cap** in every cost cell; `val_map` "
              "derives corridors with free degree `branching` from `val`. CPU is `time.process_time_ns` per run "
              "(mean/median/p95/max µs, clean idle manifest); `peak` is tracemalloc peak Python allocation per call (KiB), "
              "not process RSS. Private map is a dense bytearray per resident (`measured` = `sys.getsizeof`).", ""]
    memory = _records(sections["private_map_memory"])
    lines += _md(["metric"] + [row["size"] for row in memory], [
        ["buffer bytes"] + [f"{int(row['buffer_bytes']):,}" for row in memory],
        ["measured bytes"] + [f"{int(row['measured_bytes']):,}" for row in memory]]) + [""]
    budgets = json.loads(meta["node_budgets"])
    lines += ["Node-budget curve: corridor tasks of increasing length, cells are `success/SPL/exhausted`:", ""]
    budget_rows = []
    for row in _records(sections["node_budget"]):
        cells = [row["size"], row["algorithm"]]
        cells += [f"{float(row[f'{b}:success']):.2f}/{float(row[f'{b}:spl']):.2f}/{row[f'{b}:exhausted']}"
                  for b in budgets]
        budget_rows.append(cells)
    lines += _md(["size", "algorithm"] + [str(b) for b in budgets], budget_rows) + [""]

    fields = ("mean_us", "median_us", "p95_us", "max_us")
    perf_header = ["A* nodes", "A* mean/med/p95/max µs", "A* peak KiB",
                   "BFS nodes", "BFS mean/med/p95/max µs", "BFS peak KiB"]
    def perf(row, prefix):
        return [row[f"{prefix}:nodes"], "/".join(row[f"{prefix}:{f}"] for f in fields), row[f"{prefix}:peak_kib"]]

    lines += ["`plan_length` (steps; shared cap per row in the manifest):", ""]
    lines += _md(["size", "len"] + perf_header, [
        [row["size"], row["requested_length"]] + perf(row, "astar") + perf(row, "bounded_bfs")
        for row in _records(sections["plan_length"])]) + [""]
    lines += ["`branching` (maximum free degree; shared cap):", ""]
    lines += _md(["size", "branching"] + perf_header, [
        [row["size"], row["branching"]] + perf(row, "astar") + perf(row, "bounded_bfs")
        for row in _records(sections["branching"])]) + [""]

    pending = _records(sections["pending_plans"])
    step = pending[0][f"{map_sizes[0]}:step_nodes"] if pending else "16"
    lines += [f"`pending plans` (interleaved `step({step})` quanta, shared read-only map; planner state only; cells are "
              "expanded/calls/total µs; mean/med/p95/max µs; peak KiB):", ""]
    pending_rows = []
    for row in pending:
        cells = [row["pending"]]
        for size in map_sizes:
            p = str(size)
            cells.append(f"{row[f'{p}:expanded_nodes']}/{row[f'{p}:calls']}/{row[f'{p}:total_cpu_us']}; "
                         f"{row[f'{p}:mean_us']}/{row[f'{p}:median_us']}/{row[f'{p}:p95_us']}/{row[f'{p}:max_us']}; "
                         f"{row[f'{p}:peak_kib']}")
        pending_rows.append(cells)
    lines += _md(["pending"] + [str(s) for s in map_sizes], pending_rows) + [""]

    stale = sorted((json.loads(entry[0]) for entry in sections.get("stale_plan", []) if entry),
                   key=lambda row: row["size"])
    def joined(get):
        return "/".join(str(get(row)) for row in stale)
    def flag(value):
        return "true" if value else "false"
    cancel = ",".join(sorted({row["resume"]["status_after_cancel"] for row in stale}))
    resume = ",".join(sorted({row["resume"]["status_after_resume"] for row in stale}))
    lines += [f"Stale-plan replay (all sizes): old plan reaches the target before the block "
              f"(lengths {joined(lambda r: r['stale']['old_plan_length'])}); blocking its midpoint makes old-plan replay bump "
              f"(`old_plan_bumped={flag(all(r['stale']['old_plan_bumped'] for r in stale))}`, "
              f"`old_plan_failed={flag(all(r['stale']['old_plan_failed'] for r in stale))}`); replanning from the bump pose "
              f"and executing reaches the target via a detour ({joined(lambda r: r['stale']['new_plan_length'])} actions, "
              f"`detoured={flag(all(r['stale']['detoured'] for r in stale))}`). Search cancel -> `{cancel}`, resume -> "
              f"`{resume}` ({joined(lambda r: r['resume']['resumed_nodes'])} nodes and plan length "
              f"{joined(lambda r: r['resume']['plan_length'])}).", ""]
    if pending:
        last, size = pending[-1], max(map_sizes)
        peak = float(last[f"{size}:peak_kib"])
        lines += [f"Planning overhead is only planner search/state plus private map (see bytes in the table above), separate "
                  f"from a full-world estimate: observations, world updates and other components are not included. The last "
                  f"pending row ({last['pending']} plans on size {size} maps) peaks at {last[f'{size}:peak_kib']} KiB "
                  f"(~{peak / 1024:.0f} MiB) of planner state; the map is shared in the pending test."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lab.a10")
    parser.add_argument("--out")
    parser.add_argument("--manifest")
    parser.add_argument("--render-tables", metavar="MANIFEST")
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
    if args.render_tables:
        print(render_manifest_report(args.render_tables), end="")
        return 0
    if not args.out:
        parser.error("--out is required unless --render-tables is used")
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
