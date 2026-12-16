"""Tests for the versioned observation trace contract, fixtures and lab adapters."""
from __future__ import annotations
import io, json, tempfile, time, unittest
from pathlib import Path
from lab import (e5a, e5a_agents, e5a_eval, grid, grid_agents, grid_eval, skill_i0,
                 trace, trace_adapters)
from lab.e3a import E3a, view
from lab.skill import world
from lab.skill_context import ContextAgent
from lab.skill_tasks import practice, tasks

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trace"


class CountingStringIO(io.StringIO):
    """Count deterministic writer work (serialized records/bytes)."""
    def __init__(self):
        super().__init__()
        self.writes = 0
        self.bytes_written = 0

    def write(self, text):
        self.writes += 1
        self.bytes_written += len(text)
        return super().write(text)


def build_i0_fixture():
    buffer, env = io.StringIO(), world("val", 0)
    writer = trace.TraceWriter(buffer, "fixture-i0", "val:0", "i0", clock=None, model="i0-context")
    trace_adapters.trace_i0_world(env, writer, tick=0)
    tracer = trace_adapters.I0Trace(writer)
    agent = tracer.wrap_agent(skill_i0.I0Agent(
        tracer.wrap_model(ContextAgent(0)), seed=0, budget=skill_i0.BUDGET))
    candidates = [p for p in practice("val", 0, 32) if env.apply(*p) != p[0]]
    item, op = min(candidates, key=lambda p: p[1])
    result = env.apply(item, op)
    agent.observe(item, op, result)
    agent.start_task()
    action = agent.decide(item, result)
    if action is not None: agent.observe(item, action, env.apply(item, action))
    return buffer.getvalue()

def build_e3a_fixture():
    buffer = io.StringIO()
    writer = trace.TraceWriter(buffer, "fixture-e3a", "e3a:5:val:0", "memoryless",
                               clock=None, model="memoryless-v1")
    environment, agent = trace_adapters.wrap_grid(
        E3a(5), grid_agents.MemorylessViewAgent(), writer)
    session = environment.episode("val", 0).begin()
    agent.reset()
    for _ in range(2):
        observation = session.observation()
        action = agent.act(observation)
        reward, done = session.step(action)
        agent.observe(reward, done)
    return buffer.getvalue()

def make_trace():
    buffer, counter = io.StringIO(), [0.0]
    def clock():
        counter[0] += 1.0
        return counter[0]
    writer = trace.TraceWriter(buffer, "run-1", "val:0", "r0", clock=clock, model="i0-v1")
    rules = [{"condition": (i + 1) % 8, "value": i % 2, "target": i} for i in range(8)]
    writer.snapshot(0, {"rules": rules}, view="evaluator")
    first = writer.event("observed", 0, {"item": [0], "op": 0, "result": [1]})
    writer.event("prediction", 0, {"item": [0], "op": 0, "prediction": [1]}, ref=first)
    writer.event("hypothesis", 0, {"plan": [0]})
    act = writer.event("action", 1, {"action": 0, "proposed": 0, "forced": False})
    writer.event("outcome", 1, {"reward": 1, "done": False}, ref=act)
    writer.event("unavailable", 1, {"what": "reward"})
    writer.snapshot(2, {"health": 1}, view="resident")
    writer.gap(2, "dropped", missing=2)
    return buffer.getvalue()

class EnvelopeTest(unittest.TestCase):
    def test_envelope_kinds_views_unknown_fields_and_snapshot(self):
        records = trace.read_jsonl(make_trace().splitlines())
        self.assertEqual((len(records), records[-1]["seq"], trace.validate(records)),
                         (9, 10, [(8, 9)]))
        self.assertEqual(records[-1]["data"], {"reason": "dropped", "missing": 2})
        self.assertEqual({r["kind"] for r in records}, {"event", "snapshot"})
        self.assertEqual({r["type"] for r in records if r["kind"] == "event"},
                         set(trace.EVENT_TYPES) - {"episode"})
        self.assertEqual((records[0]["view"], records[7]["view"]), ("evaluator", "resident"))
        self.assertEqual([r["wall_ms"] for r in records], sorted(r["wall_ms"] for r in records))
        self.assertEqual((records[0]["model"], records[2]["ref"]), ("i0-v1", 1))
        latest = trace.latest_snapshot(records, run="run-1", resident="r0")
        self.assertEqual((latest["seq"], latest["data"]), (7, {"health": 1}))
        records[1]["future_extra"], records[1]["data"]["sensors"] = {"x": 1}, [0.0]
        trace.check_record(records[1])
        self.assertEqual(trace.read_jsonl([json.dumps(records[1])])[0]["future_extra"], {"x": 1})
    def test_order_gaps_refs_versions_payloads_and_refusals(self):
        records = trace.read_jsonl(make_trace().splitlines())
        with self.assertRaises(ValueError):
            trace.validate([records[1], records[0]])
        without_two = [r for i, r in enumerate(records) if i != 2]
        self.assertEqual(trace.validate(without_two), [(2, 2), (8, 9)])
        bad_records = (dict(records[0], v=2), dict(records[0], data={"rules": []}),
                       dict(records[1], data={"item": [0], "op": 0}),
                       dict(records[1], type="episode", view="evaluator", data={}))
        for bad in bad_records:
            with self.assertRaises(ValueError):
                trace.check_record(bad)
        with self.assertRaises(ValueError):
            trace.validate([records[0], dict(records[1], ref=7)])
        with self.assertRaises(ValueError):
            trace.read_jsonl(["{not json}"])
        missing = {k: v for k, v in records[0].items() if k != "run"}
        with self.assertRaises(ValueError):
            trace.read_jsonl([json.dumps(missing)])
        writer = trace.TraceWriter(io.StringIO(), "r", "w", "res", clock=None)
        writer.event("action", 1, {"action": 0})
        for call in (lambda: writer.event("action", 0, {"action": 1}),
                     lambda: writer.event("action", 1, {"action": 0}, ref=4),
                     lambda: writer.event("unknown", 1, {}),
                     lambda: writer.event("observed", 1, {"observation": "bad"})):
            with self.assertRaises(ValueError):
                call()

class FixtureTest(unittest.TestCase):
    def test_fixtures_match_adapters_real_data_and_pose(self):
        self.assertEqual((FIXTURES / "i0_demo.jsonl").read_text(encoding="utf-8"),
                         build_i0_fixture())
        self.assertEqual((FIXTURES / "e3a_demo.jsonl").read_text(encoding="utf-8"),
                         build_e3a_fixture())
        i0 = trace.load_jsonl(FIXTURES / "i0_demo.jsonl")
        e3 = trace.load_jsonl(FIXTURES / "e3a_demo.jsonl")
        self.assertEqual((trace.validate(i0), trace.validate(e3)), ([], []))
        rules = [{"condition": r.condition, "value": r.value, "target": r.target}
                 for r in world("val", 0).rules]
        self.assertEqual(i0[0]["data"]["rules"], rules)
        types = [r["type"] for r in i0 if r["kind"] == "event"]
        order = [types.index(t) for t in ("observed", "prediction", "action", "outcome")]
        self.assertEqual(order, sorted(order))
        self.assertEqual((e3[0]["kind"], e3[0]["type"], e3[0]["view"]),
                         ("event", "episode", "evaluator"))
        truth, episode = e3[0]["data"], E3a(5).episode("val", 0)
        self.assertEqual({tuple(c) for c in truth["walls"]}, set(episode.walls))
        self.assertEqual((tuple(truth["start"]), truth["heading"]), (episode.start, episode.heading))
        pos, heading = tuple(truth["start"]), truth["heading"]
        for action in truth["tour"]:
            pos, heading, _ = grid.move(episode.walls, truth["size"], pos, heading, action)
        self.assertEqual((pos, heading), (tuple(truth["query_pos"]), truth["query_heading"]))
        pos, heading = tuple(truth["start"]), truth["heading"]
        observed = [r for r in e3 if r["type"] == "observed"]
        actions = [r for r in e3 if r["type"] == "action"]
        self.assertEqual(len(observed), len(actions))
        for index, (obs_rec, act_rec) in enumerate(zip(observed, actions)):
            codes = list(view(episode.walls, truth["size"], tuple(truth["target"]), pos, heading))
            last = 3 if index == 0 else actions[index - 1]["data"]["action"]
            self.assertEqual(obs_rec["data"]["observation"], codes + [0, last, 0])
            self.assertTrue(act_rec["data"]["forced"])
            self.assertEqual(act_rec["data"]["action"], truth["tour"][index])
            pos, heading, _ = grid.move(
                episode.walls, truth["size"], pos, heading, act_rec["data"]["action"])
        for record in i0 + e3:
            if record["view"] == "resident":
                self.assertFalse({"rules", "target", "walls"} & set(record["data"]))
            if record["kind"] == "snapshot":
                self.assertEqual(record["view"], "evaluator")

def run_i0(kind, traced, env, pairs, task_list, reverse):
    buffer = None
    if traced:
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "i0-demo", "val:0", "i0", clock=None, model="i0-context")
        trace_adapters.trace_i0_world(env, writer, tick=0)
        tracer = trace_adapters.I0Trace(writer)
    if kind == "planning":
        model = tracer.wrap_model(ContextAgent(0)) if traced else ContextAgent(0)
        raw = skill_i0.I0Agent(model, seed=0, budget=skill_i0.BUDGET)
    else:
        raw = skill_i0.RandomI0(seed=0)
    agent = tracer.wrap_agent(raw) if traced else raw
    started = time.process_time_ns()
    for item, op in pairs: agent.observe(item, op, env.apply(item, op))
    results = [skill_i0._play_task(agent, env, task, reverse, True, None) for task in task_list]
    elapsed = time.process_time_ns() - started
    rng = raw.rng if kind == "planning" else raw.agent.rng
    return results, rng.getstate(), elapsed, buffer

class AdapterTest(unittest.TestCase):
    def test_i0_parity_sequence_no_leakage_and_cost(self):
        env = world("val", 0)
        pairs, task_list = practice("val", 0, 32), tasks("val", 0, 2, 3)
        reverse = skill_i0._reverse(env)
        off = run_i0("planning", False, env, pairs, task_list, reverse)
        on = run_i0("planning", True, env, pairs, task_list, reverse)
        self.assertEqual((off[0], off[1]), (on[0], on[1]))
        records = trace.read_jsonl(on[3].getvalue().splitlines())
        self.assertEqual(trace.validate(records), [])
        types = [r["type"] for r in records if r["kind"] == "event"]
        order = [types.index(t) for t in ("observed", "prediction", "action", "outcome")]
        self.assertEqual(order, sorted(order))
        self.assertTrue(any(t == "outcome" for t in types[types.index("action") + 1:]))
        snapshots = [r for r in records if r["kind"] == "snapshot"]
        self.assertEqual((snapshots[0]["view"], len(snapshots[0]["data"]["rules"])), ("evaluator", 8))
        for record in records:
            if record["view"] == "resident":
                self.assertNotIn("rules", record["data"])
        off_cost = on_cost = 0
        for _ in range(2):
            a = run_i0("planning", False, env, pairs, task_list, reverse)
            b = run_i0("planning", True, env, pairs, task_list, reverse)
            self.assertEqual((a[0], a[1]), (b[0], b[1]))
            off_cost, on_cost = off_cost + a[2], on_cost + b[2]
        manifest = {"run": "i0-demo", "schema": 1, "seed": 0, "tasks": len(task_list),
                    "decisions_equal": True, "off_cpu_us": off_cost / 2000.0,
                    "on_cpu_us": on_cost / 2000.0, "overhead_ratio": on_cost / off_cost}
        self.assertGreater(manifest["off_cpu_us"], 0.0)
        self.assertGreater(manifest["overhead_ratio"], 1.1)
        print("manifest", json.dumps(manifest, sort_keys=True))
        random_off = run_i0("random", False, env, pairs, task_list, reverse)
        random_on = run_i0("random", True, env, pairs, task_list, reverse)
        self.assertEqual((random_off[0], random_off[1]), (random_on[0], random_on[1]))
        random_records = trace.read_jsonl(random_on[3].getvalue().splitlines())
        self.assertEqual(trace.validate(random_records), [])
        self.assertTrue({"observed", "action", "outcome"} <=
                        {r["type"] for r in random_records if r["kind"] == "event"})
    def test_i0_trace_counted_wrapper_still_works_after_99(self):
        env = world("val", 0)
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "i0-counted", "val:0", "i0", clock=None,
                                   model="i0-context")
        tracer = trace_adapters.I0Trace(writer)
        raw = skill_i0.I0Agent(tracer.wrap_model(ContextAgent(0)), seed=0, budget=skill_i0.BUDGET)
        agent = tracer.wrap_agent(raw)
        for item, op in practice("val", 0, skill_i0.LEARN):
            agent.observe(item, op, env.apply(item, op))
        task = tasks("val", 0, 2, 1)[0]
        agent.start_task()
        op = agent.decide(task.start, task.goal)
        self.assertIsInstance(raw.thinker.model, skill_i0._Counted)
        self.assertIs(raw.thinker.model.stats, raw.stats)
        self.assertGreater(raw.stats["predictions"], 0)
        if op is not None:
            agent.observe(task.start, op, env.apply(task.start, op))
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        self.assertEqual(trace.validate(records), [])
        types = [r["type"] for r in records if r["kind"] == "event"]
        self.assertIn("prediction", types)
        self.assertTrue({"action", "unavailable"} & set(types))
    def test_e3a_parity_actions_plans_real_walls_and_cost(self):
        for name, factory in (("memory", grid_agents.MapMemoryAgent),
                              ("random", lambda: grid_agents.RandomGridAgent(0))):
            started = time.process_time_ns()
            off = grid_eval.evaluate(E3a(5), factory(), "val", 3)
            off_us = (time.process_time_ns() - started) / 1000.0
            buffer = CountingStringIO()
            writer = trace.TraceWriter(buffer, "e3-demo", "e3a:5:val", name, clock=None, model=name)
            environment, agent = trace_adapters.wrap_grid(E3a(5), factory(), writer)
            started = time.process_time_ns()
            on = grid_eval.evaluate(environment, agent, "val", 3)
            on_us = (time.process_time_ns() - started) / 1000.0
            self.assertEqual((off.trace_sha256, off.success, off.spl),
                             (on.trace_sha256, on.success, on.spl))
            records = trace.read_jsonl(buffer.getvalue().splitlines())
            self.assertEqual(trace.validate(records), [])
            truths = [r for r in records if r["type"] == "episode"]
            self.assertEqual(len(truths), 3)
            self.assertEqual([r["data"]["index"] for r in truths], [0, 1, 2])
            self.assertIsNone(trace.latest_snapshot(records))
            for truth in truths:
                data = truth["data"]
                episode = E3a(5).episode("val", data["index"])
                self.assertEqual((truth["kind"], truth["view"]), ("event", "evaluator"))
                self.assertEqual({tuple(c) for c in data["walls"]}, set(episode.walls))
                self.assertEqual((tuple(data["start"]), data["heading"]),
                                 (episode.start, episode.heading))
                self.assertEqual((tuple(data["query_pos"]), data["query_heading"]),
                                 (episode.query_pos, episode.query_heading))
                self.assertEqual(data["tour"], list(episode.tour))
                pos, heading = tuple(data["start"]), data["heading"]
                for action in data["tour"]:
                    pos, heading, _ = grid.move(episode.walls, data["size"], pos, heading, action)
                self.assertEqual((pos, heading), (tuple(data["query_pos"]), data["query_heading"]))
            actions = [r for r in records if r["type"] == "action"]
            self.assertTrue(actions[0]["data"]["forced"])
            self.assertEqual(actions[0]["data"]["action"], truths[0]["data"]["tour"][0])
            self.assertEqual(buffer.writes, len(records))
            self.assertGreater(buffer.bytes_written, 0)
            self.assertGreaterEqual(buffer.writes, 3 * len(actions) + len(truths))
            for record in records:
                if record["view"] == "resident":
                    self.assertFalse({"walls", "target"} & set(record["data"]))
            if name == "memory":
                hypotheses = [(i, r) for i, r in enumerate(records) if r["type"] == "hypothesis"]
                self.assertTrue(hypotheses)
                for index, rec in hypotheses:
                    plan = rec["data"]["plan"]
                    self.assertTrue(plan)
                    self.assertEqual([records[j]["type"] for j in range(index - 1, index + 3)],
                                     ["observed", "hypothesis", "action", "outcome"])
                    self.assertEqual(records[index + 1]["data"]["action"], plan[0])
                    self.assertFalse(records[index + 1]["data"]["forced"])
                # Timing ratio >1.1 was a noisy host-dependent microbenchmark (CI observed
                # 1.0789 vs local 1.55-2.65); keep timings informational and assert the
                # deterministic writer work (one JSON write per record, 3+ per step).
                manifest = {"run": "e3-demo", "schema": 1, "agent": name, "episodes": 3,
                            "decisions_equal": True, "off_cpu_us": off_us, "on_cpu_us": on_us,
                            "overhead_ratio": on_us / off_us,
                            "trace_records": len(records), "trace_writes": buffer.writes,
                            "trace_bytes": buffer.bytes_written}
                print("manifest", json.dumps(manifest, sort_keys=True))
            else:
                self.assertTrue(any(r["data"].get("forced") for r in actions))
    def test_e5a_adapter_parity_real_events_and_test_refusal(self):
        off = e5a_eval.evaluate(e5a.E5a(5), e5a_agents.RandomAgent(0), "val", 2)
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "e5a-demo", "e5a:5:val", "random-0",
                                   clock=None, model="random-v1")
        tracer = trace_adapters.E5aTrace(writer)
        environment = tracer.wrap_environment(e5a.E5a(5))
        agent = tracer.wrap_agent(e5a_agents.RandomAgent(0))
        on = e5a_eval.evaluate(environment, agent, "val", 2)
        self.assertEqual((off.trace_sha256, off.success, off.ticks),
                         (on.trace_sha256, on.success, on.ticks))
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        self.assertEqual(trace.validate(records), [])
        self.assertEqual({record["view"] for record in records}, {"resident"})
        types = [record["type"] for record in records]
        self.assertEqual(types.count("observed"), types.count("action"))
        self.assertEqual(types.count("action"), types.count("outcome"))
        self.assertTrue(any(record["data"].get("forced") for record in records
                            if record["type"] == "action"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "e5a.jsonl"
            written = trace_adapters.write_e5a_trace(
                path, size=5, split="val", episodes=2, agent="random", seed=0)
            self.assertEqual(written.trace_sha256, off.trace_sha256)
            written_records = trace.load_jsonl(path)
            self.assertEqual(trace.validate(written_records), [])
            for split in ("test",):
                for call in (
                        lambda: trace_adapters.write_e5a_trace(
                            Path(folder) / "bad.jsonl", split=split),
                        lambda: trace_adapters.write_i0_long_trace(
                            Path(folder) / "bad-i0.jsonl", split=split)):
                    with self.assertRaises(ValueError):
                        call()
                self.assertFalse((Path(folder) / "bad-i0.jsonl").exists())
                self.assertFalse((Path(folder) / "bad.jsonl").exists())

    def test_e3_bump_invalidates_plan_before_consumption(self):
        def obs(codes, query=0, last=2, bumped=0):
            values = [0] * grid.VIEW_SIZE
            for offset, code in codes.items(): values[grid.VIEW_INDEX[offset]] = code
            return tuple(values + [query, last, bumped])
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "e3-bump", "e3a:5:val", "memory", clock=None, model="memory")
        trace_ctx = trace_adapters.GridTrace(writer)
        agent = trace_ctx.wrap_agent(grid_agents.MapMemoryAgent())
        agent.reset()
        agent.act(obs({(1, 0): grid.FREE, (2, 0): grid.TARGET}, query=1, last=grid.TURN_RIGHT))
        action = agent.act(obs({(1, 0): grid.WALL, (0, 1): grid.FREE, (1, 1): grid.TARGET},
                               query=1, last=grid.FORWARD, bumped=1))
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        self.assertEqual(trace.validate(records), [])
        hypotheses = [r["data"]["plan"] for r in records if r["type"] == "hypothesis"]
        self.assertEqual(len(hypotheses), 2)
        self.assertNotEqual(hypotheses[0], hypotheses[1])
        self.assertEqual(hypotheses[1][0], action)
        self.assertEqual([r["type"] for r in records if r["kind"] == "event"],
                         ["observed", "hypothesis", "observed", "hypothesis"])

if __name__ == "__main__":
    unittest.main()
