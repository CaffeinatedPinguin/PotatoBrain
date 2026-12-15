"""Tests for read-only OBS-003 Live Viewer: replay, separation, tail/reconnect and page safety."""
from __future__ import annotations
import copy, io, json, re, tempfile, threading, unittest
from pathlib import Path
from urllib import error as urlerror
from urllib import request as urlrequest
from lab import skill, skill_i0, trace, trace_adapters, viewer
from lab.skill_tasks import practice

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "trace"

def fixture(name): return trace.load_jsonl(FIXTURES / name)
def special_trace():
    buffer = io.StringIO()
    writer = trace.TraceWriter(buffer, "run-special", "val:0", "res", clock=None, model="m")
    rules = [{"condition": (i + 1) % 8, "value": i % 2, "target": i} for i in range(8)]
    writer.snapshot(0, {"rules": rules}, view="evaluator")
    writer.event("observed", 0, {"item": [0] * 8, "op": 1, "result": [0] * 7 + [1]})
    writer.event("hypothesis", 1, {"plan": [2, 1, 0]})
    writer.event("unavailable", 1, {"what": "prediction"})
    writer.event("unavailable", 1, {"what": "action", "item": [0] * 8, "goal": [1] * 8})
    writer.event("action", 2, {"action": 2, "proposed": 0, "forced": True})
    writer.gap(3, "dropped", missing=2)
    writer.event("outcome", 4, {"item": [0] * 8, "op": 2, "result": [0] * 7 + [1]})
    return trace.read_jsonl(buffer.getvalue().splitlines())
def sparse_trace(size, wall_count):
    buffer = io.StringIO()
    writer = trace.TraceWriter(buffer, "run-bench", "e3a:bench:val", "res", clock=None, model="m")
    walls = [[i % size, (i * 7) % size] for i in range(wall_count)]
    truth = {"index": 0, "size": size, "walls": walls, "start": [size - 1, size - 1],
             "heading": 0, "query_pos": [size - 1, size - 1], "query_heading": 0,
             "tour": [0], "target": [0, 0], "optimal": 1, "budget": 1, "seed": 1}
    writer.event("episode", 0, truth, view="evaluator")
    writer.event("observed", 0, {"observation": [1] * 17 + [0, 0, 0]})
    writer.event("action", 0, {"action": 0, "proposed": 0, "forced": False}, ref=1)
    writer.event("outcome", 0, {"reward": 0, "done": False}, ref=2)
    return trace.read_jsonl(buffer.getvalue().splitlines())

class ReplayTest(unittest.TestCase):
    def test_i0_offline_state_action_outcome_plan_learning_and_symbolic_label(self):
        records = fixture("i0_demo.jsonl")
        before = copy.deepcopy(records)
        view = viewer.build_view(records)
        self.assertEqual((view["schema"], view["gaps"], len(view["frames"])), (1, [], 6))
        self.assertEqual([f["seq"] for f in view["frames"]], [0, 1, 2, 3, 4, 5])
        self.assertEqual((view["source"]["run"], view["source"]["resident"]), ("fixture-i0", "i0"))
        first = view["frames"][0]
        self.assertTrue(first["evaluator"]["label"].startswith("EVALUATOR ONLY"))
        self.assertEqual((first["evaluator"]["kind"], len(first["evaluator"]["rules"])), ("rules", 8))
        self.assertIsNone(first["resident"]["state"])
        observed = view["frames"][1]["resident"]
        self.assertEqual(observed["state_kind"], "symbolic")
        self.assertIn("Symbolic I0", observed["state_label"])
        self.assertEqual(observed["observed_change"]["changed"], [{"index": 6, "from": 0, "to": 1}])
        self.assertTrue(observed["learning"]["unavailable"])
        self.assertIn("no explicit learning events", observed["learning"]["reason"])
        self.assertIsNotNone(view["frames"][2]["resident"]["prediction"])
        action = view["frames"][4]["resident"]
        self.assertEqual((action["action"]["data"]["action"], action["action"]["data"]["forced"]), (0, False))
        self.assertEqual((action["goal"], action["state"]),
                         ([0, 1, 0, 0, 1, 1, 1, 0], [0, 1, 0, 0, 1, 1, 0, 0]))
        outcome = view["frames"][5]["resident"]
        self.assertEqual((outcome["state"], outcome["observed_change"]["after"]),
                         ([0, 1, 0, 0, 1, 1, 1, 0], [0, 1, 0, 0, 1, 1, 1, 0]))
        self.assertTrue(outcome["learning"]["unavailable"])
        for frame in view["frames"]:
            self.assertFalse({"rules", "walls", "target"} & set(frame["resident"]))
        self.assertEqual(view["latest_snapshot"]["view"], "evaluator")
        self.assertTrue(view["latest_snapshot"]["label"].startswith("EVALUATOR ONLY"))
        self.assertEqual(records, before)
        viewer.render_page(records)
        self.assertEqual(records, before)
        special = viewer.build_view(special_trace())
        self.assertEqual(special["frames"][2]["resident"]["plan"]["plan"], [2, 1, 0])
        pred_marker = special["frames"][3]["resident"]["prediction"]
        act_marker = special["frames"][4]["resident"]["action"]
        self.assertEqual((pred_marker["unavailable"], pred_marker["what"]), (True, "prediction"))
        self.assertEqual((act_marker["unavailable"], act_marker["what"]), (True, "action"))

    def test_learning_unavailable_without_events_and_explicit_event_fills_it(self):
        # Observation/state changes must never be reported as learning (regression for OBS-003).
        for records in (fixture("i0_demo.jsonl"), fixture("e3a_demo.jsonl")):
            view = viewer.build_view(records)
            for frame in view["frames"]:
                learning = frame["resident"]["learning"]
                self.assertTrue(learning["unavailable"])
                self.assertEqual(learning["reason"], "no explicit learning events in this trace")
            self.assertTrue(any(f["resident"]["observed_change"] for f in view["frames"]))
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "run-learn", "val:0", "res", clock=None, model="m")
        writer.event("observed", 0, {"item": [0, 1], "op": 0, "result": [1, 1]})
        writer.event("observed", 1, {"item": [1, 1], "op": 1, "result": [1, 0],
                                     "learning": {"update": "memory", "changed": 1}})
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        view = viewer.build_view(records)
        self.assertTrue(view["frames"][0]["resident"]["learning"]["unavailable"])
        learned = view["frames"][1]["resident"]["learning"]
        self.assertFalse(learned.get("unavailable", False))
        self.assertEqual((learned["event"], learned["seq"], learned["update"]), ("learning", 1, "memory"))
        self.assertEqual(view["frames"][1]["resident"]["observed_change"]["changed"],
                         [{"index": 1, "from": 1, "to": 0}])
        extra = copy.deepcopy(records[0])
        extra["learning"] = {"update": "model"}
        top = viewer.build_view([extra])
        self.assertEqual((top["frames"][0]["resident"]["learning"]["update"],
                          top["frames"][0]["resident"]["learning"]["event"]), ("model", "learning"))
        page = viewer.render_page(records)
        self.assertIn("Observed change", page)
        self.assertIn("Learning changes", page)

    def test_generated_real_e3a_trace_cli_and_viewer_learning_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "e3a-live.jsonl"
            code = trace_adapters.main(["--e3a-out", str(path), "--agent", "memory",
                                        "--size", "5", "--split", "val", "--index", "0"])
            self.assertEqual(code, 0)
            records = trace.load_jsonl(path)
            self.assertEqual(trace.validate(records), [])
            self.assertTrue(any(r["type"] == "episode" and r["view"] == "evaluator" for r in records))
            self.assertTrue(any(r["type"] == "observed" and r["view"] == "resident" for r in records))
            view = viewer.build_view(records)
            last = view["frames"][-1]["resident"]
            self.assertTrue(last["learning"]["unavailable"])
            self.assertIn("no explicit learning events", last["learning"]["reason"])
            self.assertIsNotNone(last["observed_change"])
            match = re.search(r'<script id="view-data" type="application/json">(.*?)</script>',
                              viewer.render_page(records), re.DOTALL)
            decoded = json.loads(match.group(1))
            self.assertTrue(decoded["frames"][-1]["resident"]["learning"]["unavailable"])

    def test_e3_grid_separation_and_spatial_label(self):
        records = fixture("e3a_demo.jsonl")
        view = viewer.build_view(records)
        self.assertEqual(len(view["frames"]), 7)
        self.assertEqual(view["episodes"]["0"]["walls"], records[0]["data"]["walls"])
        last = view["frames"][-1]
        evaluator = last["evaluator"]
        self.assertTrue(evaluator["label"].startswith("EVALUATOR ONLY"))
        self.assertEqual((evaluator["kind"], evaluator["episode_ref"], evaluator["size"]),
                         ("episode", 0, 5))
        for frame in view["frames"]:
            self.assertFalse({"walls", "target", "rules"} & set(frame["resident"]))
        resident = last["resident"]
        self.assertEqual(resident["state_kind"], "spatial")
        self.assertIn("E3", resident["state_label"])
        self.assertEqual(len(resident["observation"]["data"]["observation"]), 20)
        self.assertEqual(resident["action"]["data"], {"action": 2, "forced": True, "proposed": 1})
        self.assertEqual(resident["outcome"]["data"], {"done": False, "reward": 0})
        self.assertEqual(view["gaps"], [])

    def test_tail_reconnect_stale_and_gapped_trace(self):
        records = special_trace()
        full = viewer.tail_view(records)
        self.assertFalse(full["stale"])
        self.assertEqual((len(full["frames"]), full["gaps"]), (len(records), trace.validate(records)))
        gap_first, gap_last = full["gaps"][0]
        part = viewer.tail_view(records, 1)
        self.assertTrue(part["frames"] and all(frame["seq"] > 1 for frame in part["frames"]))
        self.assertEqual(part, viewer.tail_view(records, 1))
        self.assertIn([gap_first, gap_last], part["missing_after"])
        gap_frame = next(frame for frame in part["frames"] if frame["seq"] == gap_last + 1)
        self.assertEqual(gap_frame["gap_before"], [gap_first, gap_last])
        self.assertEqual((gap_frame["evaluator"]["unavailable"]["reason"],
                          gap_frame["evaluator"]["unavailable"]["missing"]), ("dropped", 2))
        self.assertEqual(gap_frame["resident"]["unavailable"]["what"], "action")
        last = records[-1]["seq"]
        stale = viewer.tail_view(records, last)
        self.assertEqual((stale["frames"], stale["stale"], stale["last_seq"]), ([], True, last))
        empty = viewer.tail_view([], None)
        self.assertEqual((empty["frames"], empty["stale"], empty["last_seq"], empty["source"], empty["latest_snapshot"]),
                         ([], True, None, None, None))
        self.assertEqual((part["source"], part["latest_snapshot"]), (full["source"], full["latest_snapshot"]))
        fresh = dict(records[-1], seq=last + 1, tick=records[-1]["tick"], kind="snapshot", type="snapshot", view="resident", data={"fresh": 1})
        live = viewer.tail_view(records + [fresh], last)
        self.assertEqual((live["latest_snapshot"]["label"], live["latest_snapshot"]["data"], live["source"]["records"], live["source"]["last_seq"]),
                         ("Resident snapshot", {"fresh": 1}, len(records) + 1, last + 1))
        self.assertIn('"source":null', viewer.render_page([]))

    def test_unknown_version_is_refused(self):
        bad = dict(fixture("i0_demo.jsonl")[0], v=2)
        for call in (lambda: viewer.build_view([bad]), lambda: viewer.render_page([bad])):
            with self.assertRaises(ValueError): call()
        with self.assertRaises(OSError): viewer.load_view(FIXTURES / "missing.jsonl")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported schema version"): viewer.load_view(path)

    def test_escaping_of_trace_strings_in_the_page(self):
        evil = '</script><script>alert("x")</script>'
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, evil, "<img src=x onerror=alert(1)>",
                                   "res<script>", clock=None, model="m</script>")
        writer.snapshot(0, {"html": "<script>injected</script>"}, view="resident")
        writer.event("unavailable", 0, {"reason": '<b>&"\''})
        records = trace.read_jsonl(buffer.getvalue().splitlines())
        page = viewer.render_page(records)
        for raw in (evil, "<img src=x", "<b>&"): self.assertNotIn(raw, page)
        match = re.search(r'<script id="view-data" type="application/json">(.*?)</script>', page, re.DOTALL)
        self.assertIsNotNone(match)
        embedded = match.group(1)
        self.assertNotIn("<", embedded)
        decoded = json.loads(embedded)
        self.assertEqual(decoded["source"]["run"], evil)
        self.assertEqual(decoded["source"]["world"], "<img src=x onerror=alert(1)>")
        self.assertEqual(decoded["source"]["resident"], "res<script>")
        self.assertEqual(decoded["frames"][0]["resident"]["snapshot"]["data"],
                         {"html": "<script>injected</script>"})
        self.assertEqual(decoded["frames"][1]["resident"]["unavailable"]["reason"], '<b>&"\'')
        self.assertNotIn("innerHTML", page)
        self.assertIn("textContent", page)

    def test_decisions_unchanged_by_reading_trace(self):
        env, pairs = skill.world("val", 0), practice("val", 0, 3)
        def run(watch):
            buffer = io.StringIO()
            writer = trace.TraceWriter(buffer, "decisions", "val:0", "random", clock=None, model="r")
            agent = trace_adapters.I0Trace(writer).wrap_agent(skill_i0.RandomI0(seed=0))
            actions = []
            for item, op in pairs:
                agent.observe(item, op, env.apply(item, op)); agent.start_task()
                action = agent.decide(item, list(item)); actions.append(action)
                agent.observe(item, action, env.apply(item, action))
                if watch: viewer.render_page(trace.read_jsonl(buffer.getvalue().splitlines()))
            return actions
        self.assertEqual(run(False), run(True))

    def test_payload_and_serialisation_cost_small_and_sparse_maps(self):
        rows = {}
        for name, records in (("small_5", sparse_trace(5, 8)),
                              ("sparse_129", sparse_trace(129, 128)),
                              ("sparse_1025", sparse_trace(1025, 1024))):
            measured = viewer.measure(records)
            measured["page_bytes"] = len(viewer.render_page(records).encode("utf-8"))
            self.assertGreater(measured["build_us"], 0.0)
            rows[name] = measured
        self.assertLess(rows["small_5"]["payload_bytes"], rows["sparse_129"]["payload_bytes"])
        self.assertLess(rows["sparse_129"]["payload_bytes"], rows["sparse_1025"]["payload_bytes"])
        self.assertLess(rows["sparse_1025"]["payload_bytes"], 300_000)
        self.assertEqual(rows["sparse_1025"]["frames"], 4)
        print("manifest", json.dumps({"viewer": rows}, sort_keys=True))

class ServerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.valid, self.invalid = Path(self.tmp.name) / "valid.jsonl", Path(self.tmp.name) / "invalid.jsonl"
        buffer = io.StringIO()
        writer = trace.TraceWriter(buffer, "srv", "val:0", "res", clock=None)
        writer.event("observed", 0, {"item": [0], "op": 0, "result": [1]})
        writer.event("action", 0, {"action": 0}, ref=0)
        writer.event("outcome", 0, {"reward": 1, "done": True}, ref=1)
        self.valid.write_text(buffer.getvalue(), encoding="utf-8")
        bad = json.loads(buffer.getvalue().splitlines()[0]); bad["v"] = 2
        self.invalid.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        self.server = viewer.make_server([self.valid, self.invalid], port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.opener = urlrequest.build_opener(urlrequest.ProxyHandler({}))

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(timeout=5)
        self.tmp.cleanup()

    def fetch(self, path, method="GET"):
        req = urlrequest.Request(self.base + path, method=method)
        try:
            with self.opener.open(req, timeout=5) as response:
                return response.status, response.read().decode("utf-8")
        except urlerror.HTTPError as error:
            return error.code, error.read().decode("utf-8")

    def test_get_only_tail_reconnect_stale_and_unknown_version(self):
        raw_before, invalid_before = self.valid.read_bytes(), self.invalid.read_bytes()
        code, page = self.fetch("/")
        self.assertEqual((code, "OBS-003" in page, "__VIEW_JSON__" not in page), (200, True, True))
        code, body = self.fetch("/api/view")
        self.assertEqual((code, len(json.loads(body)["frames"])), (200, 3))
        code, first = self.fetch("/api/tail?trace=0&after_seq=0")
        parsed = json.loads(first)
        self.assertEqual((code, [f["seq"] for f in parsed["frames"]], parsed["stale"]), (200, [1, 2], False))
        self.assertEqual(json.loads(self.fetch("/api/tail?trace=0&after_seq=0")[1]), parsed)
        code, stale = self.fetch("/api/tail?trace=0&after_seq=2")
        self.assertEqual((json.loads(stale)["frames"], json.loads(stale)["stale"]), ([], True))
        code, bad = self.fetch("/?trace=1")
        self.assertEqual((code, "unsupported schema version" in bad), (400, True))
        self.assertEqual(self.fetch("/missing")[0], 404)
        self.assertEqual(self.fetch("/api/view", method="POST")[0], 405)
        self.assertEqual((self.valid.read_bytes(), self.invalid.read_bytes()), (raw_before, invalid_before))

if __name__ == "__main__":
    unittest.main()
