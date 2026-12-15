"""Minimal read-only Live Viewer (OBS-003) for lab/trace.py v1 JSON Lines.
Reads through ``lab.trace`` (unknown versions/order/refs refused), replays JSON-serialisable
frames, and optionally serves a static HTML/JS/CSS page with the Python standard library."""
from __future__ import annotations
import argparse, copy, json, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from . import trace

FIXTURES = Path(__file__).resolve().parent / "tests" / "fixtures" / "trace"
PAGE_PATH = Path(__file__).resolve().parent / "viewer" / "page.html"
EVALUATOR_LABEL = "EVALUATOR ONLY - hidden truth, never fed to the resident"
SYMBOLIC_LABEL = "Symbolic I0 state (8-bit item; not a spatial map)"
SPATIAL_LABEL = "Resident local observation (E3 17-cell view cone)"


def safe_json(value) -> str:
    """Serialise JSON safe inside a <script type="application/json"> tag."""
    text = json.dumps(value, separators=(",", ":"), sort_keys=True)
    return (text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _diff(before, after):
    if not (isinstance(before, list) and isinstance(after, list) and len(before) == len(after)):
        return None
    return [{"index": i, "from": a, "to": b} for i, (a, b) in enumerate(zip(before, after)) if a != b]


def _unavailable(data):
    return {"unavailable": True, **{k: data[k] for k in ("what", "reason", "missing") if k in data}}


def _observed_change(event, data, previous_state):
    if "item" in data and "result" in data:
        return {"event": event, "op": data.get("op"), "before": list(data["item"]),
                "after": list(data["result"]), "changed": _diff(data["item"], data["result"])}
    if "observation" in data: return {"event": event, "changed": _diff(previous_state, data["observation"])}
    if "reward" in data: return {"event": event, "reward": data["reward"], "done": data["done"]}
    return None


def _explicit_learning(record):
    """Return an explicit learning payload if the contract-compatible record carries one."""
    if record["kind"] != "event": return None
    payload = record.get("learning")
    if payload is None: payload = record["data"].get("learning")
    if payload is None or payload == {} or payload == []: return None
    extra = payload if isinstance(payload, dict) else {"data": payload}
    return {**extra, "event": "learning", "seq": record["seq"], "tick": record["tick"]}


def _unavailable_learning(has_events):
    reason = "no explicit learning event yet" if has_events else "no explicit learning events in this trace"
    return {"unavailable": True, "what": "learning", "reason": reason}


def _new_resident(has_learning=False):
    return {"state": None, "state_kind": None, "state_label": "No resident state observed yet",
            "observation": None, "goal": None, "action": None, "outcome": None,
            "plan": None, "prediction": None, "observed_change": None,
            "learning": _unavailable_learning(has_learning), "unavailable": None, "snapshot": None}


def _apply_resident(resident, record):
    """Apply one resident record to resident-only state; evaluator records never call this."""
    data, type_ = record["data"], record["type"]
    if record["kind"] == "snapshot":
        resident["snapshot"] = {"seq": record["seq"], "tick": record["tick"], "data": copy.deepcopy(data)}
        return
    explicit = _explicit_learning(record)
    if explicit is not None:
        resident["learning"] = explicit
    if type_ == "observed":
        previous = resident["state"]
        if "item" in data:
            resident["state"], resident["state_kind"], resident["state_label"] = list(data["item"]), "symbolic", SYMBOLIC_LABEL
        elif "observation" in data:
            resident["state"], resident["state_kind"], resident["state_label"] = list(data["observation"]), "spatial", SPATIAL_LABEL
        resident["observation"] = {"seq": record["seq"], "tick": record["tick"], "data": copy.deepcopy(data)}
        resident["observed_change"] = _observed_change("observed", data, previous)
    elif type_ == "prediction":
        resident["prediction"] = {"seq": record["seq"], "tick": record["tick"], "data": copy.deepcopy(data)}
    elif type_ == "hypothesis":
        resident["plan"] = {"seq": record["seq"], "tick": record["tick"], "plan": list(data.get("plan", []))}
    elif type_ == "action":
        resident["action"] = {"seq": record["seq"], "tick": record["tick"], "data": copy.deepcopy(data)}
        if "goal" in data: resident["goal"] = list(data["goal"])
        if "item" in data:
            resident["state"], resident["state_kind"], resident["state_label"] = list(data["item"]), "symbolic", SYMBOLIC_LABEL
    elif type_ == "outcome":
        resident["outcome"] = {"seq": record["seq"], "tick": record["tick"], "data": copy.deepcopy(data)}
        previous = resident["state"]
        if "result" in data:
            resident["state"], resident["state_kind"], resident["state_label"] = list(data["result"]), "symbolic", SYMBOLIC_LABEL
        resident["observed_change"] = _observed_change("outcome", data, previous)
    elif type_ == "unavailable":
        marker = _unavailable(data)
        resident["unavailable"] = dict(marker, seq=record["seq"], tick=record["tick"])
        if data.get("what") in ("action", "prediction", "observation", "outcome", "plan"):
            resident[data["what"]] = marker


def _apply_evaluator(evaluator, record, episode_seqs):
    data, type_ = record["data"], record["type"]
    if type_ == "unavailable":
        base = evaluator or {"label": EVALUATOR_LABEL, "kind": "gap", "seq": record["seq"], "tick": record["tick"]}
        return dict(base, unavailable=_unavailable(data))
    if type_ == "episode" or (record["kind"] == "snapshot" and record["view"] == "evaluator"
                              and "walls" in data and "rules" not in data):
        return {"label": EVALUATOR_LABEL, "kind": "episode", "seq": record["seq"], "tick": record["tick"],
                "episode_ref": record["seq"], "index": data.get("index"), "size": data.get("size"),
                "start": data.get("start"), "target": data.get("target"), "query_pos": data.get("query_pos"),
                "optimal": data.get("optimal"), "budget": data.get("budget")}
    if record["kind"] == "snapshot" and record["view"] == "evaluator":
        return {"label": EVALUATOR_LABEL, "kind": "rules", "seq": record["seq"],
                "tick": record["tick"], "rules": copy.deepcopy(data.get("rules", []))}
    return evaluator


def build_view(records) -> dict:
    """Validate records through lab.trace and replay them into self-contained frames."""
    records = list(records)
    gaps = trace.validate(records)  # rejects unsupported versions, payloads, order and bad refs
    episodes = {}
    for record in records:
        if (record["type"] == "episode" or (record["kind"] == "snapshot" and record["view"] == "evaluator"
                                            and "walls" in record["data"] and "rules" not in record["data"])):
            episodes[str(record["seq"])] = record["data"]
    gap_by_next = {last + 1: [first, last] for first, last in gaps}
    has_learning = any(_explicit_learning(r) is not None for r in records if r["view"] == "resident")
    resident, evaluator, frames = _new_resident(has_learning), None, []
    for index, record in enumerate(records):
        if record["view"] == "resident": _apply_resident(resident, record)
        else: evaluator = _apply_evaluator(evaluator, record, episodes)
        frames.append({
            "index": index, "seq": record["seq"], "tick": record["tick"], "kind": record["kind"],
            "type": record["type"], "view": record["view"], "model": record.get("model"),
            "gap_before": gap_by_next.get(record["seq"]),
            "resident": copy.deepcopy(resident), "evaluator": copy.deepcopy(evaluator)})
    source, latest = None, None
    if records:
        first, last = records[0], records[-1]
        source = {"run": first["run"], "world": first["world"], "resident": first["resident"],
                  "models": sorted({r["model"] for r in records if "model" in r}),
                  "records": len(records), "last_seq": last["seq"], "last_tick": last["tick"]}
        snap = trace.latest_snapshot(records, run=first["run"], world=first["world"], resident=first["resident"])
        if snap is not None:
            latest = {"label": EVALUATOR_LABEL if snap["view"] == "evaluator" else "Resident snapshot",
                      "seq": snap["seq"], "tick": snap["tick"], "view": snap["view"],
                      "data": copy.deepcopy(snap["data"])}
    return {"schema": trace.SCHEMA_VERSION, "source": source, "gaps": gaps, "episodes": episodes,
            "latest_snapshot": latest, "frames": frames, "last_seq": records[-1]["seq"] if records else None,
            "last_tick": records[-1]["tick"] if records else None}


def tail_view(records, after_seq=None) -> dict:
    """Incremental view for polling/reconnect: frames strictly after ``after_seq``."""
    view = build_view(records)
    frames = view["frames"] if after_seq is None else [f for f in view["frames"] if f["seq"] > after_seq]
    missing = [[max(first, (after_seq + 1) if after_seq is not None else first), last]
               for first, last in view["gaps"] if last > (after_seq if after_seq is not None else -1)]
    return {"schema": view["schema"], "source": view["source"], "latest_snapshot": view["latest_snapshot"],
            "frames": frames, "episodes": view["episodes"], "gaps": view["gaps"], "missing_after": missing,
            "last_seq": view["last_seq"], "last_tick": view["last_tick"], "stale": not frames}


def render_page(records, *, trace_index=0, trace_names=(), live=False) -> str:
    """Render the standalone static page with the validated view embedded safely."""
    view = build_view(records)
    view["page"] = {"trace": trace_index, "traces": list(trace_names), "live": bool(live)}
    return PAGE_PATH.read_text(encoding="utf-8").replace("__VIEW_JSON__", safe_json(view))


def load_view(path) -> dict:
    return build_view(trace.load_jsonl(path))


def measure(records) -> dict:
    """Small payload/serialisation measurement helper used by the viewer tests/docs."""
    started = time.perf_counter()
    view = build_view(records)
    build_us = (time.perf_counter() - started) * 1e6
    started = time.perf_counter()
    payload = safe_json(view)
    encode_us = (time.perf_counter() - started) * 1e6
    started = time.perf_counter()
    parsed = json.loads(payload)
    parse_us = (time.perf_counter() - started) * 1e6
    return {"records": len(records), "frames": len(view["frames"]), "episodes": len(view["episodes"]),
            "payload_bytes": len(payload.encode("utf-8")), "build_us": round(build_us, 1),
            "encode_us": round(encode_us, 1), "parse_us": round(parse_us, 1), "parsed_frames": len(parsed["frames"])}


class _Handler(BaseHTTPRequestHandler):
    server_version = "PotbrainViewer/1"

    def log_message(self, *args): pass

    def _send(self, code, body, content_type):
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD": self.wfile.write(raw)

    def _records(self, query):
        sources = self.server.sources
        try: index = int(query.get("trace", ["0"])[0])
        except (TypeError, ValueError): raise ValueError("bad trace index")
        if not 0 <= index < len(sources): raise ValueError("unknown trace index")
        return index, trace.load_jsonl(sources[index])

    def do_GET(self):
        parsed, query = urlparse(self.path), parse_qs(urlparse(self.path).query)
        if parsed.path not in ("/", "/index.html", "/api/view", "/api/tail"):
            return self._send(404, "not found\n", "text/plain; charset=utf-8")
        try: index, records = self._records(query)
        except (OSError, ValueError) as error:
            return self._send(400, f"trace error: {error}\n", "text/plain; charset=utf-8")
        try:
            if parsed.path in ("/", "/index.html"):
                body = render_page(records, trace_index=index, live=self.server.follow,
                                   trace_names=[path.name for path in self.server.sources])
                return self._send(200, body, "text/html; charset=utf-8")
            if parsed.path == "/api/view":
                return self._send(200, safe_json(build_view(records)), "application/json")
            raw = query.get("after_seq", [None])[0]
            if raw is None: after = None
            else:
                after = int(raw)
                if after < -1: raise ValueError("after_seq must be >= -1")
            return self._send(200, safe_json(tail_view(records, after)), "application/json")
        except ValueError as error:
            return self._send(400, f"bad request: {error}\n", "text/plain; charset=utf-8")

    def _read_only(self): self._send(405, "read-only viewer\n", "text/plain; charset=utf-8")
    do_POST = do_PUT = do_PATCH = do_DELETE = _read_only
    def do_HEAD(self): return self.do_GET()


def make_server(sources, host="127.0.0.1", port=0, follow=False):
    server = ThreadingHTTPServer((host, port), _Handler)
    server.sources, server.follow = [Path(source) for source in sources], follow
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Read-only OBS-003 trace viewer")
    parser.add_argument("--trace", action="append", default=[], help="trace JSONL path (repeatable)")
    parser.add_argument("--demo", action="store_true", help="serve the I0 and E3a fixtures")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--follow", action="store_true", help="poll the trace file for live growth")
    parser.add_argument("--out", help="write standalone offline HTML instead of serving")
    args = parser.parse_args(argv)
    sources = [Path(path) for path in args.trace] if args.trace else [
        FIXTURES / "i0_demo.jsonl", FIXTURES / "e3a_demo.jsonl"]
    try:
        if args.out:
            records = trace.load_jsonl(sources[0])
            Path(args.out).write_text(render_page(
                records, trace_names=[p.name for p in sources], live=False), encoding="utf-8")
            return 0
        server = make_server(sources, args.host, args.port, args.follow)
    except (OSError, ValueError) as error:
        print(f"viewer error: {error}"); return 1
    print(f"OBS-003 viewer: http://{args.host}:{server.server_address[1]}/ "
          f"(traces: {', '.join(path.name for path in sources)}; GET only, Ctrl+C to stop)")
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
