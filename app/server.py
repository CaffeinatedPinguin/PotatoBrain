"""HTTP server and simulation clock (CPython only).

Runs the world one tick per (3600 / SIM_HOURS_PER_REAL_HOUR) seconds, stores every tick, pushes
updates to browsers with server-sent events and reloads the owner's sim/brain.py when it changes.
"""

import importlib.util
import json
import math
import mimetypes
import os
import queue
import random
import signal
import sys
import threading
import time
import types
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import sim
from app.store import Store, WORLD_VERSION
from sim import config

BRAIN_PATH = Path(sim.__file__).with_name("brain.py")
BRAIN_FUNCTIONS = ("forward", "softmax", "learn")

# The owner's brain is loaded by hand, so that a syntax error while they type does not stop the
# server. The module object stays the same (sim.world holds it); each load replaces its contents.
def not_loaded(*args):
    raise NotImplementedError("sim/brain.py się nie wczytał")


brain = types.ModuleType("sim.brain")
brain.__file__ = str(BRAIN_PATH)
sys.modules["sim.brain"] = brain
sim.brain = brain
for _name in BRAIN_FUNCTIONS:
    setattr(brain, _name, not_loaded)


def load_brain():
    for name in BRAIN_FUNCTIONS:
        setattr(brain, name, not_loaded)
    spec = importlib.util.spec_from_file_location("sim.brain", BRAIN_PATH)
    spec.loader.exec_module(brain)


from sim.world import ACTION_LABELS, INPUT_LABELS, World  # noqa: E402 - needs the brain module above
from sim import exam  # noqa: E402 - must bind the reloadable brain module above

MIN_SPEED = 0.1
MAX_SPEED = 36000.0
MAX_BODY_BYTES = 16 * 1024
SSE_PING_SECONDS = 15
SUBSCRIBER_QUEUE = 256


def check_brain():
    """Run the owner's functions once on a tiny example. Returns (ready, error message)."""
    try:
        weights = [[0.1, -0.2, 0.3, -0.4] for _ in ACTION_LABELS]
        biases = [0.0, 0.1, -0.1]
        inputs = [0.5, 0.5, 0.0, 1.0]
        scores = brain.forward(weights, biases, inputs)
        probs = brain.softmax(scores)
        if len(scores) != 3 or len(probs) != 3 or abs(sum(probs) - 1.0) > 1e-6:
            return False, "forward i softmax muszą zwracać 3 liczby, a szanse sumować się do 1."
        brain.learn(weights, biases, inputs, probs, 0, -0.1, 1.0)
        return True, None
    except NotImplementedError as e:
        return False, "Mózg jeszcze nie jest napisany: " + str(e)
    except Exception as e:  # the owner's code may fail in any way
        return False, "Błąd w sim/brain.py: " + type(e).__name__ + ": " + str(e)


def exam_meta():
    """The exam description for the UI; it needs no brain, so it is available from the first start."""
    return {"world_version": WORLD_VERSION,
            "exam": {"tasks": exam.tasks(), "baseline": exam.baseline()}}


class Simulation:
    def __init__(self, store, speed, seed):
        self.store = store
        self.seed = seed
        self.speed = speed
        self.paused = False
        self.step_requested = False
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.subscribers = set()
        self.subscribers_lock = threading.Lock()
        self.next_tick_at = time.monotonic() + self.seconds_per_tick()
        self.brain_mtime = None
        self.brain_ready = False
        self.brain_error = None
        saved = store.latest_world()
        self.world = World.from_dict(saved) if saved else World.new(random.Random(seed))

    def seconds_per_tick(self):
        return 3600.0 / self.speed

    # --- clock -------------------------------------------------------------------------------

    def run(self):
        while True:
            timeout = min(1.0, max(0.0, self.next_tick_at - time.monotonic()))
            self.wake.wait(timeout)
            self.wake.clear()
            self.refresh_brain()
            with self.lock:
                step, self.step_requested = self.step_requested, False
                due = time.monotonic() >= self.next_tick_at
                if step or (due and not self.paused and self.brain_ready):
                    self.tick_locked()
                if step or due:
                    self.next_tick_at = time.monotonic() + self.seconds_per_tick()

    def refresh_brain(self):
        try:
            mtime = BRAIN_PATH.stat().st_mtime
        except OSError:
            return
        if mtime == self.brain_mtime:
            return
        self.brain_mtime = mtime
        try:
            load_brain()
            ready, error = check_brain()
        except Exception as e:  # e.g. a syntax error while the owner is typing
            ready, error = False, "Błąd w sim/brain.py: " + type(e).__name__ + ": " + str(e)
        with self.lock:
            self.brain_ready, self.brain_error = ready, error
        self.broadcast("status", self.status())

    def tick_locked(self):
        if not self.brain_ready:
            return
        before = self.world.to_dict()
        rng = random.Random(self.seed * 1_000_003 + self.world.tick + 1)
        try:
            result = self.world.step(rng)
        except Exception as e:  # a bug in the owner's brain must not corrupt the world
            self.world = World.from_dict(before)
            self.brain_ready = False
            self.brain_error = "Błąd w sim/brain.py podczas ticka: " + type(e).__name__ + ": " + str(e)
            self.broadcast("status", self.status_locked())
            return
        state = self.world.to_dict()
        sample = self.exam_sample_locked()
        events = self.store.save_tick(state, result["events"], result["metrics"], sample)
        self.broadcast("tick", {"world": state, "events": events, "metrics": result["metrics"],
                                "exam": sample, "clock": self.clock_locked()})

    def exam_sample_locked(self):
        """The exam at the current tick, or None while the owner's brain is not ready."""
        if not self.brain_ready:
            return None
        try:
            return exam.sample(self.world.tick, self.world.citizens)
        except Exception:  # a half-written brain only leaves the exam unknown
            return None

    def control(self, action, value=None):
        with self.lock:
            if action == "pause":
                self.paused = True
            elif action == "resume":
                self.paused = False
                self.next_tick_at = time.monotonic() + self.seconds_per_tick()
            elif action == "step":
                self.step_requested = True
            elif action == "speed":
                self.speed = number(value, MIN_SPEED, MAX_SPEED)
                self.next_tick_at = time.monotonic() + self.seconds_per_tick()
            else:
                raise ValueError("unknown action: " + str(action))
            clock = self.clock_locked()
        self.wake.set()
        self.broadcast("clock", clock)
        return clock

    # --- snapshots ---------------------------------------------------------------------------

    def clock_locked(self):
        return {
            "paused": self.paused, "speed": self.speed, "tick": self.world.tick,
            "seconds_per_tick": self.seconds_per_tick(),
            "next_tick_in": max(0.0, self.next_tick_at - time.monotonic()),
        }

    def status_locked(self):
        return {"brain": {"ready": self.brain_ready, "error": self.brain_error}, "clock": self.clock_locked()}

    def status(self):
        with self.lock:
            return self.status_locked()

    def state(self):
        with self.lock:
            return {
                "world": self.world.to_dict(),
                "clock": self.clock_locked(),
                "brain": {"ready": self.brain_ready, "error": self.brain_error},
                "labels": {"inputs": INPUT_LABELS, "actions": ACTION_LABELS},
                "learning_rate": config.LEARNING_RATE,
                "exam": self.exam_sample_locked(),
            }

    # --- server-sent events ------------------------------------------------------------------

    def subscribe(self):
        q = queue.Queue(maxsize=SUBSCRIBER_QUEUE)
        q.dropped = False
        with self.subscribers_lock:
            self.subscribers.add(q)
        return q

    def unsubscribe(self, q):
        with self.subscribers_lock:
            self.subscribers.discard(q)

    def broadcast(self, name, data):
        message = "event: " + name + "\ndata: " + json.dumps(data) + "\n\n"
        with self.subscribers_lock:
            for q in list(self.subscribers):
                try:
                    q.put_nowait(message)
                except queue.Full:  # a stalled browser reconnects and gets a fresh state
                    q.dropped = True
                    self.subscribers.discard(q)


# --- request validation and the lab --------------------------------------------------------


def number(value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a number")
    if not low <= value <= high:
        raise ValueError("number out of range " + str(low) + ".." + str(high))
    return float(value)


def vector(value, size, low, high):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError("expected a list of " + str(size) + " numbers")
    return [number(v, low, high) for v in value]


def lab(body):
    """Run the owner's functions on any brain and inputs the lab sends; nothing is stored."""
    weights = body.get("weights")
    if not isinstance(weights, list) or len(weights) != len(ACTION_LABELS):
        raise ValueError("weights must be 3 lists of 4 numbers")
    weights = [vector(row, len(INPUT_LABELS), -100, 100) for row in weights]
    biases = vector(body.get("biases"), len(ACTION_LABELS), -100, 100)
    inputs = vector(body.get("inputs"), len(INPUT_LABELS), -10, 10)

    scores = brain.forward(weights, biases, inputs)
    probs = brain.softmax(scores)
    result = {
        "scores": scores,
        "probs": probs,
        "terms": [[weights[a][i] * inputs[i] for i in range(len(inputs))] for a in range(len(weights))],
    }
    if body.get("action") is not None and body.get("reward") is not None:
        action = int(number(body["action"], 0, len(ACTION_LABELS) - 1))
        reward = number(body["reward"], -10, 10)
        lr = number(body.get("lr", config.LEARNING_RATE), 0, 10)
        new_weights = [list(row) for row in weights]
        new_biases = list(biases)
        brain.learn(new_weights, new_biases, inputs, probs, action, reward, lr)
        new_scores = brain.forward(new_weights, new_biases, inputs)
        result["after"] = {"weights": new_weights, "biases": new_biases,
                           "scores": new_scores, "probs": brain.softmax(new_scores)}
    return result


# --- HTTP ------------------------------------------------------------------------------------

PLACEHOLDER = """<!doctype html><html lang="pl"><meta charset="utf-8"><title>PotatoBrain</title>
<body style="font-family:sans-serif;max-width:40rem;margin:3rem auto;padding:0 1rem">
<h1>PotatoBrain</h1><p>Interfejs nie jest jeszcze zbudowany. Symulacja działa pod
<a href="/api/state">/api/state</a>, a kronika pod <a href="/api/events">/api/events</a>.</p></body></html>"""


class Handler(BaseHTTPRequestHandler):
    sim = None
    web_dir = None

    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path == "/api/meta":
                return self.send_json(exam_meta())
            if url.path == "/api/state":
                return self.send_json(self.sim.state())
            if url.path == "/api/exams/first":
                return self.send_json(self.sim.store.first_exam())
            if url.path == "/api/exams":
                limit = max(0, min(int(query.get("limit", ["2000"])[0]), 100000))
                return self.send_json(self.sim.store.exams(limit))
            if url.path == "/api/events":
                before = query.get("before", [None])[0]
                limit = int(query.get("limit", ["50"])[0])
                return self.send_json(self.sim.store.events(int(before) if before else None, min(limit, 500)))
            if url.path == "/api/metrics":
                since = int(query.get("since", ["0"])[0])
                limit = int(query.get("limit", ["5000"])[0])
                return self.send_json(self.sim.store.metrics(since, min(limit, 50000)))
            if url.path == "/api/stream":
                return self.stream()
        except ValueError as e:
            return self.send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        return self.send_static(url.path)

    def do_POST(self):
        url = urlparse(self.path)
        try:
            body = self.read_json()
            if url.path == "/api/control":
                return self.send_json(self.sim.control(body.get("action"), body.get("value")))
            if url.path == "/api/lab":
                if not self.sim.status()["brain"]["ready"]:
                    return self.send_json({"error": self.sim.status()["brain"]["error"]}, HTTPStatus.CONFLICT)
                try:
                    return self.send_json(lab(body))
                except ValueError:
                    raise
                except Exception as e:  # a bug in the owner's brain
                    return self.send_json({"error": "Błąd w sim/brain.py: " + type(e).__name__ + ": " + str(e)},
                                          HTTPStatus.UNPROCESSABLE_ENTITY)
        except ValueError as e:
            return self.send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
        return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            raise ValueError("request body too large")
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError as e:
            raise ValueError("invalid JSON: " + str(e))
        if not isinstance(body, dict):
            raise ValueError("expected a JSON object")
        return body

    def stream(self):
        q = self.sim.subscribe()
        try:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(("event: state\ndata: " + json.dumps(self.sim.state()) + "\n\n").encode())
            self.wfile.flush()
            while not q.dropped:
                try:
                    message = q.get(timeout=SSE_PING_SECONDS)
                except queue.Empty:
                    message = ": ping\n\n"
                self.wfile.write(message.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            self.sim.unsubscribe(q)

    def send_static(self, path):
        if self.web_dir is None or not (self.web_dir / "index.html").is_file():
            return self.send_bytes(PLACEHOLDER.encode(), "text/html; charset=utf-8")
        target = (self.web_dir / path.lstrip("/")).resolve()
        if self.web_dir not in target.parents or not target.is_file():
            target = self.web_dir / "index.html"
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        return self.send_bytes(target.read_bytes(), content_type)

    def send_json(self, data, status=HTTPStatus.OK):
        return self.send_bytes(json.dumps(data).encode(), "application/json; charset=utf-8", status)

    def send_bytes(self, payload, content_type, status=HTTPStatus.OK):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    data_dir = Path(os.environ.get("DATA_DIR", "data"))
    data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(str(data_dir / "potatobrain.sqlite3"))

    seed = store.get_meta("seed")
    if seed is None:
        seed = os.environ.get("SEED") or str(random.SystemRandom().randrange(2**31))
        store.set_meta("seed", seed)
    speed = number(float(os.environ.get("SIM_HOURS_PER_REAL_HOUR", "1")), MIN_SPEED, MAX_SPEED)

    sim = Simulation(store, speed, int(seed))
    threading.Thread(target=sim.run, name="clock", daemon=True).start()

    web_dir = Path(os.environ.get("WEB_DIR", "web/dist")).resolve()
    handler = type("PotatoHandler", (Handler,), {"sim": sim, "web_dir": web_dir})
    port = int(os.environ.get("PORT", "8080"))
    server = ThreadingHTTPServer(("0.0.0.0", port), handler)
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    print("PotatoBrain: port " + str(port) + ", tick " + str(sim.world.tick) + ", seed " + str(seed)
          + ", " + str(speed) + " sim h per real h", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
