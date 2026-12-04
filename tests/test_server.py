"""HTTP API and exam persistence: a real server on port 0, closed after every test."""

import http.client
import json
import math
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import sim.exam as exam_module
import sim.world as world_module
import app.server as server
from app.store import Store


def softmax(scores):
    top = max(scores)
    values = [math.exp(score - top) for score in scores]
    total = sum(values)
    return [value / total for value in values]


def forward(weights, biases, inputs):
    return [sum(w * x for w, x in zip(row, inputs)) + b for row, b in zip(weights, biases)]


# In tests the modules may have been imported before app.server replaced sim.brain.
world_module.brain = server.brain
exam_module.brain = server.brain


class ServerExam(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "potatobrain.sqlite3"
        self.store = Store(str(path))
        self.sim = server.Simulation(self.store, 1.0, 7)
        self.sim.brain_ready = True
        patcher = mock.patch.multiple(server.brain, forward=forward, softmax=softmax,
                                      learn=lambda *args: None)
        patcher.start()
        self.addCleanup(patcher.stop)
        handler = type("TestHandler", (server.Handler,), {"sim": self.sim, "web_dir": None})
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.sim.broadcast("close", {})  # wake a stream handler blocked on its queue
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)
        self.store.db.close()
        self.tmp.cleanup()

    def get(self, path):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_meta_describes_the_tasks_and_the_computed_baseline(self):
        status, meta = self.get("/api/meta")
        self.assertEqual(status, 200)
        self.assertEqual(meta["world_version"], "osada-2")
        self.assertEqual(len(meta["exam"]["tasks"]), 5)
        self.assertAlmostEqual(meta["exam"]["baseline"], 40.0)

    def test_every_tick_stores_and_serves_an_exam_sample(self):
        for _ in range(3):
            self.sim.tick_locked()

        status, state = self.get("/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(state["exam"]["tick"], 3)
        self.assertEqual(len(state["exam"]["tasks"]), 5)

        status, samples = self.get("/api/exams?limit=2")
        self.assertEqual(status, 200)
        self.assertEqual([s["tick"] for s in samples], [2, 3])
        self.assertEqual(samples[-1]["citizens"], state["exam"]["citizens"])

    def test_exam_is_served_while_the_world_is_paused(self):
        self.sim.paused = True
        status, state = self.get("/api/state")
        self.assertEqual(status, 200)
        self.assertIsNotNone(state["exam"])
        self.assertEqual(self.get("/api/exams")[1], [])

    def test_exam_is_null_without_a_ready_brain(self):
        self.sim.brain_ready = False
        status, state = self.get("/api/state")
        self.assertEqual(status, 200)
        self.assertIsNone(state["exam"])

    def test_first_exam_is_the_oldest_sample_or_null(self):
        status, first = self.get("/api/exams/first")
        self.assertEqual(status, 200)
        self.assertIsNone(first)

        for _ in range(3):
            self.sim.tick_locked()
        status, first = self.get("/api/exams/first")
        self.assertEqual(status, 200)
        self.assertEqual(first["tick"], 1)
        self.assertEqual(first, self.get("/api/exams?limit=10")[1][0])

    def test_stream_carries_the_exam_with_each_tick(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request("GET", "/api/stream")
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            name, state = self.read_event(response)
            self.assertEqual(name, "state")
            self.assertIsNotNone(state["exam"])

            self.sim.tick_locked()
            name, payload = self.read_event(response)
            self.assertEqual(name, "tick")
            self.assertEqual(payload["exam"]["tick"], 1)
            self.assertEqual(len(payload["exam"]["citizens"]), 12)
        finally:
            connection.close()

    @staticmethod
    def read_event(response):
        name = response.readline().decode("utf-8").strip()
        data = response.readline().decode("utf-8").strip()
        response.readline()  # the blank line that ends the event
        return name[7:], json.loads(data[6:])


if __name__ == "__main__":
    unittest.main()
