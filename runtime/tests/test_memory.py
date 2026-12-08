"""LAB-006 runtime: the ``ala-grumem`` format, the memory write rules and agent isolation."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from lab.env import CueRecall
from runtime import checkpoint, memory

BASE = memory.BASE_KEYS
GATE = memory.GATE_KEYS


def weights(variant: str = "5a", seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    shapes = {
        "weight_ih": (192, memory.INPUTS),
        "weight_hh": (192, 64),
        "bias_ih": (192,),
        "bias_hh": (192,),
        "weight_out": (4, 64),
        "bias_out": (4,),
    }
    data = {key: rng.uniform(-0.3, 0.3, shape).astype(np.float32)
            for key, shape in shapes.items()}
    if variant == "5b":
        data["gate_weight_x"] = rng.uniform(-0.3, 0.3, 6).astype(np.float32)
        data["gate_weight_h"] = rng.uniform(-0.3, 0.3, 64).astype(np.float32)
        data["gate_bias"] = np.array(0.1, np.float32)
    return data


class CheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _saved(self, variant: str = "5a") -> pathlib.Path:
        path = self.tmp / "model.npz"
        memory.save(path, weights(variant))
        return path

    def _payload(self, variant: str = "5a") -> dict:
        with np.load(self._saved(variant), allow_pickle=False) as archive:
            return {key: archive[key] for key in archive.files}

    def test_roundtrip_writes_exactly_path_and_meta(self) -> None:
        for variant in memory.VARIANTS:
            with self.subTest(variant=variant):
                data = weights(variant, seed=1)
                path = self.tmp / f"{variant}.npz"
                memory.save(path, data)
                loaded = memory.load(path)
                self.assertEqual(set(loaded), set(BASE) | (set(GATE) if variant == "5b" else set()))
                for key, value in data.items():
                    np.testing.assert_array_equal(loaded[key], value)
                with np.load(path, allow_pickle=False) as archive:
                    meta = json.loads(str(archive["meta"]))
                self.assertEqual(meta, memory._meta(variant))
                self.assertEqual(meta["format"], "ala-grumem")
                self.assertEqual([p.name for p in self.tmp.iterdir()], [f"{variant}.npz"])
                path.unlink()

    def test_load_rejects_bad_files(self) -> None:
        good = self._payload()
        meta = json.loads(str(good["meta"]))
        payloads = {
            "shape": {**good, "weight_hh": np.zeros((192, 63), np.float32)},
            "missing": {key: value for key, value in good.items() if key != "bias_out"},
            "extra": {**good, "unknown": np.zeros(1, np.float32)},
            "float64": {**good, "bias_ih": good["bias_ih"].astype(np.float64)},
            "nan": {**good, "bias_hh": np.full(192, np.nan, np.float32)},
            "object": {**good, "bias_out": np.array([object()], dtype=object)},
        }
        for name, payload in payloads.items():
            path = self.tmp / f"{name}.npz"
            np.savez(path, **payload)
            with self.subTest(name=name), self.assertRaises(memory.CheckpointError):
                memory.load(path)
        bad_meta = {
            "format": {**meta, "format": "ala-gru"},
            "variant": {**meta, "variant": "5c"},
            "extra": {**meta, "extra": 1},
            "vector": "VECTOR",
            "bytes": "BYTES",
            "notjson": "{",
            "notdict": "[]",
        }
        for name, value in bad_meta.items():
            if value == "VECTOR":
                raw = np.array([json.dumps(meta)])
            elif value == "BYTES":
                raw = np.array(json.dumps(meta).encode())
            else:
                raw = np.array(value)
            path = self.tmp / f"meta-{name}.npz"
            np.savez(path, **{**good, "meta": raw})
            with self.subTest(name=f"meta-{name}"), self.assertRaises(memory.CheckpointError):
                memory.load(path)
        (self.tmp / "junk.npz").write_bytes(b"junk")
        self.assertRaises(memory.CheckpointError, memory.load, self.tmp / "junk.npz")
        self.assertRaises(memory.CheckpointError, memory.load, self.tmp / "absent.npz")

    def test_an_ala_gru_checkpoint_is_a_different_format(self) -> None:
        path = self.tmp / "gru.npz"
        checkpoint.save(path, {key: weights()[key] for key in checkpoint.KEYS})
        with self.assertRaises(memory.CheckpointError):
            memory.load(path)

    def test_save_rejects_bad_weights(self) -> None:
        good = weights()
        gate = weights("5b")
        cases = {
            "shape": {**good, "weight_ih": np.zeros((192, 6), np.float32)},
            "float64": {**good, "bias_out": good["bias_out"].astype(np.float64)},
            "nan": {**good, "weight_out": np.full((4, 64), np.nan, np.float32)},
            "missing": {key: value for key, value in good.items() if key != "bias_ih"},
            "extra": {**good, "unknown": np.zeros(1, np.float32)},
            "partial gate": {**good, "gate_bias": np.zeros((), np.float32)},
            "bad gate": {**gate, "gate_weight_x": np.zeros(5, np.float32)},
            "not a dict": [],
        }
        for name, data in cases.items():
            with self.subTest(name=name), self.assertRaises(memory.CheckpointError):
                memory.save(self.tmp / f"bad-{name}.npz", data)
        self.assertFalse(any(self.tmp.iterdir()))


class PolicyTest(unittest.TestCase):
    def test_5a_writes_only_on_the_cue(self) -> None:
        policy = memory.Policy(weights("5a"))
        hidden, state = policy.start(2)
        cue = np.array([[1, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 0]], np.float32)
        _, hidden, state = policy.step(cue, hidden, state)
        np.testing.assert_array_equal(state[0], [1, 0, 0, 0])
        np.testing.assert_array_equal(state[1], [0, 0, 0, 0])
        distractor = np.array([[0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 1, 0]], np.float32)
        _, _, state = policy.step(distractor, hidden, state)
        np.testing.assert_array_equal(state[0], [1, 0, 0, 0])
        np.testing.assert_array_equal(state[1], [0, 0, 0, 1])

    def test_5b_gate_and_write_match_the_formula(self) -> None:
        policy = memory.Policy(weights("5b", seed=2))
        rng = np.random.default_rng(3)
        hidden = rng.uniform(-0.5, 0.5, (2, 64)).astype(np.float32)
        state = rng.uniform(-0.5, 0.5, (2, 4)).astype(np.float32)
        observations = rng.uniform(0.0, 1.0, (2, 6)).astype(np.float32)
        params = policy._params
        values = (observations @ params["gate_weight_x"]
                  + hidden @ params["gate_weight_h"] + params["gate_bias"])
        gate = 1.0 / (1.0 + np.exp(-values))
        expected = gate[:, None] * observations[:, :4] + (1.0 - gate[:, None]) * state
        np.testing.assert_allclose(policy.gate(observations, hidden), gate, rtol=1e-6)
        _, _, got = policy.step(observations, hidden, state)
        np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    def test_step_rejects_bad_shapes_and_5a_has_no_gate(self) -> None:
        policy = memory.Policy(weights("5a"))
        hidden, state = policy.start(2)
        calls = [
            lambda: policy.step(np.zeros((2, 5), np.float32), hidden, state),
            lambda: policy.step(np.zeros((2, 6), np.float32), np.zeros((2, 63), np.float32), state),
            lambda: policy.step(np.zeros((2, 6), np.float32), hidden, np.zeros((2, 3), np.float32)),
            lambda: policy.start(0),
            lambda: policy.gate(np.zeros((2, 6), np.float32), hidden),
        ]
        for call in calls:
            with self.assertRaises(ValueError):
                call()
        hidden2, state2 = policy.start(2)
        self.assertFalse(hidden2.any() or state2.any())
        self.assertIsNot(hidden2, state2)
        hidden2[0] = 1.0
        self.assertFalse(policy.start(2)[0].any())


class AgentIsolationTest(unittest.TestCase):
    def test_two_agents_do_not_share_memory_or_state_and_reset_clears_them(self) -> None:
        policy = memory.Policy(weights("5a"))
        episode_a = CueRecall(3).episode("val", 0)
        episode_b = CueRecall(3).episode("val", 1)

        def play(agent, episode):
            return [agent.act(episode.observation(tick)) for tick in range(episode.length)]

        expected_a = play(memory.MemoryAgent(policy), episode_a)
        expected_b = play(memory.MemoryAgent(policy), episode_b)
        first, second = memory.MemoryAgent(policy), memory.MemoryAgent(policy)
        got_a, got_b = [], []
        for tick in range(episode_a.length):
            got_a.append(first.act(episode_a.observation(tick)))
            got_b.append(second.act(episode_b.observation(tick)))
        self.assertEqual(got_a, expected_a)
        self.assertEqual(got_b, expected_b)
        first.reset()
        self.assertEqual(play(first, episode_a), expected_a)

    def test_act_returns_a_plain_integer(self) -> None:
        agent = memory.MemoryAgent(memory.Policy(weights()))
        action = agent.act(CueRecall(1).episode("val", 0).observation(0))
        self.assertIs(type(action), int)


class NoTorchTest(unittest.TestCase):
    def test_runtime_memory_does_not_import_torch(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[2]
        code = "import sys, runtime.memory; raise SystemExit('torch' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], cwd=root)
        self.assertEqual(result.returncode, 0, "runtime.memory imported torch")


if __name__ == "__main__":
    unittest.main()
