"""Checkpoint format, metadata and rejection of bad files."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import numpy as np

from runtime import checkpoint

KEYS = checkpoint.KEYS


def weights(inputs: int = 6, outputs: int = 4, hidden: int = 64, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    gate = 3 * hidden
    shapes = {
        "weight_ih": (gate, inputs),
        "weight_hh": (gate, hidden),
        "bias_ih": (gate,),
        "bias_hh": (gate,),
        "weight_out": (outputs, hidden),
        "bias_out": (outputs,),
    }
    return {key: rng.uniform(-0.3, 0.3, shape).astype(np.float32) for key, shape in shapes.items()}


class CheckpointTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _saved(self, inputs: int = 6, outputs: int = 4) -> pathlib.Path:
        path = self.tmp / "model.ckpt"
        checkpoint.save(path, weights(inputs, outputs))
        return path

    def _rejected(self, path: pathlib.Path) -> None:
        with self.assertRaises(checkpoint.CheckpointError):
            checkpoint.load(path)

    def test_roundtrip_writes_exactly_path(self) -> None:
        data = weights(101, 6, seed=1)
        path = self.tmp / "model.ckpt"
        checkpoint.save(path, data)
        loaded = checkpoint.load(path)
        self.assertEqual(set(loaded), set(KEYS))
        for key in KEYS:
            np.testing.assert_array_equal(loaded[key], data[key])
            self.assertEqual(loaded[key].dtype, np.float32)
        self.assertEqual([item.name for item in self.tmp.iterdir()], ["model.ckpt"])
        self.assertFalse((self.tmp / "model.ckpt.npz").exists())
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta"]))
        self.assertEqual(
            meta,
            {
                "format": "ala-gru",
                "version": 1,
                "inputs": 101,
                "hidden": 64,
                "outputs": 6,
                "dtype": "float32",
                "gate_order": ["r", "z", "n"],
                "reset": "zeros",
            },
        )

    def test_roundtrip_every_allowed_hidden_size(self) -> None:
        for hidden in (32, 128, 256):
            with self.subTest(hidden=hidden):
                data = weights(6, 4, hidden, seed=hidden)
                path = self.tmp / f"model-h{hidden}.ckpt"
                checkpoint.save(path, data)
                loaded = checkpoint.load(path)
                self.assertEqual(set(loaded), set(KEYS))
                for key in KEYS:
                    np.testing.assert_array_equal(loaded[key], data[key])
                    self.assertEqual(loaded[key].dtype, np.float32)
                    self.assertEqual(loaded[key].shape, data[key].shape)
                with np.load(path, allow_pickle=False) as archive:
                    meta = json.loads(str(archive["meta"]))
                self.assertEqual(meta["hidden"], hidden)

    def test_save_rejects_bad_weights(self) -> None:
        good = weights()
        cases = {
            "shape": {**good, "weight_ih": np.zeros((192, 0), np.float32)},
            "float64": {**good, "bias_out": good["bias_out"].astype(np.float64)},
            "nan": {**good, "bias_hh": np.full(192, np.nan, np.float32)},
            "inf": {**good, "weight_out": np.full((4, 64), np.inf, np.float32)},
            "missing": {key: value for key, value in good.items() if key != "bias_ih"},
            "extra": {**good, "unknown": np.zeros(1, np.float32)},
        }
        for name, data in cases.items():
            with self.subTest(name=name), self.assertRaises(checkpoint.CheckpointError):
                checkpoint.save(self.tmp / f"bad-{name}.npz", data)
        with self.assertRaises(checkpoint.CheckpointError):
            checkpoint.save(self.tmp / "not-a-dict.npz", [])
        self.assertFalse(any(self.tmp.iterdir()))

    def test_load_rejects_bad_files(self) -> None:
        saved = self._saved()
        with np.load(saved, allow_pickle=False) as archive:
            good = {key: archive[key] for key in archive.files}
        meta = json.loads(str(good["meta"]))
        payloads = {
            "shape": {**good, "weight_hh": np.zeros((192, 63), np.float32)},
            "missing": {key: value for key, value in good.items() if key != "bias_out"},
            "extra": {**good, "unknown": np.zeros(1, np.float32)},
            "float64": {**good, "bias_ih": good["bias_ih"].astype(np.float64)},
            "nan": {**good, "bias_hh": np.full(192, np.nan, np.float32)},
            "inf": {**good, "bias_out": np.full(4, np.inf, np.float32)},
            "object": {**good, "bias_out": np.array([object()], dtype=object)},
        }
        for name, payload in payloads.items():
            path = self.tmp / f"{name}.npz"
            np.savez(path, **payload)
            with self.subTest(name=name):
                self._rejected(path)

        bad_meta = {
            "format": {**meta, "format": "other"},
            "version": {**meta, "version": 2},
            "dtype": {**meta, "dtype": "float64"},
            "gates": {**meta, "gate_order": ["z", "r", "n"]},
            "hidden": {**meta, "hidden": 48},
            "inputs": {**meta, "inputs": 7},
            "outputs": {**meta, "outputs": 5},
            "reset": {**meta, "reset": "random"},
            "notjson": "{",
            "notdict": "[]",
            "vector": "VECTOR",
            "bytes": "BYTES",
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
            with self.subTest(name=f"meta-{name}"):
                self._rejected(path)

        (self.tmp / "cut.npz").write_bytes(saved.read_bytes()[:200])
        (self.tmp / "junk.npz").write_bytes(b"junk")
        for path in (self.tmp / "cut.npz", self.tmp / "junk.npz", self.tmp / "absent.npz"):
            with self.subTest(name=path.name):
                self._rejected(path)


if __name__ == "__main__":
    unittest.main()
