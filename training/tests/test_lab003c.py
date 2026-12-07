"""LAB-003: the training runner, the summarizer refusals and the archive (lab003c)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

import numpy as np

from training import summarize

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False

SHA = "a" * 64
CHECKPOINT = b"fake checkpoint"
CHECKPOINT_SHA = hashlib.sha256(CHECKPOINT).hexdigest()


def manifest(
    backend: str,
    *,
    updates: int = 20,
    updates_done: int = 20,
    stop: bool = False,
    init_sha: str = SHA,
    data_sha: str = "b" * 64,
    commit: str = "abc",
    dirty: str = "no",
    image: str = "sha256:img",
    reached: int | None = None,
    checkpoint_sha: str = CHECKPOINT_SHA,
) -> dict:
    """One runner manifest with just enough fields for the summarizer."""
    reached = updates_done if reached is None else reached
    return {
        "commit": commit,
        "dirty": dirty,
        "image": image,
        "versions": {"numpy": "2.5.5", "torch": None if backend == "numpy" else "2.15.0+cpu"},
        "config": {
            "backend": backend,
            "delay": 5,
            "inputs": 6,
            "outputs": 4,
            "hidden": 64,
            "seed": 0,
            "updates": updates,
            "batch": 64,
            "lr": 0.01,
            "threads": 1,
            "eval_every": 20,
            "val_episodes": 64,
            "target": 0.99,
            "stop_at_target": stop,
        },
        "effective_threads": 1,
        "init_weights_sha256": init_sha,
        "train_data_sha256": data_sha,
        "updates_done": updates_done,
        "update_wall_s": 1.0,
        "update_cpu_s": 0.5,
        "data_wall_s": 0.1,
        "eval_wall_s": 0.05,
        "updates_per_s": 20.0,
        "episodes_per_s": 1280.0,
        "peak_rss_kib": 1024.0,
        "curve": [
            {"update": 0, "train_loss": None, "val_accuracy": 0.25, "update_wall_s": 0.0},
            {"update": updates_done, "train_loss": 0.5, "val_accuracy": 0.95,
             "update_wall_s": 1.0},
        ],
        "target_reached_update": reached,
        "target_update_wall_s": 1.0 if reached is not None else None,
        "final_val_accuracy": 0.95,
        "checkpoint_sha256": checkpoint_sha,
    }


PARITY = {
    "passed": True,
    "output_max_abs": 1e-6,
    "hidden_max_abs": 2e-6,
    "tolerance": 1e-4,
    "agents": 20,
    "ticks": 200,
    "checkpoint_sha256": CHECKPOINT_SHA,
}


def write_run(root: pathlib.Path, name: str, value: dict, parity: dict | None = None,
              checkpoint: bool = False) -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(value), encoding="utf-8")
    if parity is not None:
        (directory / "parity.json").write_text(json.dumps(parity), encoding="utf-8")
    if checkpoint:
        (directory / "checkpoint.npz").write_bytes(CHECKPOINT)


def matrix(root: pathlib.Path, *, parity: bool = True) -> None:
    """A minimal valid matrix: one throughput pair and one time-to-target pair."""
    for backend in ("numpy", "torch"):
        write_run(root, f"thr-{backend}-i6-t1-r1", manifest(backend))
        write_run(
            root, f"ttt-{backend}-d5-s0",
            manifest(backend, updates=40, updates_done=40, stop=True),
            PARITY if parity else None,
            checkpoint=True,
        )


def summarizer(directory: pathlib.Path, *args: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = summarize.main([str(directory), *args])
    return code, stdout.getvalue(), stderr.getvalue()


def edit_json(path: pathlib.Path, changes: dict) -> None:
    """Apply changes to a JSON document; a value of ``...`` removes the key."""
    data = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is ...:
            data.pop(key, None)
        else:
            data[key] = value
    path.write_text(json.dumps(data), encoding="utf-8")


def rewrite_archive(source: pathlib.Path, output: pathlib.Path, *,
                    replace: dict[str, bytes] | None = None,
                    remove: tuple[str, ...] = ()) -> None:
    """Copy a summary archive, dropping or replacing selected members."""
    with tarfile.open(source, "r:*") as src, tarfile.open(output, "w:xz") as dst:
        for member in src.getmembers():
            if member.name in remove:
                continue
            stream = src.extractfile(member) if member.isfile() else None
            data = stream.read() if stream is not None else None
            if data is not None and replace and member.name in replace:
                data = replace[member.name]
            if data is not None:
                member.size = len(data)
            dst.addfile(member, io.BytesIO(data) if data is not None else None)


class RunnerTest(unittest.TestCase):
    def _run(self, out: pathlib.Path, *extra: str) -> int:
        from training import run

        return run.main([
            "--backend", "numpy", "--delay", "3", "--inputs", "6", "--seed", "0",
            "--updates", "2", "--batch", "8", "--lr", "0.02", "--threads", "1",
            "--eval-every", "1", "--val-episodes", "8", "--target", "0.99",
            "--commit", "abc", "--dirty", "no", "--image", "img", "--out", str(out), *extra,
        ])

    def test_numpy_run_writes_a_deterministic_manifest_and_checkpoint(self) -> None:
        from runtime import checkpoint
        from training import init, run

        with tempfile.TemporaryDirectory() as name:
            first, second = pathlib.Path(name) / "a", pathlib.Path(name) / "b"
            self.assertEqual(self._run(first), 0)
            self.assertEqual(self._run(second), 0)
            value = json.loads((first / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(value["updates_done"], 2)
            self.assertEqual([point["update"] for point in value["curve"]], [0, 1, 2])
            self.assertEqual(value["curve"][-1]["update"], value["updates_done"])
            self.assertEqual(value["final_val_accuracy"], value["curve"][-1]["val_accuracy"])
            self.assertIsNone(value["versions"]["torch"])
            self.assertEqual(
                value["init_weights_sha256"], run._weights_sha256(init.init_weights(0, 6, 4))
            )
            for field in ("update_wall_s", "data_wall_s", "eval_wall_s", "peak_rss_kib",
                          "updates_per_s", "episodes_per_s"):
                self.assertGreater(value[field], 0, field)
            self.assertEqual(
                value["checkpoint_sha256"],
                hashlib.sha256((first / "checkpoint.npz").read_bytes()).hexdigest(),
            )
            self.assertEqual(set(checkpoint.load(first / "checkpoint.npz")),
                             {"weight_ih", "weight_hh", "bias_ih", "bias_hh",
                              "weight_out", "bias_out"})
            other = json.loads((second / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(value["init_weights_sha256"], other["init_weights_sha256"])
            self.assertEqual(value["train_data_sha256"], other["train_data_sha256"])
            self.assertEqual((first / "checkpoint.npz").read_bytes(),
                             (second / "checkpoint.npz").read_bytes())

    def test_bad_configuration_leaves_no_files(self) -> None:
        from training import run

        cases = (("--updates", "0"), ("--inputs", "5"), ("--batch", "0"),
                 ("--threads", "0"), ("--lr", "0"), ("--target", "0"))
        with tempfile.TemporaryDirectory() as name:
            for index, (flag, value) in enumerate(cases):
                with self.subTest(flag=flag):
                    out = pathlib.Path(name) / str(index)
                    stderr = io.StringIO()
                    args = ["--backend", "numpy", "--delay", "3", "--out", str(out),
                            flag, value]
                    with contextlib.redirect_stderr(stderr):
                        code = run.main(args)
                    self.assertNotEqual(code, 0)
                    self.assertNotIn("Traceback", stderr.getvalue())
                    self.assertFalse((out / "manifest.json").exists())
                    self.assertFalse((out / "checkpoint.npz").exists())

    def test_nan_result_leaves_no_files(self) -> None:
        from training import numpy_trainer, run

        with tempfile.TemporaryDirectory() as name:
            out = pathlib.Path(name) / "run"
            stderr = io.StringIO()
            with mock.patch.object(numpy_trainer.Trainer, "update", return_value=float("nan")):
                with contextlib.redirect_stderr(stderr):
                    code = self._run(out)
            self.assertNotEqual(code, 0)
            self.assertIn("not JSON compliant", stderr.getvalue())
            self.assertNotIn("Traceback", stderr.getvalue())
            self.assertFalse((out / "manifest.json").exists())
            self.assertFalse((out / "checkpoint.npz").exists())

    def test_import_does_not_load_torch(self) -> None:
        root = pathlib.Path(__file__).resolve().parents[2]
        code = "import sys, training.run; raise SystemExit('torch' in sys.modules)"
        result = subprocess.run([sys.executable, "-c", code], cwd=root)
        self.assertEqual(result.returncode, 0, "training/run.py imported torch")

    @unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
    def test_torch_run_writes_a_manifest(self) -> None:
        from runtime import checkpoint
        from training import run

        with tempfile.TemporaryDirectory() as name:
            out = pathlib.Path(name) / "run"
            code = run.main([
                "--backend", "torch", "--delay", "3", "--inputs", "6", "--seed", "1",
                "--updates", "2", "--batch", "8", "--lr", "0.02", "--threads", "1",
                "--eval-every", "2", "--val-episodes", "8", "--target", "0.99",
                "--out", str(out),
            ])
            self.assertEqual(code, 0)
            value = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertIsNotNone(value["versions"]["torch"])
            self.assertEqual(value["effective_threads"], 1)
            checkpoint.load(out / "checkpoint.npz")


class SummarizeTest(unittest.TestCase):
    def test_valid_matrix_prints_all_sections(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            matrix(root)
            code, stdout, stderr = summarizer(root)
            self.assertEqual(code, 0, stderr)
            self.assertEqual(stderr, "")
            for heading in ("## Throughput", "## Time to target", "## Validation curves"):
                self.assertIn(heading, stdout)
            self.assertIn("| 20.00 |", stdout)
            self.assertIn("ttt-numpy-d5-s0", stdout)
            self.assertIn("| 40 |", stdout)

    def test_each_refusal_is_nonzero_without_traceback(self) -> None:
        def broken_pair(root: pathlib.Path) -> None:
            write_run(root, "thr-numpy-i6-t1-r1", manifest("numpy"))

        def unequal(root: pathlib.Path) -> None:
            write_run(root, "thr-numpy-i6-t1-r1", manifest("numpy"))
            write_run(root, "thr-numpy-i6-t1-r2", manifest("numpy"))
            write_run(root, "thr-torch-i6-t1-r1", manifest("torch"))

        def init(root: pathlib.Path) -> None:
            write_run(root, "thr-numpy-i6-t1-r1", manifest("numpy"))
            write_run(root, "thr-torch-i6-t1-r1", manifest("torch", init_sha="d" * 64))

        def data(root: pathlib.Path) -> None:
            write_run(root, "thr-numpy-i6-t1-r1", manifest("numpy"))
            write_run(root, "thr-torch-i6-t1-r1", manifest("torch", data_sha="d" * 64))

        def parity(root: pathlib.Path) -> None:
            write_run(root, "ttt-numpy-d5-s0", manifest("numpy", stop=True),
                      PARITY, checkpoint=True)
            write_run(root, "ttt-torch-d5-s0", manifest("torch", stop=True),
                      {**PARITY, "passed": False}, checkpoint=True)

        def commit(root: pathlib.Path) -> None:
            write_run(root, "thr-numpy-i6-t1-r1", manifest("numpy"))
            write_run(root, "thr-torch-i6-t1-r1", manifest("torch", commit="def"))

        def corrupt(root: pathlib.Path) -> None:
            (root / "bad").mkdir()
            (root / "bad" / "manifest.json").write_text("{", encoding="utf-8")

        cases = {
            "missing pair": (broken_pair, "missing torch"),
            "unequal counts": (unequal, "2 numpy runs vs 1 torch runs"),
            "init hash": (init, "init_weights_sha256 differs"),
            "train data": (data, "train_data_sha256 differs"),
            "parity": (parity, "parity passed is not true"),
            "commit": (commit, "span 2 commits"),
            "json": (corrupt, "invalid JSON"),
        }
        for label, (build, expected) in cases.items():
            with self.subTest(label):
                with tempfile.TemporaryDirectory() as name:
                    root = pathlib.Path(name)
                    build(root)
                    code, _, stderr = summarizer(root)
                    self.assertNotEqual(code, 0)
                    self.assertIn(expected, stderr)
                    self.assertNotIn("Traceback", stderr)
        with tempfile.TemporaryDirectory() as name:
            code, _, stderr = summarizer(pathlib.Path(name))
            self.assertNotEqual(code, 0)
            self.assertIn("no manifests", stderr)

    def test_nan_and_missing_parity_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            matrix(root, parity=False)
            code, _, stderr = summarizer(root)
            self.assertNotEqual(code, 0)
            self.assertIn("missing parity.json", stderr)
            value = json.loads((root / "thr-numpy-i6-t1-r1" / "manifest.json").read_text())
            value["peak_rss_kib"] = float("inf")
            (root / "thr-numpy-i6-t1-r1" / "manifest.json").write_text(
                json.dumps(value), encoding="utf-8")
            code, _, stderr = summarizer(root)
            self.assertNotEqual(code, 0)
            self.assertIn("non-finite", stderr)
            self.assertNotIn("Traceback", stderr)


class BoundParityTest(unittest.TestCase):
    """lab003d: a ``ttt-*`` report is bound to its checkpoint and its numbers are checked."""

    def _refuse(self, edits: dict[str, dict], expected: str,
                checkpoint: bytes | bool = True) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name)
            matrix(root)
            path = root / "ttt-torch-d5-s0" / "checkpoint.npz"
            if checkpoint is False:
                path.unlink()
            elif checkpoint is not True:
                path.write_bytes(checkpoint)
            for side, change in edits.items():
                edit_json(root / "ttt-torch-d5-s0" / f"{side}.json", change)
            code, _, stderr = summarizer(root)
            self.assertNotEqual(code, 0)
            self.assertIn(expected, stderr)
            self.assertNotIn("Traceback", stderr)

    def test_checkpoint_binding_and_parity_numbers(self) -> None:
        differs = "checkpoint_sha256 differs between manifest and parity"
        missing = "checkpoint_sha256 is missing or empty"
        finite = "must be a finite number"
        cases = [
            ("manifest differs", {"manifest": {"checkpoint_sha256": "d" * 64}}, differs),
            ("parity empty", {"parity": {"checkpoint_sha256": ""}}, f"parity {missing}"),
            ("manifest removed", {"manifest": {"checkpoint_sha256": ...}}, f"manifest {missing}"),
            ("checkpoint tampered", {}, "checkpoint.npz does not match", CHECKPOINT + b"x"),
            ("checkpoint missing", {}, "checkpoint.npz is missing", False),
            ("output too large", {"parity": {"output_max_abs": 1e-3}}, "exceeds"),
            ("hidden negative", {"parity": {"hidden_max_abs": -1.0}}, "must be non-negative"),
            ("output string", {"parity": {"output_max_abs": "0"}}, finite),
            ("output null", {"parity": {"output_max_abs": None}}, finite),
            ("output bool", {"parity": {"output_max_abs": True}}, finite),
            ("output nan", {"parity": {"output_max_abs": float("nan")}}, finite),
            ("tolerance other", {"parity": {"tolerance": 1.0}}, "is not 0.0001"),
            ("tolerance null", {"parity": {"tolerance": None}}, finite),
            ("agents zero", {"parity": {"agents": 0}}, "parity agents must be an integer >= 1"),
            ("ticks bool", {"parity": {"ticks": True}}, "parity ticks must be an integer >= 1"),
            ("ticks float", {"parity": {"ticks": 2.0}}, "parity ticks must be an integer >= 1"),
            ("ticks removed", {"parity": {"ticks": ...}}, "parity ticks must be an integer >= 1"),
        ]
        for label, edits, expected, *rest in cases:
            with self.subTest(label):
                self._refuse(edits, expected, checkpoint=rest[0] if rest else True)

    def test_archive_hashes_stored_checkpoints_only(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root)
            source = pathlib.Path(name) / "source.tar.xz"
            self.assertEqual(summarizer(root, "--archive", str(source))[0], 0)
            missing = pathlib.Path(name) / "missing.tar.xz"
            rewrite_archive(source, missing, remove=("ttt-numpy-d5-s0/checkpoint.npz",))
            self.assertEqual(summarizer(missing)[0], 0)
            broken = pathlib.Path(name) / "broken.tar.xz"
            rewrite_archive(source, broken,
                            replace={"ttt-numpy-d5-s0/checkpoint.npz": b"tampered"})
            code, _, stderr = summarizer(broken)
            self.assertNotEqual(code, 0)
            self.assertIn("checkpoint.npz does not match manifest checkpoint_sha256", stderr)


class ArchiveTest(unittest.TestCase):
    def test_archive_contains_manifests_parity_summary_and_s0_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root)
            for backend in ("numpy", "torch"):
                write_run(root, f"ttt-{backend}-d5-s0", manifest(
                    backend, updates=40, updates_done=40, stop=True), PARITY, checkpoint=True)
                write_run(root, f"thr-{backend}-i6-t1-r2", manifest(backend), checkpoint=True)
            output = pathlib.Path(name) / "archive.tar.xz"
            code, _, stderr = summarizer(root, "--archive", str(output))
            self.assertEqual(code, 0, stderr)
            with tarfile.open(output) as archive:
                names = archive.getnames()
            self.assertEqual(sum(name.endswith("manifest.json") for name in names), 6)
            self.assertEqual(sum(name.endswith("parity.json") for name in names), 2)
            self.assertEqual(sum(name.endswith("checkpoint.npz") for name in names), 2)
            self.assertIn("summary.md", names)
            self.assertFalse(any("thr-" in name for name in names if name.endswith(".npz")))

    def test_archive_refusals_write_no_file(self) -> None:
        def set_all(root: pathlib.Path, field: str, value: str) -> None:
            for path in root.rglob("manifest.json"):
                data = json.loads(path.read_text(encoding="utf-8"))
                data[field] = value
                path.write_text(json.dumps(data), encoding="utf-8")

        cases = {
            "dirty": ("dirty", "yes", "expected 'no'"),
            "commit": ("commit", "unknown", "commit unknown"),
            "image": ("image", "unknown", "image unknown"),
        }
        for label, (field, value, expected) in cases.items():
            with self.subTest(label):
                with tempfile.TemporaryDirectory() as name:
                    root = pathlib.Path(name) / "runs"
                    root.mkdir()
                    matrix(root)
                    set_all(root, field, value)
                    output = pathlib.Path(name) / "archive.tar.xz"
                    code, _, stderr = summarizer(root, "--archive", str(output))
                    self.assertNotEqual(code, 0)
                    self.assertIn(expected, stderr)
                    self.assertFalse(output.exists())
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root)
            output = pathlib.Path(name) / "archive.tar.xz"
            output.write_bytes(b"old")
            code, _, stderr = summarizer(root, "--archive", str(output))
            self.assertNotEqual(code, 0)
            self.assertIn("already exists", stderr)
            self.assertEqual(output.read_bytes(), b"old")

    def test_archive_refuses_an_invalid_matrix(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = pathlib.Path(name) / "runs"
            root.mkdir()
            matrix(root, parity=False)
            output = pathlib.Path(name) / "archive.tar.xz"
            code, _, stderr = summarizer(root, "--archive", str(output))
            self.assertNotEqual(code, 0)
            self.assertIn("missing parity.json", stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
