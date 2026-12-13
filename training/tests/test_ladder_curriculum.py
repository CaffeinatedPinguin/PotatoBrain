"""Curriculum schedule, rejection guards and saved weights of the ladder CLI (runtime skips torch)."""

import contextlib, io, json, tempfile, unittest
from pathlib import Path
from unittest import mock

import numpy as np

from training import ladder_data, ladder_run

try:
    import torch
    from lab.mem import MemoryTask
    from training.ladder_model import LadderNet

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


def _args(out: Path, curriculum: str | None = None, seed: int = 3) -> list[str]:
    args = ["--arch", "gru", "--pairs", "2", "--delay", "1", "--seed", str(seed),
            "--updates", "4", "--batch", "4", "--eval-every", "1", "--val-episodes", "8"]
    if curriculum is not None:
        args += ["--curriculum", curriculum]
    return [*args, "--out", str(out)]


def _run(out: Path, curriculum: str | None = None, seed: int = 3) -> dict:
    """Run a tiny target-2-pairs job and return its manifest."""
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr):
        code = ladder_run.main(_args(out, curriculum, seed))
    if code != 0:
        raise AssertionError(
            f"tiny run failed for curriculum {curriculum!r}: {stderr.getvalue().strip()}")
    return json.loads((out / "manifest.json").read_text(encoding="utf-8"))


def _fail_manifest_commit():
    """Patch ``Path.replace`` to fail when the temporary manifest is committed."""
    original = Path.replace

    def replace(path, target):
        if path.name == ".manifest.json":
            raise OSError("manifest commit failed")
        return original(path, target)

    return mock.patch.object(Path, "replace", replace)


class ScheduleTest(unittest.TestCase):
    def test_split_is_equal_and_the_remainder_goes_to_the_last_stage(self) -> None:
        for updates, stages, expected in (
                (10, [4, 8, 16, 32], [(4, 2), (8, 2), (16, 2), (32, 4)]),
                (9, [4, 8], [(4, 4), (8, 5)]),
                (3, [1, 2, 3], [(1, 1), (2, 1), (3, 1)])):
            with self.subTest(updates=updates):
                plan = ladder_run._schedule(stages, updates)
                self.assertEqual(plan, expected)
                self.assertEqual(sum(count for _, count in plan), updates)
                self.assertTrue(all(count >= 1 for _, count in plan))

    def test_a_stage_without_updates_is_refused(self) -> None:
        for updates, stages in ((2, [1, 2, 3]), (1, [1, 2]), (0, [1])):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                ladder_run._schedule(stages, updates)


class CurriculumGuardTest(unittest.TestCase):
    def test_bad_curricula_are_refused_without_writing(self) -> None:
        for curriculum, updates in (("4,16", 10), ("8,4", 10), ("4,x,8", 10), ("0,8", 10),
                                    ("4,8,8", 10), ("nonsense", 10), ("1,4,8", 2)):
            with self.subTest(curriculum=curriculum), tempfile.TemporaryDirectory() as name:
                out, stderr = Path(name) / "run", io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = ladder_run.main([
                        "--arch", "gru", "--pairs", "8", "--delay", "3",
                        "--updates", str(updates), "--curriculum", curriculum,
                        "--out", str(out)])
                self.assertEqual(code, 2)
                self.assertFalse(out.exists())
                self.assertNotIn("Traceback", stderr.getvalue())


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class CurriculumRunTest(unittest.TestCase):
    def test_single_stage_is_the_same_run_as_no_curriculum(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            plain, staged = _run(Path(name) / "plain"), _run(Path(name) / "staged", "2")
        self.assertIsNone(plain["config"]["curriculum"])
        self.assertEqual(staged["config"]["curriculum"], [2])
        for key in ("curve", "final", "first_update_at_0_8", "weights_sha256"):
            self.assertEqual(plain[key], staged[key], key)
        self.assertTrue(all(point["train_pairs"] == 2 for point in staged["curve"]))

    def test_curve_points_record_training_and_evaluation_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            manifest = _run(Path(name) / "run", "1,2")
        self.assertEqual(manifest["config"]["curriculum"], [1, 2])
        self.assertEqual(manifest["curriculum_plan"], [[1, 2], [2, 2]])
        self.assertEqual([point["update"] for point in manifest["curve"]], [0, 1, 2, 3, 4])
        # Update 0 precedes training, so it sits in the first stage; evaluation is always on 2.
        self.assertEqual([point["train_pairs"] for point in manifest["curve"]],
                         [1, 1, 1, 2, 2])
        self.assertEqual([point["eval_pairs"] for point in manifest["curve"]], [2] * 5)
        self.assertEqual([point["stage_pairs"] for point in manifest["curve"]],
                         [1, 1, 1, 2, 2])

    def test_evaluation_batches_come_from_the_target_task(self) -> None:
        calls, original = [], ladder_data.batch

        def record(task, split, start, count):
            calls.append((split, task.pairs, start))
            return original(task, split, start, count)

        with tempfile.TemporaryDirectory() as name, \
                mock.patch.object(ladder_data, "batch", side_effect=record):
            _run(Path(name) / "run", "1,2")
        self.assertEqual([(pairs, start) for split, pairs, start in calls if split == "val"],
                         [(2, 0)])
        self.assertEqual([pairs for split, pairs, _ in calls if split == "train"],
                         [1, 1, 2, 2])
        self.assertEqual([start for split, _, start in calls if split == "train"],
                         [30_000_000 + index * 4 for index in range(4)])

    def test_final_manifest_accuracy_matches_the_saved_weights(self) -> None:
        # A consistency check of the saved pair, not a target-vs-stage test: the last
        # curriculum stage always equals --pairs, so the two are the same task. The run
        # evaluating on the target is proven by test_evaluation_batches_come_from_the_target_task.
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            manifest = _run(out, "1,2")
            saved = np.load(out / "weights.npz")
            weights = {name: saved[name] for name in saved.files}
            saved.close()
        net = LadderNet("gru")
        self.assertEqual(sorted(weights), sorted(net.state_dict()))
        net.load_state_dict({name: torch.from_numpy(array) for name, array in weights.items()})
        config = manifest["config"]
        task = MemoryTask(pairs=config["pairs"], delay=config["delay"],
                          overwrites=config["overwrites"])
        x, query, target = ladder_data.batch(task, "val", 0, config["val_episodes"])
        net.eval()
        with torch.no_grad():
            logits = net(torch.from_numpy(x), torch.from_numpy(query))
        accuracy = float((logits.argmax(dim=1) == torch.from_numpy(target)).float().mean())
        self.assertAlmostEqual(accuracy, manifest["final"]["accuracy"], places=6)
        self.assertEqual(manifest["weights_sha256"], ladder_run._weights_sha256(weights))

    def test_a_failed_replacement_restores_the_previous_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            _run(out)
            before = {path.name: path.read_bytes() for path in out.iterdir()}
            with _fail_manifest_commit(), contextlib.redirect_stderr(io.StringIO()):
                # A different seed would overwrite the weights if the backup were not restored.
                self.assertEqual(ladder_run.main(_args(out, seed=7)), 1)
            after = {path.name: path.read_bytes() for path in out.iterdir()}
            self.assertEqual(after, before)
            self.assertEqual(json.loads(before["manifest.json"])["config"]["seed"], 3)

    def test_a_failed_first_write_leaves_an_empty_directory(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            with _fail_manifest_commit(), contextlib.redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(ladder_run.main(_args(out)), 1)
            self.assertTrue(out.exists())
            self.assertEqual(list(out.iterdir()), [])
            self.assertNotIn("Traceback", stderr.getvalue())

    def test_a_second_successful_run_replaces_both_files(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            _run(out)
            first = {path.name: path.read_bytes() for path in out.iterdir()}
            _run(out, seed=7)
            second = {path.name: path.read_bytes() for path in out.iterdir()}
        self.assertEqual(sorted(second), ["manifest.json", "weights.npz"])
        self.assertEqual(json.loads(second["manifest.json"])["config"]["seed"], 7)
        self.assertNotEqual(second["weights.npz"], first["weights.npz"])

    def test_a_backup_cleanup_error_does_not_fail_a_committed_write(self) -> None:
        original = Path.unlink

        def locked_backup(path, *args, **kwargs):
            if path.name.endswith(".bak"):
                raise OSError("backup is locked")
            return original(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            _run(out)
            with mock.patch.object(Path, "unlink", locked_backup):
                self.assertEqual(ladder_run.main(_args(out, seed=7)), 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["config"]["seed"], 7)


if __name__ == "__main__":
    unittest.main()
