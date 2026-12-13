"""Ladder batches, slot-memory behaviour and the CLI guard (torch tests skip in runtime)."""

import contextlib, io, json, tempfile, unittest
from pathlib import Path

import numpy as np

from lab.mem import MemoryTask
from training import ladder_data, ladder_run

try:
    import torch
    from training.ladder_model import LadderNet

    HAVE_TORCH = True
except ImportError:  # runtime image: torch is training-only
    HAVE_TORCH = False


def _bounded_reference(observations, slots: int) -> np.ndarray:
    """Straight-loop reference for bounded slots: reads first, then writes, LRU eviction."""
    memory: dict[int, tuple[int, ...]] = {}  # least recently written key first
    reads = []
    for observation in observations:
        key = int(np.argmax(observation[:32]))
        reads.append(np.asarray(memory.get(key, np.zeros(4)), dtype=np.float32))
        if observation[-2] == 1:
            memory.pop(key, None)  # an overwrite counts as the newest write
            memory[key] = tuple(int(bit) for bit in observation[32:36])
            if len(memory) > slots:
                del memory[next(iter(memory))]
    return np.stack(reads)


class BatchTest(unittest.TestCase):
    def test_shapes_right_padding_and_metadata(self) -> None:
        task = MemoryTask(pairs=2, delay=1)
        x, query, target = ladder_data.batch(task, "train", 0, 8)
        self.assertEqual((x.dtype, x.shape[1:]), (np.float32, (8, 38)))
        self.assertEqual(x.shape[0], max(task.episode("train", i).length for i in range(8)))
        for index in range(8):
            episode = task.episode("train", index)
            self.assertEqual(int(query[index]), episode.length - 1)
            self.assertEqual(int(target[index]), episode.answer)
            np.testing.assert_array_equal(
                x[: episode.length, index], np.asarray(episode.observations(), dtype=np.float32))
            self.assertEqual(float(np.abs(x[episode.length:, index]).sum()), 0.0)

    def test_test_split_is_always_refused(self) -> None:
        task = MemoryTask(pairs=1, delay=0)
        for split in ("test", "bogus"):
            with self.subTest(split=split), self.assertRaises(ValueError):
                ladder_data.batch(task, split, 0, 1)


class CliGuardTest(unittest.TestCase):
    def test_test_split_is_refused_without_writing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            out, stderr = Path(name) / "run", io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = ladder_run.main([
                    "--arch", "gru", "--pairs", "1", "--delay", "0", "--split", "test",
                    "--out", str(out)])
            self.assertNotEqual(code, 0)
            self.assertFalse(out.exists())
            self.assertNotIn("Traceback", stderr.getvalue())

    def test_bad_slots_are_refused_without_writing(self) -> None:
        cases = (("slots-bounded", "0"), ("slots-bounded", "33"), ("slots-rule", "16"),
                 ("gru", "64"), ("slots-rule", "64"), ("slots-gate", "64"))
        for arch, slots in cases:
            with self.subTest(arch=arch, slots=slots), tempfile.TemporaryDirectory() as name:
                out, stderr = Path(name) / "run", io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    code = ladder_run.main([
                        "--arch", arch, "--pairs", "4", "--delay", "0", "--slots", slots,
                        "--updates", "1", "--out", str(out)])
                self.assertEqual(code, 2)
                self.assertFalse(out.exists())
                self.assertNotIn("Traceback", stderr.getvalue())


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class SlotModelTest(unittest.TestCase):
    def test_padding_does_not_change_query_logits(self) -> None:
        task = MemoryTask(pairs=2, delay=1)
        x, query, _ = ladder_data.batch(task, "val", 0, 6)
        for arch in ("gru", "slots-rule", "slots-gate", "slots-bounded"):
            with self.subTest(arch=arch):
                net = LadderNet(arch).copy_seed_weights(0).eval()
                with torch.no_grad():
                    batched = net(torch.from_numpy(x), torch.from_numpy(query))
                    for index in range(6):
                        length = task.episode("val", index).length
                        single = net(torch.from_numpy(x[:length, index:index + 1]),
                                     torch.from_numpy(np.asarray([length - 1], dtype=np.int64)))
                        np.testing.assert_allclose(
                            batched[index].numpy(), single[0].numpy(), atol=1e-4)

    def test_slots_rule_matches_full_store_with_overwrites(self) -> None:
        from lab.mem_agents import FullStore

        task = MemoryTask(pairs=4, delay=2, overwrites=3)
        x, query, _ = ladder_data.batch(task, "val", 0, 20)
        with torch.no_grad():
            reads = LadderNet("slots-rule").copy_seed_weights(0).memory_reads(
                torch.from_numpy(x))
        for index in range(20):
            episode, agent, answer = task.episode("val", index), FullStore(), 0
            for tick in range(episode.length):
                answer = agent.act(episode.observation(tick))
            self.assertEqual(answer, episode.answer)
            read = reads[int(query[index]), index].numpy()
            self.assertEqual(int(np.argmax(read)), episode.answer, f"episode {index}")

    def test_distractor_does_not_write_in_slots_rule(self) -> None:
        x = np.zeros((3, 1, 38), dtype=np.float32)
        x[0, 0, 5] = x[0, 0, 33] = x[0, 0, 36] = 1  # pair: key 5, value 1
        x[1, 0, 5] = x[1, 0, 34] = 1  # distractor: key 5, value 2, is_pair=0
        x[2, 0, 5] = x[2, 0, 37] = 1  # query: key 5
        with torch.no_grad():
            reads = LadderNet("slots-rule").copy_seed_weights(0).memory_reads(
                torch.from_numpy(x))
        self.assertEqual(int(np.argmax(reads[2, 0].numpy())), 1)

    def test_bounded_reads_match_the_reference_loop(self) -> None:
        task = MemoryTask(pairs=20, delay=2, overwrites=6)
        x, query, _ = ladder_data.batch(task, "val", 0, 40)
        reads = LadderNet("slots-bounded", slots=16).memory_reads(torch.from_numpy(x))
        for index in range(40):
            episode = task.episode("val", index)
            expected = _bounded_reference(episode.observations(), 16)
            np.testing.assert_array_equal(
                reads[: episode.length, index].numpy(), expected, f"episode {index}")

    def test_bounded_matches_slots_rule_at_32_slots(self) -> None:
        task = MemoryTask(pairs=32, delay=3, overwrites=8)
        x, _, _ = ladder_data.batch(task, "val", 0, 16)
        x_tensor = torch.from_numpy(x)
        with torch.no_grad():
            bounded = LadderNet("slots-bounded", slots=32).memory_reads(x_tensor)
            rule = LadderNet("slots-rule").copy_seed_weights(0).memory_reads(x_tensor)
        np.testing.assert_array_equal(bounded.numpy(), rule.numpy())

    def test_distractor_does_not_write_in_bounded_slots(self) -> None:
        x = np.zeros((3, 1, 38), dtype=np.float32)
        x[0, 0, 5] = x[0, 0, 33] = x[0, 0, 36] = 1  # pair: key 5, value 1
        x[1, 0, 5] = x[1, 0, 34] = 1  # distractor: key 5, value 2, is_pair=0
        x[2, 0, 5] = x[2, 0, 37] = 1  # query: key 5
        with torch.no_grad():
            reads = LadderNet("slots-bounded", slots=1).memory_reads(torch.from_numpy(x))
        self.assertEqual(int(np.argmax(reads[2, 0].numpy())), 1)

    def test_evicted_key_reads_zeros(self) -> None:
        x = np.zeros((4, 1, 38), dtype=np.float32)
        x[0, 0, 5] = x[0, 0, 33] = x[0, 0, 36] = 1  # pair: key 5, value 1
        x[1, 0, 6] = x[1, 0, 34] = x[1, 0, 36] = 1  # pair: key 6, value 2 evicts key 5
        x[2, 0, 5] = x[2, 0, 37] = 1  # query: key 5 is gone
        x[3, 0, 6] = x[3, 0, 37] = 1  # query: key 6 is still there
        with torch.no_grad():
            reads = LadderNet("slots-bounded", slots=1).memory_reads(torch.from_numpy(x))
        self.assertEqual(float(np.abs(reads[2, 0].numpy()).sum()), 0.0)
        self.assertEqual(int(np.argmax(reads[3, 0].numpy())), 2)

    def test_bounded_manifest_counts_slots_hit_rate_and_control(self) -> None:
        args = ["--arch", "slots-bounded", "--pairs", "20", "--delay", "2",
                "--overwrites", "3", "--seed", "1", "--updates", "2", "--batch", "4",
                "--eval-every", "1", "--val-episodes", "16"]
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            self.assertEqual(ladder_run.main([*args, "--out", str(out)]), 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["config"]["slots"], 16)
        self.assertEqual(manifest["state_bytes"], 4 * 64 + 16 * (4 * 4 + 8 + 8))
        task = MemoryTask(pairs=20, delay=2, overwrites=3)
        hits = []
        for index in range(16):
            episode = task.episode("val", index)
            read = _bounded_reference(episode.observations(), 16)[episode.length - 1]
            hits.append(float(np.abs(read).sum() > 0))
        self.assertAlmostEqual(manifest["memory_hit_rate"], np.mean(hits), places=6)
        from lab.mem_agents import SlotMemory
        from lab.mem_eval import evaluate
        control = manifest["controls"]["slot_store"]
        # The store finds every present key, so its accuracy is at least the hit rate.
        self.assertGreaterEqual(control, manifest["memory_hit_rate"])
        self.assertEqual(control, evaluate(task, SlotMemory(16), "val", 16))
        zeros = torch.zeros(1, 1, 38)
        self.assertIsNone(ladder_run._memory_hit_rate(
            LadderNet("slots-rule"), zeros, torch.zeros(1, dtype=torch.long)))

    def test_bounded_hit_rate_frequency_and_slot_store_control(self) -> None:
        args = ["--arch", "slots-bounded", "--pairs", "32", "--delay", "5",
                "--overwrites", "0", "--slots", "16", "--seed", "0",
                "--updates", "1", "--batch", "2", "--eval-every", "1",
                "--val-episodes", "1000"]
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            self.assertEqual(ladder_run.main([*args, "--out", str(out)]), 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        task = MemoryTask(pairs=32, delay=5)
        hits, store_hits = [], []
        for index in range(1000):
            episode = task.episode("val", index)
            read = _bounded_reference(episode.observations(), 16)[episode.length - 1]
            hit = float(np.abs(read).sum() > 0)
            hits.append(hit)
            # On a hit the store answers; on a miss it returns 0 and is right only for value 0.
            store_hits.append(1.0 if hit else float(episode.answer == 0))
        # 16 of 32 keys survive; these 1000 val episodes give the archived frequency 0.527.
        self.assertAlmostEqual(manifest["memory_hit_rate"], 0.527, places=6)
        self.assertAlmostEqual(manifest["memory_hit_rate"], float(np.mean(hits)), places=6)
        self.assertAlmostEqual(manifest["memory_hit_rate"], 16 / 32, delta=0.05)
        control = manifest["controls"]["slot_store"]
        self.assertAlmostEqual(control, float(np.mean(store_hits)), places=6)
        self.assertAlmostEqual(control, 0.656, places=6)

    def test_fixed_table_runs_record_slots_as_null(self) -> None:
        args = ["--arch", "slots-gate", "--pairs", "1", "--delay", "0", "--updates", "1",
                "--batch", "2", "--eval-every", "1", "--val-episodes", "2"]
        with tempfile.TemporaryDirectory() as name:
            out = Path(name) / "run"
            self.assertEqual(ladder_run.main([*args, "--out", str(out)]), 0)
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
        self.assertIsNone(manifest["config"]["slots"])
        self.assertEqual(manifest["state_bytes"], 4 * 64 + 32 * 4 * 4)
        self.assertIsNone(manifest["memory_hit_rate"])

    def test_tiny_run_is_deterministic(self) -> None:
        args = ["--arch", "slots-rule", "--pairs", "1", "--delay", "0", "--seed", "2",
                "--updates", "2", "--batch", "4", "--eval-every", "1", "--val-episodes", "4"]
        with tempfile.TemporaryDirectory() as name:
            runs = []
            for label in ("a", "b"):
                out = Path(name) / label
                self.assertEqual(ladder_run.main([*args, "--out", str(out)]), 0)
                runs.append(json.loads((out / "manifest.json").read_text(encoding="utf-8")))
            for key in ("final", "curve", "config"):
                self.assertEqual(runs[0][key], runs[1][key])


if __name__ == "__main__":
    unittest.main()
