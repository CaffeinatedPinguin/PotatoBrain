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


@unittest.skipUnless(HAVE_TORCH, "torch is installed only in the training image")
class SlotModelTest(unittest.TestCase):
    def test_padding_does_not_change_query_logits(self) -> None:
        task = MemoryTask(pairs=2, delay=1)
        x, query, _ = ladder_data.batch(task, "val", 0, 6)
        for arch in ("gru", "slots-rule", "slots-gate"):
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
