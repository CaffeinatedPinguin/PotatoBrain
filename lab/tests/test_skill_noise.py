"""W2 noise screening: one shared stream for every variant and seed, zero false changes at e=0."""

import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_noise
from lab.skill import world
from lab.skill_noise import AGENTS, WindowAgent, stream


class NoiseScreeningTest(unittest.TestCase):
    def test_every_variant_and_seed_gets_the_same_stream_and_zero_noise_has_no_false_changes(self):
        seen = []
        original = skill_noise.run_stream

        def spy(agent, observations, checkpoints=(), on_checkpoint=None):
            seen.append((type(agent).__name__, tuple(observations)))
            return original(agent, observations, checkpoints, on_checkpoint)

        skill_noise.run_stream = spy
        try:
            report = skill_noise.evaluate("val", 1, seeds=(0, 1), noises=(0.0,), phase=8, pairs=2,
                                          chunks=(4,), tasks=1, depth=2)
        finally:
            skill_noise.run_stream = original
        self.assertEqual(len(seen), 2 * 2 * len(AGENTS))
        for start in range(0, len(seen), 2 * len(AGENTS)):  # steady, then change
            streams = [observed for _, observed in seen[start:start + 2 * len(AGENTS)]]
            self.assertTrue(all(value == streams[0] for value in streams))
        steady = [row for row in report["summary"] if row["scenario"] == "steady"]
        self.assertTrue(steady)
        for row in steady:
            self.assertEqual(row["false_changes_max"], 0, row["agent"])
            self.assertEqual(row["contexts_max"], 1, row["agent"])
            self.assertEqual(row["prediction_median"], 1.0, row["agent"])

    def test_noise_produces_change_detections(self):
        detected = {"window": 0, "context": 0}
        for index in range(10):
            observations = stream("val", index, 0.5, False, phase=64, pairs=4)
            for name in detected:
                agent = skill_noise._model(name, 0, world("val", index))
                skill_noise.run_stream(agent, observations)
                detected[name] += skill_noise.false_changes(agent)
        self.assertGreater(detected["window"], 0)
        self.assertGreater(detected["context"], 0)

    def test_full_noise_leaves_every_item_unchanged(self):
        observations = stream("val", 0, 1.0, True, phase=8, pairs=2)
        self.assertTrue(all(result == item for item, _, result in observations))
        with self.assertRaises(ValueError):
            skill_noise.evaluate("test", 1, seeds=(0,), noises=(0.0,), phase=4, pairs=1,
                                 chunks=(2,), tasks=0, depth=2)

    def test_window_resets_after_three_equal_new_results(self):
        agent, item = WindowAgent(0), (0,) * 8
        first, second = (1,) + (0,) * 7, (0, 1) + (0,) * 6
        for result in (first,) * 3:
            agent.observe(item, 0, result)
        self.assertEqual(agent.changes, 0)
        for result in (second,) * 3:
            agent.observe(item, 0, result)
        self.assertEqual(agent.changes, 1)
        self.assertEqual(agent.predict(item, 0), second)

    def test_cli_writes_a_report_outside_the_repo(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "w2.json"
            code = skill_noise.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                                     "--noises", "0", "--phase", "4", "--pairs", "1", "--chunks",
                                     "2", "--tasks", "0", "--depth", "2", "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["split"], "val")
            self.assertTrue(report["summary"])


if __name__ == "__main__":
    unittest.main()
