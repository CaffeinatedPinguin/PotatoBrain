"""Tests for the deterministic OBS-002 gap-structure and resume measurement tool."""
from __future__ import annotations
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from lab import recorder, recorder_growth

REPO = Path(__file__).resolve().parents[2]


class GrowthTest(unittest.TestCase):
    def test_trace_generation_is_deterministic_and_loadable(self):
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp) / "a.jsonl", Path(tmp) / "b.jsonl"
            markers = recorder_growth.write_trace(first, 100, 0.1)
            recorder_growth.write_trace(second, 100, 0.1)
            self.assertEqual(markers, 10)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            replayed = recorder.replay(first)
            self.assertEqual((len(replayed["records"]), len(replayed["loss_markers"]),
                              len(replayed["gaps"])), (100, 10, 10))

    def test_tool_returns_size_and_time_fields_for_three_sizes(self):
        proc = subprocess.run([sys.executable, "-m", "lab.recorder_growth"],
                              cwd=REPO, capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data["run"], "obs002-growth")
        self.assertIn("python -m lab.recorder_growth", data["timing_note"])
        sizes = {1000, 10000, 100000}
        self.assertEqual(set(data["counts"]), sizes)
        self.assertEqual({row["records"] for row in data["rows"]}, sizes)
        self.assertEqual(len(data["rows"]), len(sizes) * len(data["gap_fractions"]))
        for row in data["rows"]:
            for key in ("gap_markers", "missing_total", "missing_ranges", "replay_gaps",
                        "loss_markers", "eid_entries", "bytes"):
                self.assertIsInstance(row[key], int, key)
                self.assertGreaterEqual(row[key], 0, key)
            for key in ("resume_us", "replay_us"):
                self.assertGreater(row[key], 0.0, key)
            markers = row["gap_markers"]
            self.assertEqual((row["missing_ranges"], row["replay_gaps"], row["loss_markers"]),
                             (markers, markers, markers))
            self.assertEqual(row["missing_total"], markers)
            if row["gap_fraction"] == 0.0:
                self.assertEqual(markers, 0)
            else:
                self.assertGreater(markers, 0)
            self.assertLessEqual(row["eid_entries"], 4096)
        for count in sizes:
            by_fraction = {row["gap_fraction"]: row for row in data["rows"]
                           if row["records"] == count}
            self.assertLess(by_fraction[0.0]["gap_markers"], by_fraction[0.1]["gap_markers"])
            self.assertLess(by_fraction[0.1]["gap_markers"], by_fraction[0.5]["gap_markers"])
        print("obs002-growth", json.dumps({"rows": data["rows"]},
                                           sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    unittest.main()
