"""LOOP1 S1 calibration tests: controls, ceiling, toggles, shortcuts and refusal."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lab import loop1_s1
from lab.loop1_contract import (COUNTER_KEYS, Evaluator, Runner, canonical)
from lab.loop1_world import (Body, World, body_seed, evaluator_seed, normalize_flags)


def _run(arm, index=0, seed=0, ticks=12, flags=None, split="val", needs_off=False):
    row = loop1_s1._run_life(split, index, seed, arm, ticks, normalize_flags(flags),
                             needs_off=needs_off)
    return row


class Loop1S1ControlsTest(unittest.TestCase):
    def test_arms_are_deterministic_and_snapshot_roundtrip(self):
        flags = normalize_flags(None)
        for arm in loop1_s1.ARMS:
            first = _run(arm, index=0, seed=3, ticks=12, flags=flags)
            second = _run(arm, index=0, seed=3, ticks=12, flags=flags)
            self.assertEqual(first["actions_sha256"], second["actions_sha256"], arm)
            self.assertEqual(first["score"], second["score"], arm)
            self.assertEqual(set(first["counters"]), set(COUNTER_KEYS), arm)
            self.assertEqual(first["counters"]["own_exp"], first["steps"], arm)
            self.assertEqual(first["counters"]["delivered_exp"], first["steps"], arm)
            self.assertEqual(first["counters"]["decisions"], first["steps"], arm)
            world = World("val", 0, flags)
            body = Body(world.start, body_seed("val", 0))
            runner = Runner(world, body, loop1_s1.make_s1_brain(arm, 4),
                            Evaluator(evaluator_seed("val", 0)))
            runner.run(5)
            snap = json.loads(canonical(runner.brain.snapshot()).decode("utf-8"))
            clone = loop1_s1.make_s1_brain(arm, 0)
            clone.restore(snap)
            self.assertEqual(json.loads(canonical(clone.snapshot()).decode("utf-8")),
                             snap, arm)

    def test_planner_builds_map_explores_and_consumes(self):
        flags = {"exploration": False, "availability_change": False,
                 "midlife_change": False, "delayed_consequence": False}
        row = _run("planner", index=0, seed=0, ticks=30, flags=flags)
        self.assertGreater(row["evaluator"]["moves"], 0)
        self.assertGreater(row["evaluator"]["consumes_A"] + row["evaluator"]["consumes_B"], 0)
        self.assertGreater(row["state_bytes"], row["brain_bytes"])
        # planner map memory is non-trivial
        self.assertGreater(row["brain_bytes"], 100)

    def test_wall_follower_and_q_learning_use_observation(self):
        flags = {"exploration": False, "availability_change": False,
                 "midlife_change": False}
        wall = _run("wall_follower", index=0, seed=0, ticks=24, flags=flags)
        self.assertGreater(wall["evaluator"]["moves"], 0)
        q_row = _run("q_learning", index=0, seed=0, ticks=24, flags=flags)
        self.assertEqual(q_row["counters"]["updates"], q_row["steps"])
        self.assertEqual(q_row["counters"]["predictions"], q_row["steps"])
        self.assertEqual(q_row["counters"]["replays"], 0)

    def test_cyclic_is_fixed_sequence_and_camper_dies_with_two_needs(self):
        row = _run("cyclic", index=0, seed=0, ticks=12)
        self.assertEqual(row["steps"], 12)
        self.assertEqual(row["evaluator"]["moves"] + row["evaluator"]["stays"]
                         + row["evaluator"]["blocked"] + row["evaluator"]["consumes_A"]
                         + row["evaluator"]["consumes_B"] + row["evaluator"]["no_resource"],
                         12)
        flags = {"exploration": False, "availability_change": False,
                 "midlife_change": False, "delayed_consequence": False}
        two = _run("camper", index=0, seed=0, ticks=70,
                   flags={**flags, "two_needs": True})
        one = _run("camper", index=0, seed=0, ticks=70,
                   flags={**flags, "two_needs": False})
        self.assertTrue(two["done"])
        self.assertLess(two["score"], 0.9)
        self.assertEqual(one["score"], 1.0)

    def test_needs_off_control_changes_survival(self):
        flags = normalize_flags(None)
        normal = _run("reactive", index=0, seed=0, ticks=60, flags=flags)
        no_needs = _run("reactive", index=0, seed=0, ticks=60, flags=flags, needs_off=True)
        self.assertLess(normal["score"], 1.0)
        self.assertEqual(no_needs["score"], 1.0)
        world = loop1_s1.NoNeedsWorld("val", 0, flags)
        body = Body(world.start, body_seed("val", 0))
        body.needs = [1, 1]
        obs, done = world.step(body, 4)
        self.assertFalse(done)
        self.assertTrue(body.alive)
        self.assertEqual(obs.own_needs, (40, 40))

    def test_ceiling_is_marked_and_stronger_than_random(self):
        result = loop1_s1.evaluate("val", worlds=1, seeds=(0,), ticks=48,
                                   include_toggles=False, include_shortcuts=False,
                                   check_determinism=False)
        rows = {(row["world"], row["seed"], row["arm"]): row for row in result["rows"]}
        self.assertTrue(rows[(0, 0, "ceiling")]["privileged"])
        self.assertFalse(rows[(0, 0, "random")]["privileged"])
        self.assertIn(result["criterion"]["strongest_simple_arm"],
                      loop1_s1.CONTROL_ARMS)
        self.assertGreaterEqual(rows[(0, 0, "ceiling")]["score"],
                                rows[(0, 0, "random")]["score"])
        self.assertGreater(rows[(0, 0, "ceiling")]["score"], 0.5)


class Loop1S1CalibrationTest(unittest.TestCase):
    def test_schedule_layout_toggles_and_shortcuts_are_measured(self):
        result = loop1_s1.evaluate("val", worlds=2, seeds=(0, 1), ticks=8,
                                   check_determinism=False)
        self.assertEqual(result["split"], "val")
        self.assertEqual(set(result["toggles"]), set(loop1_s1.FLAG_NAMES))
        self.assertEqual(result["determinism"]["rows"], len(result["rows"]))
        self.assertEqual(len(result["summary"]), len(result["rows"]) // 4)
        for arm in loop1_s1.CONTROL_ARMS:
            self.assertIn(arm, [item["arm"] for item in result["summary"]])
        shortcuts = result["shortcuts"]
        self.assertIn("b_schedule", shortcuts)
        self.assertEqual(shortcuts["b_schedule"]["period"], 20)
        self.assertFalse(shortcuts["c_layouts"]["val_matches_train"])
        self.assertGreater(shortcuts["c_layouts"]["unique_val_layouts"], 1)
        self.assertIn("e_needs_off", shortcuts)
        for arm in result["arms"]:
            self.assertIn(arm, shortcuts["e_needs_off"]["action_differ_share"])
        # one-factor toggle changes only its flag
        for flag, data in result["toggles"].items():
            self.assertFalse(data["flags"][flag])
            for other in loop1_s1.FLAG_NAMES:
                if other != flag:
                    self.assertTrue(data["flags"][other])
        report = loop1_s1.render_report(result)
        self.assertIn("| world | seed |", report)
        self.assertIn("criterion:", report)
        self.assertNotIn("pending", report.lower())

    def test_calibration_only_train_and_cli_refusal(self):
        with self.assertRaises(ValueError):
            loop1_s1.calibrate("val", worlds=1, seeds=(0,), candidates=(4,))
        with self.assertRaises(ValueError):
            loop1_s1.calibrate("test", worlds=1, seeds=(0,), candidates=(4,))
        with self.assertRaises(ValueError):
            loop1_s1.evaluate("test", worlds=1, seeds=(0,), ticks=4)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            code = loop1_s1.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                                  "--ticks", "4", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
            wrong = Path(tmp) / "wrong.json"
            code = loop1_s1.main(["--split", "val", "--calibrate", "--worlds", "1",
                                  "--seeds", "0", "--candidates", "4", "--out", str(wrong)])
            self.assertEqual(code, 2)
            self.assertFalse(wrong.exists())
            cal = loop1_s1.calibrate("train", worlds=1, seeds=(0,), candidates=(4, 6))
            self.assertIn(cal["chosen_ticks"], (4, 6))
            self.assertEqual(cal["mode"], "calibration")
            cal_report = loop1_s1.render_calibration(cal)
            self.assertIn("chosen_ticks:", cal_report)
            self.assertNotIn("pending", cal_report.lower())
            out = Path(tmp) / "val.json"
            code = loop1_s1.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                                  "--ticks", "4", "--no-toggles", "--no-shortcuts",
                                  "--no-determinism", "--out", str(out)])
            self.assertEqual(code, 0)
            payload = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(payload["split"], "val")
            self.assertIn("criterion", payload)
            rendered = Path(tmp) / "render.md"
            code = loop1_s1.main(["--split", "val", "--render", "--render-in", str(out),
                                  "--out", str(rendered)])
            self.assertEqual(code, 0)
            self.assertIn("criterion:", rendered.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
