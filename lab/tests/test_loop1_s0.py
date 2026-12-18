"""LOOP1 S0 integrity harness tests: contract, leakage, toggles, RNG, save/restore and refusal."""
from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from lab import loop1_s0
from lab.loop1_contract import (Brain, Evaluator, OBSERVATION_KEYS, RandomBrain, ReactiveBrain,
                                Runner, StateError, canonical, component_hashes, load_state,
                                make_brain, save_state, sha256_json, swap_brain)
from lab.loop1_world import (ALLOWED_STARTS, CONSUME, INITIAL_NEEDS, NEED_MAX, PHASE_LENGTH,
                             RADIUS, RES_A, RES_B, STAY, UNKNOWN, WORLD_SPEC_VERSION, Body,
                             Observation, World, allowed_starts, body_seed, evaluator_seed,
                             rng_state, world_seed)


def make_runner(index=0, seed=0, kind="random", flags=None, split="val"):
    world = World(split, index, flags)
    body = Body(world.start, body_seed(split, index))
    return Runner(world, body, make_brain(kind, seed),
                  Evaluator(evaluator_seed(split, index)))


class Loop1ObservationTest(unittest.TestCase):
    def test_observation_whitelist_and_schema(self):
        world = World("val", 0)
        body = Body(world.start, body_seed("val", 0))
        obs = world.observe(body)
        self.assertIsInstance(obs, Observation)
        self.assertEqual(tuple(field.name for field in dataclasses.fields(Observation)),
                         OBSERVATION_KEYS)
        self.assertEqual(tuple(obs.as_dict()), OBSERVATION_KEYS)
        self.assertEqual(set(obs.as_dict()), {"version", "sensor_patch", "own_needs",
                                              "last_outcome", "done"})
        for name in ("seed", "split", "index", "position", "walls", "map", "schedule",
                     "phase", "label", "reward", "oracle", "world", "body"):
            self.assertNotIn(name, obs.as_dict())
            self.assertFalse(hasattr(obs, name))
        self.assertEqual(obs.version, 1)
        self.assertEqual(len(obs.sensor_patch), (2 * RADIUS + 1) ** 2)
        self.assertTrue(set(obs.sensor_patch) <= {0, 1, 2, 3, 4})
        self.assertEqual(obs.own_needs, tuple(INITIAL_NEEDS))
        self.assertIsInstance(obs.last_outcome, str)
        self.assertIs(obs.done, False)

    def test_hidden_truth_outside_patch_does_not_change_observations_or_decisions(self):
        first = World("val", 0)
        body_a = Body(first.start, body_seed("val", 0))
        snap = first.snapshot()
        start, radius = first.start, first.radius
        hidden = [cell for cell in
                  ((r, c) for r in range(1, first.size - 1)
                   for c in range(1, first.size - 1))
                  if max(abs(cell[0] - start[0]), abs(cell[1] - start[1])) > radius]
        if hidden:
            snap["walls"].append(list(hidden[0]))
        snap["stocks"] = [0, 0]
        snap["schedule_offsets"] = [7, 13]
        second = World.from_snapshot(snap)
        body_b = Body(second.start, body_seed("val", 0))
        self.assertNotEqual(first.snapshot(), second.snapshot())
        for _ in range(5):
            obs_a, obs_b = first.observe(body_a), second.observe(body_b)
            self.assertEqual(obs_a, obs_b)
            action_a = ReactiveBrain(3).act(obs_a)
            action_b = ReactiveBrain(3).act(obs_b)
            self.assertEqual(action_a, action_b)
            first.step(body_a, action_a)
            second.step(body_b, action_b)

    def test_brain_receives_only_whitelisted_observations(self):
        seen = []

        class Spy(Brain):
            kind = "spy"

            def act(self, observation):
                self._decide()
                seen.append(("act", type(observation), tuple(observation.as_dict())))
                return STAY

            def observe(self, observation, action, next_observation, outcome, done):
                self._experience()
                seen.append(("observe", type(observation), type(next_observation)))

        world = World("val", 0)
        body = Body(world.start, body_seed("val", 0))
        spy = Spy(0)
        runner = Runner(world, body, spy)
        runner.run(3)
        self.assertTrue(seen)
        for entry in seen:
            self.assertEqual(entry[1], Observation)
            if entry[0] == "act":
                self.assertEqual(entry[2], OBSERVATION_KEYS)
            else:
                self.assertEqual(entry[2], Observation)
        self.assertFalse(hasattr(spy, "world"))
        self.assertEqual(spy.counters["decisions"], 3)
        self.assertEqual(spy.counters["own_exp"], 3)


class Loop1TogglesTest(unittest.TestCase):
    def test_partial_view_and_exploration_place_resources_independently(self):
        full = World("val", 0, {"partial_view": True})
        visible = World("val", 0, {"partial_view": False})
        body = Body(full.start, body_seed("val", 0))
        self.assertEqual(len(full.observe(body).sensor_patch), 25)
        self.assertEqual(len(visible.observe(body).sensor_patch), 49)
        self.assertEqual(full.start, visible.start)
        self.assertEqual(full.resource_cells, visible.resource_cells)
        self.assertEqual(full.walls, visible.walls)
        explored = full.observe(body).sensor_patch
        self.assertNotIn(RES_A, explored)
        self.assertNotIn(RES_B, explored)
        near = World("val", 0, {"exploration": False, "availability_change": False,
                                "midlife_change": False})
        near_patch = near.observe(Body(near.start, body_seed("val", 0))).sensor_patch
        self.assertIn(RES_A, near_patch)
        self.assertIn(RES_B, near_patch)
        self.assertEqual(near.start, full.start)
        self.assertEqual(near.walls, full.walls)
        for cell in near.resource_cells:
            self.assertLessEqual(max(abs(cell[0] - near.start[0]),
                                     abs(cell[1] - near.start[1])), 1)

    def test_full_view_is_whole_map_at_every_position_and_partial_clips_edges(self):
        base = {"availability_change": False, "midlife_change": False,
                "exploration": False}
        full = World("val", 3, {**base, "partial_view": False})
        partial = World("val", 3, {**base, "partial_view": True})
        expected_full = tuple(full.cell_code((r, c))
                              for r in range(full.size) for c in range(full.size))
        body = Body(full.start, body_seed("val", 3))
        positions = [(1, 1), (1, 3), (1, 5), (3, 1), (3, 5), (5, 1), (5, 3), (5, 5),
                     (2, 2), (4, 4)]
        for pos in positions:
            if full.blocked(pos):
                continue
            body.pos = pos
            obs = full.observe(body)
            self.assertEqual(len(obs.sensor_patch), full.size * full.size)
            self.assertEqual(obs.sensor_patch, expected_full)
        pbody = Body(partial.start, body_seed("val", 3))
        for pos in positions:
            pbody.pos = pos
            patch = partial.observe(pbody).sensor_patch
            expected = tuple(
                partial.cell_code((pos[0] + dr, pos[1] + dc))
                for dr in range(-RADIUS, RADIUS + 1)
                for dc in range(-RADIUS, RADIUS + 1))
            self.assertEqual(len(patch), (2 * RADIUS + 1) ** 2)
            self.assertEqual(patch, expected)
            if pos[0] in (1, partial.size - 2) or pos[1] in (1, partial.size - 2):
                self.assertIn(UNKNOWN, patch)
        self.assertNotEqual(len(full.observe(body).sensor_patch),
                            len(partial.observe(pbody).sensor_patch))

    def test_exploration_is_feasible_for_every_allowed_start_and_fails_explicitly(self):
        starts = allowed_starts()
        self.assertEqual(starts, ALLOWED_STARTS)
        self.assertEqual(len(starts), 24)
        self.assertNotIn((3, 3), starts)
        for bad in ((3, 3), (0, 1), (6, 6)):
            with self.assertRaises(ValueError):
                World("val", 0, start=bad)
        interior = {(r, c) for r in range(1, 6) for c in range(1, 6)}
        for start in starts:
            for index in range(5):
                world = World("val", index, start=start)
                self.assertEqual(world.start, start)
                self.assertEqual(len(world.walls), 3)
                for cell in world.resource_cells:
                    self.assertIn(cell, interior)
                    self.assertNotIn(cell, world.walls)
                    self.assertGreater(max(abs(cell[0] - start[0]),
                                           abs(cell[1] - start[1])), RADIUS)
                near = World("val", index, {"exploration": False}, start=start)
                self.assertEqual(near.start, start)
                self.assertEqual(near.walls, world.walls)
                for cell in near.resource_cells:
                    self.assertLessEqual(max(abs(cell[0] - start[0]),
                                             abs(cell[1] - start[1])), 1)
        seen = set()
        for index in range(300):
            world = World("val", index)
            self.assertIn(world.start, ALLOWED_STARTS)
            self.assertNotEqual(world.start, (3, 3))
            for cell in world.resource_cells:
                self.assertGreater(max(abs(cell[0] - world.start[0]),
                                       abs(cell[1] - world.start[1])), RADIUS)
            seen.add(world.start)
        self.assertEqual(seen, set(ALLOWED_STARTS))

    def test_world_geometry_is_comparable_across_toggle_variants(self):
        base_flags = {"partial_view": True, "two_needs": True, "exploration": True,
                      "delayed_consequence": True, "availability_change": True,
                      "midlife_change": True}
        for index in range(10):
            base = World("val", index, base_flags)
            base_snap = base.snapshot()
            variants = [
                {**base_flags, "partial_view": False},
                {**base_flags, "two_needs": False},
                {**base_flags, "delayed_consequence": False},
                {**base_flags, "availability_change": False},
                {**base_flags, "midlife_change": False},
            ]
            for flags in variants:
                other = World("val", index, flags)
                snap = other.snapshot()
                for key in ("seed", "start", "walls", "resource_cells",
                            "stocks", "timers", "schedule_offsets"):
                    self.assertEqual(snap[key], base_snap[key], (index, key, flags))
            near = World("val", index, {**base_flags, "exploration": False})
            snap = near.snapshot()
            for key in ("seed", "start", "walls", "stocks", "timers",
                        "schedule_offsets"):
                self.assertEqual(snap[key], base_snap[key], (index, key))
            self.assertNotEqual(snap["resource_cells"], base_snap["resource_cells"])
            for cell in near.resource_cells:
                self.assertLessEqual(max(abs(cell[0] - near.start[0]),
                                         abs(cell[1] - near.start[1])), 1)

    def test_two_needs_toggle_changes_only_second_need_decay(self):
        body = Body(World("val", 0).start, body_seed("val", 0))
        on = World("val", 0, {"two_needs": True})
        on.step(body, STAY)
        self.assertEqual(body.needs, [INITIAL_NEEDS[0] - 1, INITIAL_NEEDS[1] - 1])
        body = Body(World("val", 0).start, body_seed("val", 0))
        off = World("val", 0, {"two_needs": False})
        off.step(body, STAY)
        self.assertEqual(body.needs, [INITIAL_NEEDS[0] - 1, INITIAL_NEEDS[1]])

    def test_delayed_consequence_controls_stock_depletion_and_recharge(self):
        on = World("val", 0, {"delayed_consequence": True, "availability_change": False,
                              "midlife_change": False})
        body = Body(on.start, body_seed("val", 0))
        body.pos = on.resource_cells[0]
        body.needs[0] = 10
        obs, _ = on.step(body, CONSUME)
        self.assertEqual(obs.last_outcome, "consumed_A")
        self.assertEqual(on.stocks[0], 1)
        self.assertEqual(body.needs[0], 25)
        obs, _ = on.step(body, CONSUME)
        self.assertEqual(obs.last_outcome, "consumed_A")
        obs, _ = on.step(body, CONSUME)
        self.assertEqual(obs.last_outcome, "no_resource")
        self.assertEqual(on.stocks[0], 0)
        for _ in range(10):
            on.step(body, STAY)
        self.assertEqual(on.stocks[0], 2)
        obs, _ = on.step(body, CONSUME)
        self.assertEqual(obs.last_outcome, "consumed_A")
        off = World("val", 0, {"delayed_consequence": False, "availability_change": False,
                               "midlife_change": False})
        body = Body(off.start, body_seed("val", 0))
        body.pos = off.resource_cells[0]
        for _ in range(4):
            obs, _ = off.step(body, CONSUME)
            self.assertEqual(obs.last_outcome, "consumed_A")
        self.assertEqual(off.stocks[0], 2)

    def test_availability_and_midlife_change_schedules_are_independent(self):
        base = {"delayed_consequence": True, "availability_change": False,
                "midlife_change": False}
        off = World("val", 0, base)
        self.assertTrue(all(off.resource_available(need, tick)
                            for need in range(2) for tick in range(80)))
        change = World("val", 0, {**base, "availability_change": True})
        offset = change.schedule_offsets[0]
        closed_tick = (20 - offset) % 20
        self.assertFalse(change.resource_available(0, closed_tick))
        self.assertTrue(change.resource_available(0, closed_tick + 4))
        mid = World("val", 0, {**base, "midlife_change": True})
        self.assertTrue(mid.resource_available(0, 0))
        self.assertFalse(mid.resource_available(0, PHASE_LENGTH))
        self.assertTrue(mid.resource_available(1, PHASE_LENGTH))
        self.assertTrue(mid.resource_available(0, 2 * PHASE_LENGTH))

    def test_blocked_move_consume_and_terminal_need_failure(self):
        world = World("val", 0, {"availability_change": False, "midlife_change": False})
        body = Body(world.start, body_seed("val", 0))
        dirs = ((-1, 0), (0, 1), (1, 0), (0, -1))
        free = [a for a in range(4) if not world.blocked(
            (body.pos[0] + dirs[a][0], body.pos[1] + dirs[a][1]))]
        self.assertGreaterEqual(len(free), 1)
        blocked_action = next((a for a in range(4) if a not in free), free[0])
        free_action = next(a for a in free if a != blocked_action)
        target = (body.pos[0] + dirs[blocked_action][0],
                  body.pos[1] + dirs[blocked_action][1])
        snap = world.snapshot()
        snap["walls"].append(list(target))
        world = World.from_snapshot(snap)
        before = sha256_json(world.snapshot()), sha256_json(body.snapshot())
        obs, done = world.step(body, blocked_action)
        self.assertEqual((obs.last_outcome, done), ("blocked", False))
        self.assertEqual(body.pos, world.start)
        self.assertNotEqual(sha256_json(world.snapshot()), before[0])
        obs, _ = world.step(body, free_action)
        self.assertEqual(obs.last_outcome, "moved")
        self.assertNotEqual(body.pos, world.start)
        runner = make_runner(kind="reactive")
        runner.body.needs = [3, 100]
        actions = runner.run(10)
        self.assertEqual(len(actions), 3)
        self.assertTrue(runner.body.done)
        self.assertFalse(runner.body.alive)
        self.assertEqual(runner.evaluator.summary()["need_failures"], 1)


class Loop1IntegrityTest(unittest.TestCase):
    def test_deterministic_seeds_and_traces(self):
        self.assertNotEqual(world_seed("val", 0), world_seed("val", 1))
        self.assertNotEqual(world_seed("val", 0), world_seed("train", 0))
        self.assertEqual(len({world_seed("val", 0), body_seed("val", 0),
                              evaluator_seed("val", 0)}), 3)
        first, second = make_runner(index=2, seed=5), make_runner(index=2, seed=5)
        self.assertEqual(component_hashes(first), component_hashes(second))
        actions_a, actions_b = first.run(12), second.run(12)
        self.assertEqual(actions_a, actions_b)
        self.assertEqual(first.trace_hash, second.trace_hash)
        self.assertEqual(first.actions_hash, second.actions_hash)
        self.assertEqual(component_hashes(first), component_hashes(second))

    def test_rng_isolation_between_world_body_brain_and_evaluator(self):
        runner = make_runner(index=1, seed=4)

        def states():
            return {name: sha256_json(getattr(runner, name).snapshot())
                    for name in ("world", "body", "brain", "evaluator")}

        before = states()
        runner.brain.rng.random()
        after = states()
        self.assertNotEqual(after["brain"], before["brain"])
        for name in ("world", "body", "evaluator"):
            self.assertEqual(after[name], before[name])
        before = states()
        runner.world.rng.random()
        after = states()
        self.assertNotEqual(after["world"], before["world"])
        for name in ("body", "brain", "evaluator"):
            self.assertEqual(after[name], before[name])
        before = states()
        runner.body.rng.random()
        after = states()
        self.assertNotEqual(after["body"], before["body"])
        for name in ("world", "brain", "evaluator"):
            self.assertEqual(after[name], before[name])
        before = states()
        runner.evaluator.rng.random()
        after = states()
        self.assertNotEqual(after["evaluator"], before["evaluator"])
        for name in ("world", "body", "brain"):
            self.assertEqual(after[name], before[name])
        self.assertNotEqual(rng_state(runner.world.rng)[1], rng_state(runner.body.rng)[1])

    def test_save_restore_preserves_actions_trace_and_state_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "loop1-state.json"
            continuous = make_runner(index=1, seed=7)
            expected_actions = continuous.run(12)
            expected_hashes = component_hashes(continuous)
            saved = make_runner(index=1, seed=7)
            first = saved.run(6)
            save_state(path, saved)
            record = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((record["format"], record["version"]), ("potato-loop1-state", 1))
            restored = load_state(path)
            second = restored.run(12 - len(first))
            self.assertEqual(first + second, expected_actions)
            self.assertEqual(restored.trace_hash, continuous.trace_hash)
            self.assertEqual(restored.actions_hash, continuous.actions_hash)
            self.assertEqual(component_hashes(restored), expected_hashes)
            broken = Path(tmp) / "bad.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["version"] = 99
            broken.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(StateError):
                load_state(broken)
            with self.assertRaises(StateError):
                Runner.from_state({"format": "potato-loop1-state", "version": 99})

    def test_brain_swap_keeps_world_body_and_world_transitions(self):
        runner = make_runner(index=2, seed=3)
        runner.run(4)
        state = runner.snapshot()
        hashes = component_hashes(runner)
        swapped = swap_brain(state, lambda: RandomBrain(9))
        self.assertEqual(component_hashes(swapped)["world"], hashes["world"])
        self.assertEqual(component_hashes(swapped)["body"], hashes["body"])
        self.assertTrue(all(value == 0 for value in swapped.brain.counters.values()))
        self.assertEqual(component_hashes(runner), hashes)
        one = Runner.from_state(state, brain=RandomBrain(1))
        two = Runner.from_state(state, brain=ReactiveBrain(2))
        sequence = [STAY, 0, 1, 2, 3, CONSUME, STAY, 0, 4]

        def simulate(target):
            observed = []
            for action in sequence:
                obs, done = target.world.step(target.body, action)
                observed.append((obs.as_dict(), done))
                if done:
                    break
            return observed, sha256_json(target.world.snapshot()), sha256_json(
                target.body.snapshot())

        self.assertEqual(simulate(one), simulate(two))

    def test_test_split_is_refused_by_api_and_cli(self):
        with self.assertRaises(ValueError):
            World("test", 0)
        with self.assertRaises(ValueError):
            loop1_s0.evaluate("test", worlds=1, seeds=(0,), ticks=4)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            code = loop1_s0.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                                  "--ticks", "4", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
            accepted = Path(tmp) / "accepted.json"
            code = loop1_s0.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                                  "--ticks", "4", "--out", str(accepted)])
            self.assertEqual(code, 0)
            payload = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual(payload["split"], "val")
            self.assertEqual(payload["checks"]["all_integrity_rows"], True)
            bad = Path(tmp) / "bad.json"
            code = loop1_s0.main(["--split", "val", "--worlds", "0", "--seeds", "0",
                                  "--ticks", "4", "--out", str(bad)])
            self.assertEqual(code, 2)
            self.assertFalse(bad.exists())


class Loop1HarnessTest(unittest.TestCase):
    def test_val_harness_rows_counters_and_report(self):
        result = loop1_s0.evaluate("val", worlds=3, seeds=(0, 1, 2),
                                   ticks=loop1_s0.DEFAULT_TICKS)
        self.assertEqual(result["split"], "val")
        self.assertEqual(len(result["rows"]), 18)
        self.assertEqual(result["checks"]["rows"], 18)
        self.assertEqual(result["checks"]["deterministic_rows"], 18)
        self.assertEqual(result["checks"]["save_restore_rows"], 18)
        self.assertEqual(result["checks"]["brain_swap_rows"], 18)
        self.assertTrue(result["checks"]["all_integrity_rows"])
        self.assertTrue(result["checks"]["test_refusal_api"])
        seen = set()
        for row in result["rows"]:
            seen.add((row["world"], row["seed"], row["brain"]))
            self.assertEqual(set(row["counters"]), {
                "own_exp", "delivered_exp", "updates", "replays", "predictions", "decisions"})
            self.assertEqual(row["counters"]["own_exp"], row["steps"])
            self.assertEqual(row["counters"]["delivered_exp"], row["steps"])
            self.assertEqual(row["counters"]["decisions"], row["steps"])
            self.assertEqual(row["counters"]["updates"], 0)
            self.assertEqual(row["counters"]["replays"], 0)
            self.assertGreater(row["state_bytes"], 0)
            self.assertGreaterEqual(row["cpu_us_per_tick"], 0.0)
        self.assertEqual(len(seen), 18)
        self.assertEqual(len(result["summary"]), 6)
        adapter = result["adapter"]
        self.assertFalse(adapter["thin_adapter_feasible"])
        self.assertFalse(adapter["injective_8bit_mapping_possible"])
        self.assertGreater(adapter["loop1_observation_info_bits_lower_bound"],
                           adapter["existing_item_bits"])
        report = loop1_s0.render_report(result)
        self.assertIn("| 0 | 0 | random |", report)
        self.assertIn("adapter_decision:", report)
        self.assertNotIn("pending", report.lower())


if __name__ == "__main__":
    unittest.main()
