"""SAVE-1: mid-plan save/resume in a new process, atomic fallback and sensor migration."""
import copy, hashlib, json, os, random, subprocess, sys, tempfile, unittest
from pathlib import Path

import lab.skill_save as save_mod
from lab import skill_i0
from lab.skill import items, world
from lab.skill_agents import ModelAgent
from lab.skill_context import ContextAgent
from lab.skill_i0 import I0Agent
from lab.skill_model import (CURRENT_SCHEMA, SCHEMA_VERSIONS, UNAVAILABLE, item_schema,
                             with_sensor)
from lab.skill_needs import PlanCache, needs_task
from lab.skill_save import (NeedsState, Resident, SaveError, TaskState, load, load_exact,
                            load_with_source, save, state_hash)
from lab.skill_tasks import Task, practice, tasks
from lab.skill_thinking import Searcher, Thinker
from lab.skill_transfer import target_world

CHANGE_TICK, TICK_LIMIT, HORIZON = 5000, 16, 10000
POOL = tasks("val", 0, 2, 4)
def _make_resident():
    env = world("val", 0)
    model = ModelAgent(0)
    for item, op in practice("val", 0, 96):
        model.observe(item, op, env.apply(item, op))
    model.prepare()
    return Resident(I0Agent(model, seed=0, budget=64), env)
def _tick(resident, tick):
    if tick == CHANGE_TICK:
        resident.env = target_world("val", 0, 2)
        skill_i0._set_env(resident.agent, resident.env)
    state = resident.task
    if state is None or not state.item or state.age >= TICK_LIMIT or state.item == state.goal:
        index = 0 if state is None else state.index + 1
        chosen = POOL[index % len(POOL)]
        resident.agent.start_task()
        state = TaskState(index, chosen.start, chosen.goal, 0,
                          1 if state is None else state.tasks + 1,
                          0 if state is None else state.actions)
        resident.task = state
    op = resident.agent.decide(state.item, state.goal)
    if op is not None:
        result = resident.env.apply(state.item, op)
        if tick < 100 or tick % 250 == 0:
            resident.agent.observe(state.item, op, result)
        state.item, state.actions = result, state.actions + 1
    state.age += 1
    return op
def _restored_ticks(path, start, count):
    resident = load(path)
    return [[_tick(resident, tick), state_hash(resident)]
            for tick in range(start, start + count)]
def _solve(model, env, task, budget=256):
    thinker, item, actions = Thinker(model, budget, "resume", 0), task.start, []
    for _ in range(32):
        if item == task.goal:
            return actions, True
        op = thinker.decide(item, task.goal)
        if op is not None:
            actions.append(op)
            item = env.apply(item, op)
    return actions, item == task.goal
def _inventory_resident():
    env, other, model = world("val", 1), target_world("val", 1, 2), ContextAgent(2)
    for item, op in practice("val", 1, 32):
        model.observe(item, op, env.apply(item, op))
    for item, op in practice("val", 1, 64):
        if other.apply(item, op) != env.apply(item, op):
            model.observe(item, op, other.apply(item, op))
            break
    model.prepare()
    task = tasks("val", 1, 2, 1)[0]
    agent = I0Agent(model, seed=2, budget=16)
    agent.start_task()
    agent.decide(task.start, task.goal)
    source = needs_task("val", 1)
    cache = PlanCache(agent.predict, source.bits)
    cache.path(source.start, 0)
    needs = NeedsState(source.start, source.bits, source.start, 0, random.Random(7),
                       [3, 2], [False, True], [True, False], 2, 1, 3, 4, 5, cache)
    return Resident(agent, env, needs, TaskState(0, task.start, task.goal, 1, 2, 3))
class SaveResumeTest(unittest.TestCase):
    def test_save_mid_plan_new_process_10000_ticks_with_rule_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, resident = Path(tmp) / "resident.json", _make_resident()
            start = None
            for tick in range(CHANGE_TICK):
                _tick(resident, tick)
                thinker = resident.agent.thinker
                if thinker is not None and thinker.plan:
                    before = state_hash(resident)
                    save(path, resident)
                    self.assertEqual(state_hash(resident), before)
                    start = tick + 1
                    break
            self.assertIsNotNone(start)
            self.assertTrue(path.read_text(encoding="utf-8").startswith("{"))
            expected = []
            for tick in range(start, start + HORIZON):
                expected.append([_tick(resident, tick), state_hash(resident)])
            self.assertTrue(start <= CHANGE_TICK < start + HORIZON)
            self.assertTrue(any(action is not None for action, _ in expected))
            out = Path(tmp) / "restored.json"
            code = ("import json,sys\nfrom lab.tests.test_skill_save import _restored_ticks\n"
                    "json.dump(_restored_ticks(sys.argv[1],int(sys.argv[2]),int(sys.argv[3])),"
                    "open(sys.argv[4],'w',encoding='utf-8'))\n")
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
            proc = subprocess.run(
                [sys.executable, "-c", code, str(path), str(start), str(HORIZON), str(out)],
                cwd=str(Path(__file__).resolve().parents[2]), env=env,
                capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), expected)
    def test_inventory_roundtrip_preserves_identity_and_state_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, resident = Path(tmp) / "full.json", _inventory_resident()
            context = resident.agent.model
            self.assertGreaterEqual(len(context.models), 2)
            save(path, resident)
            loaded = load_exact(path)
            self.assertEqual(state_hash(loaded), state_hash(resident))
            self.assertEqual(loaded.env.rules, resident.env.rules)
            self.assertEqual(loaded.agent.rng.getstate(), resident.agent.rng.getstate())
            self.assertIs(loaded.agent.thinker.rng, loaded.agent.rng)
            self.assertIsInstance(loaded.agent.thinker.model, skill_i0._Counted)
            self.assertIs(loaded.agent.thinker.model.model, loaded.agent.model)
            self.assertIs(loaded.agent.thinker.model.stats, loaded.agent.stats)
            if loaded.agent.thinker.search is not None:
                self.assertIs(loaded.agent.thinker.search.model, loaded.agent.thinker.model)
            copied = loaded.agent.model
            self.assertEqual((copied.contexts, copied.log, copied.histories, copied.starts,
                              copied.current),
                             (context.contexts, context.log, context.histories, context.starts,
                              context.current))
            for left, right in zip(copied.models, context.models):
                for name in ("_results", "_flips", "_trees", "_dirty", "_seen", "tried"):
                    self.assertEqual(getattr(left, name), getattr(right, name))
            self.assertEqual(loaded.needs.rng.getstate(), resident.needs.rng.getstate())
            self.assertEqual(loaded.needs.cache.cache, resident.needs.cache.cache)
            self.assertEqual(loaded.needs.cache.nodes, resident.needs.cache.nodes)
            self.assertEqual(loaded.needs.levels, resident.needs.levels)
            self.assertEqual(loaded.needs.cache.predict.__self__, loaded.agent)
    def test_deferred_needs_plan_and_invalidation_causes_survive_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = world("val", 0)
            agent = I0Agent(skill_i0.TrueRules(env), seed=0, budget=4)
            agent.invalidations = 2
            agent.invalidation_causes = {"contradiction": 1, "context": 0, "predictions": 1}
            task = tasks("val", 0, 2, 1)[0]
            agent.start_task()
            agent.decide(task.start, task.goal)
            for _ in range(64):
                if agent.thinker.plan_predictions:
                    break
                if agent.thinker.search is None or not agent.thinker.search.queue:
                    break
                agent.decide(task.start, task.goal)
            self.assertTrue(agent.thinker.plan_predictions)
            source = needs_task("val", 0)
            bit = source.bits[0]
            chosen = next((item for item in items()
                           if item[bit] == 1 and any(
                               env.apply(item, op) != item for op in range(8))), None)
            self.assertIsNotNone(chosen)
            cache = PlanCache(agent.predict, source.bits)
            self.assertIsNone(cache.path(chosen, 0, limit=1))
            key = (bit, chosen)
            self.assertIn(key, cache.pending)
            needs = NeedsState(source.start, source.bits, source.start, 0, random.Random(7),
                               [4, 4], [False, False], [True, True], cache=cache, deferred=5)
            resident = Resident(agent, env, needs)
            path = Path(tmp) / "needs-deferred.json"
            save(path, resident)
            loaded = load_exact(path)
            self.assertEqual(state_hash(loaded), state_hash(resident))
            self.assertEqual(loaded.agent.invalidations, 2)
            self.assertEqual(loaded.agent.invalidation_causes,
                             {"contradiction": 1, "context": 0, "predictions": 1})
            self.assertEqual(loaded.needs.deferred, 5)
            self.assertTrue(loaded.agent.thinker.plan_predictions)
            self.assertEqual(loaded.agent.thinker.plan_predictions,
                             resident.agent.thinker.plan_predictions)
            self.assertEqual(loaded.needs.cache.pending, resident.needs.cache.pending)
            self.assertIs(loaded.needs.cache.predict.__self__, loaded.agent)
            keys = [(source.bits[position], chosen) for position in range(2)]
            for _ in range(70):
                if all(key in resident.needs.cache.cache for key in keys):
                    break
                for position, key in enumerate(keys):
                    if key in resident.needs.cache.cache:
                        continue
                    left = loaded.needs.cache.path(chosen, position, limit=8)
                    right = resident.needs.cache.path(chosen, position, limit=8)
                    self.assertEqual(left, right)
                    self.assertEqual(state_hash(loaded), state_hash(resident))
            self.assertTrue(all(key in resident.needs.cache.cache for key in keys))
            self.assertEqual(loaded.needs.cache.pending, {})
            self.assertEqual(loaded.needs.cache.nodes, resident.needs.cache.nodes)
    def test_counted_wrapper_and_accounting_counters_survive_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            env, model = world("val", 0), ContextAgent(0)
            for item, op in practice("val", 0, 32):
                model.observe(item, op, env.apply(item, op))
            agent = I0Agent(model, seed=2, budget=16)
            resident = Resident(agent, env)
            for item, op in practice("val", 0, 4):
                skill_i0._observe(agent, item, op, env.apply(item, op))
            task = POOL[0]
            agent.start_task()
            agent.decide(task.start, task.goal)
            self.assertIsInstance(agent.thinker.model, skill_i0._Counted)
            self.assertIs(agent.thinker.model.stats, agent.stats)
            self.assertGreater(agent.stats["predictions"], 0)
            self.assertGreater(agent.stats["delivered"], 0)
            before = dict(agent.stats)
            path = Path(tmp) / "counted.json"
            save(path, resident)
            loaded = load_exact(path)
            self.assertEqual(loaded.agent.stats, before)
            self.assertIsInstance(loaded.agent.thinker.model, skill_i0._Counted)
            self.assertIs(loaded.agent.thinker.model.stats, loaded.agent.stats)
            self.assertIs(loaded.agent.thinker.model.model, loaded.agent.model)
            self.assertEqual(loaded.agent.thinker.model.tried, agent.thinker.model.tried)
            self.assertEqual(state_hash(loaded), state_hash(resident))
            for tick in range(40):
                self.assertEqual(_tick(resident, tick), _tick(loaded, tick))
                self.assertEqual(state_hash(loaded), state_hash(resident))
            self.assertEqual(loaded.agent.stats, resident.agent.stats)
            self.assertGreater(loaded.agent.stats["predictions"], before["predictions"])
            self.assertIs(loaded.agent.thinker.model.stats, loaded.agent.stats)
    def test_pre_p114_save_defaults_new_fields_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            resident = _inventory_resident()
            path = Path(tmp) / "pre-p114.json"
            save(path, resident)
            record = json.loads(path.read_text(encoding="utf-8"))
            drop = {
                "Thinker": ("pending_verify",),
                "I0Agent": ("last_verify_nodes", "last_verify_ns", "_tick_nodes"),
                "PlanCache": ("verify_nodes", "last_verify_nodes", "last_verify_ns"),
                "Searcher": ("verify_cursor", "verify_phase")}
            for node in record["state"]["objects"]:
                for field in drop.get(node.get("cls"), ()):
                    node.get("f", {}).pop(field, None)
            record["checksum"] = hashlib.sha256(
                save_mod._canonical(record["state"])).hexdigest()
            path.write_text(json.dumps(record), encoding="utf-8")
            loaded = load_exact(path)
            self.assertEqual(loaded.agent._tick_nodes, 0)
            self.assertEqual(loaded.agent.last_verify_nodes, 0)
            self.assertEqual(loaded.agent.last_verify_ns, 0)
            self.assertEqual(loaded.agent.thinker.pending_verify, ())
            cache = loaded.needs.cache
            self.assertEqual((cache.verify_nodes, cache.last_verify_nodes,
                              cache.last_verify_ns), (0, 0, 0))
            if isinstance(loaded.agent.thinker.search, Searcher):
                self.assertEqual((loaded.agent.thinker.search.verify_cursor,
                                  loaded.agent.thinker.search.verify_phase), (0, False))
            reference = copy.deepcopy(resident)
            reference.agent._tick_nodes = reference.agent.last_verify_nodes = 0
            reference.agent.last_verify_ns = 0
            reference.agent.thinker.pending_verify = ()
            if isinstance(reference.agent.thinker.search, Searcher):
                reference.agent.thinker.search.verify_cursor = 0
                reference.agent.thinker.search.verify_phase = False
            item, op = practice("val", 1, 1)[0]
            result = loaded.env.apply(item, op)
            loaded.agent.observe(item, op, result)
            reference.agent.observe(item, op, result)
            state = loaded.task
            left = loaded.agent.decide(state.item, state.goal)
            right = reference.agent.decide(state.item, state.goal)
            self.assertEqual(left, right)
            self.assertEqual(state_hash(loaded), state_hash(reference))

    def test_atomic_write_and_corrupt_or_truncated_latest_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "save.json"
            first = _make_resident()
            save(path, first)
            hash_first = state_hash(first)
            second = _make_resident()
            _tick(second, 0)
            save(path, second)
            self.assertNotEqual(hash_first, state_hash(second))
            previous = Path(str(path) + ".prev")
            self.assertTrue(previous.exists())
            self.assertEqual([p.name for p in Path(tmp).iterdir() if p.name.endswith(".tmp")], [])
            record = json.loads(path.read_text(encoding="utf-8"))
            record["state"]["root"]["id"] = 999
            path.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(SaveError):
                load_exact(path)
            restored, source = load_with_source(path)
            self.assertEqual((source, state_hash(restored)), (previous, hash_first))
            save(path, second)
            path.write_bytes(path.read_bytes()[:40])
            with self.assertRaises(SaveError):
                load_exact(path)
            self.assertEqual(state_hash(load(path)), hash_first)
            previous.write_bytes(b"{broken")
            with self.assertRaises(SaveError):
                load(path)
    def test_sensor_extension_and_migration_preserve_old_tasks_with_active_plan(self):
        self.assertNotEqual(UNAVAILABLE, 0)
        self.assertEqual(SCHEMA_VERSIONS[1]["name"], SCHEMA_VERSIONS[CURRENT_SCHEMA]["name"])
        self.assertEqual(item_schema((0,) * 8), 1)
        self.assertEqual(item_schema(with_sensor((0,) * 8, 0)), CURRENT_SCHEMA)
        env, model = world("val", 0), ModelAgent(0)
        for item, op in practice("val", 0, 160):
            model.observe(item, op, env.apply(item, op))
        model.prepare()
        old_tasks = [t for t in tasks("val", 0, 4, 8) if model.plan(t.start, t.goal)][:2]
        self.assertEqual(len(old_tasks), 2)
        reference = {}
        for task in old_tasks:
            reference[task], solved = _solve(model, env, task)
            self.assertTrue(solved)
        predictions = {(item, op): model.predict(item, op) for item in items() for op in range(8)}
        working, task = copy.deepcopy(model), old_tasks[0]
        thinker, item, actions, migrated = Thinker(working, 256, "resume", 0), task.start, [], False
        for _ in range(32):
            if item == task.goal:
                break
            op = thinker.decide(item, task.goal)
            if op is None:
                continue
            if not migrated and thinker.plan:
                working.migrate_sensor()
                self.assertEqual(working._schema, CURRENT_SCHEMA)
                self.assertTrue(thinker.plan)
                migrated = True
            actions.append(op)
            item = env.apply(item, op)
        self.assertTrue(migrated)
        self.assertEqual((item, actions), (task.goal, reference[task]))
        for (sample, op), prediction in predictions.items():
            self.assertEqual(working.predict(sample, op), prediction)
        sensorized = Task(with_sensor(task.start), with_sensor(task.goal), task.depth)
        actions_sensor, solved_sensor = _solve(working, env, sensorized)
        self.assertTrue(solved_sensor)
        self.assertEqual(actions_sensor, reference[task])
        probe = old_tasks[0].start
        zero, unavailable = (working.predict(with_sensor(probe, 0), 0),
                             working.predict(with_sensor(probe, UNAVAILABLE), 0))
        self.assertEqual((zero[-1], unavailable[-1]), (0, UNAVAILABLE))
        self.assertNotEqual(zero, unavailable)
        copy_model = copy.deepcopy(model)
        flips = {key: dict(group) for key, group in copy_model._flips.items()}
        tree_ops = set(copy_model._trees)
        total_before = sum(len(group) for group in flips.values())
        item, op = practice("val", 0, 1)[0]
        copy_model.observe(with_sensor(item), op, env.apply(with_sensor(item), op))
        self.assertEqual(copy_model._schema, CURRENT_SCHEMA)
        for old_op, group in flips.items():
            for sample, value in group.items():
                self.assertEqual(copy_model._flips[old_op][sample], value)
        self.assertEqual(set(copy_model._trees), tree_ops)
        self.assertGreater(sum(len(g) for g in copy_model._flips.values()), total_before)
        actions_after, solved_after = _solve(copy_model, env, old_tasks[1])
        self.assertTrue(solved_after)
        self.assertEqual(actions_after, reference[old_tasks[1]])
        legacy = copy.deepcopy(model)
        self.assertTrue(legacy._trees)
        legacy.observe((0,) * 10, 0, (1,) + (0,) * 9)
        self.assertEqual(legacy._trees, {})
        self.assertEqual(sum(len(g) for g in legacy._flips.values()), 1)


if __name__ == "__main__":
    unittest.main()
