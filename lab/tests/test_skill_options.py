"""Skill options: learned initiation/effect, composition controls and test refusal."""

import tempfile
import unittest
from pathlib import Path

from lab import skill_options as options


class _BlindModel:
    """The planner interface only: ops and predict; any other access is an error."""

    def __init__(self, env):
        self.ops, self._env = len(env.rules), env

    def predict(self, item, op):
        return self._env.apply(item, op)

    def __getattr__(self, name):
        raise AssertionError(f"planner used {name}")


def _apply(env, start, ops):
    item = start
    for op in ops:
        item = env.apply(item, op)
    return item


class DiscoveryMechanismTest(unittest.TestCase):
    def test_learn_options_intersects_starts_and_effects(self):
        ops = (3, 4)
        first = ((0, 0, 0, 0), ops, (1, 1, 0, 0))
        second = ((0, 0, 1, 1), ops, (1, 1, 1, 1))
        learned, stats = options.learn_options([first, second], 2, 2)
        self.assertEqual(len(learned), 1)
        option = learned[0]
        self.assertEqual(option.ops, ops)
        self.assertEqual(option.support, 2)
        self.assertEqual(option.initiation, ((0, 0), (1, 0)))
        self.assertEqual(option.effect, ((0, 1), (1, 1)))
        self.assertEqual((stats["library"], stats["candidates"], stats["memory_ops"]),
                         (1, 1, 2))
        self.assertTrue(option.matches((0, 0, 1, 0)))
        self.assertEqual(option.apply((0, 0, 1, 0)), (1, 1, 1, 0))
        self.assertIsNone(option.apply((1, 0, 0, 0)))
        self.assertEqual(options.learn_options([first], 2, 2)[0], [])
        self.assertEqual(options.learn_options([first, second], 2, 3)[0], [])
        inconsistent = (0, 0, 1, 1), ops, (1, 1, 0, 1)
        self.assertEqual(options.learn_options([first, inconsistent], 2, 2)[0], [])

    def test_world_tasks_are_forced_and_composition_is_held_out(self):
        env, r = options.option_world("val", 0), options.roles("val", 0)
        training = options.training_tasks("val", 0, 4)
        self.assertEqual(len(training), 8)
        pairs = {(task.start, task.goal) for task in training}
        self.assertEqual(len(pairs), 8)
        self.assertEqual(len({(task.start, task.goal) for task in training[0::2]}), 4)
        self.assertEqual(len({(task.start, task.goal) for task in training[1::2]}), 4)
        self.assertEqual(len({(task.start, task.goal)
                              for task in options.training_tasks("val", 0, 2)}), 4)
        with self.assertRaises(ValueError):
            options.training_tasks("val", 0, 5)
        for task in training:
            path = r.ops[0:4] if task.start[r.chains[0][0]] == 0 else r.ops[4:8]
            self.assertEqual(_apply(env, task.start, path), task.goal)
        held = options.composition_tasks("val", 0, 4)
        self.assertEqual(len(held), 4)
        self.assertEqual(len({(task.start, task.goal) for task in held}), 4)
        self.assertEqual([task.start[r.spare[0]] for task in held], [0, 1, 0, 1])
        for task in held:
            self.assertNotIn((task.start, task.goal), pairs)
            self.assertEqual(task.depth, 8)
            self.assertEqual(_apply(env, task.start, r.ops[0:4] + r.ops[4:8]), task.goal)
            self.assertIsNone(options.plan_with_options(
                _BlindModel(env), task.start, task.goal, (), 3)[0])
        self.assertEqual(options.practice_pairs("val", 0, 12)[0],
                         options.practice_pairs("val", 0, 12)[0])

    def test_options_are_gated_macros_under_a_node_budget(self):
        env, r = options.option_world("val", 3), options.roles("val", 3)
        true = options.true_options("val", 3)
        task = options.composition_tasks("val", 3, 1)[0]
        model = _BlindModel(env)
        self.assertIsNone(options.plan_with_options(model, task.start, task.goal, (), 3)[0])
        path, nodes = options.plan_with_options(model, task.start, task.goal, true, 3)
        self.assertIsNotNone(path)
        self.assertLessEqual(nodes, 3)
        self.assertEqual(_apply(env, task.start, path), task.goal)
        self.assertEqual(path, list(r.ops[0:4] + r.ops[4:8]))
        blocked = options.Option(true[0].ops, true[0].initiation + ((r.spare[0], 1),),
                                 true[0].effect, 0)
        self.assertIsNone(blocked.apply(task.start))
        self.assertIsNone(options.plan_with_options(
            model, task.start, task.goal, (blocked,), 3)[0])
        self.assertTrue(all(0 <= op < options.OPS
                            for fragment in options.random_fragments(true, 1)
                            for op in fragment.ops))
        self.assertEqual(sorted(len(item.ops) for item in options.random_fragments(true, 1)),
                         sorted(len(item.ops) for item in true))


class _Recorder:
    def __init__(self):
        self.observed = []

    def observe(self, item, op, result):
        self.observed.append((item, op, result))


class _EchoEnv:
    def __init__(self):
        self.seen = []

    def apply(self, item, op):
        self.seen.append(item)
        return item


class ConditionsAndInvalidationTest(unittest.TestCase):
    def test_counterexample_refinement_drops_accidental_literals_only(self):
        env, r = options.option_world("val", 0), options.roles("val", 0)
        true = options.true_options("val", 0)
        noisy = (
            options.Option(true[0].ops, true[0].initiation + ((r.spare[0], 0), (r.chains[1][0], 0)),
                           true[0].effect, 2),
            options.Option(true[1].ops, true[1].initiation + ((r.chains[0][0], 1),
                                                             (r.chains[2][0], 0)),
                           true[1].effect, 2))
        tasks = options.training_tasks("val", 0, 4)
        bases = {option.ops: next(task.start for task in tasks
                                  if all(task.start[bit] == value
                                         for bit, value in option.initiation))
                 for option in noisy}
        model = _Recorder()
        refined, stats = options.refine_options(env, noisy, model=model, bases=bases)
        self.assertEqual(sorted(item.initiation for item in refined),
                         sorted(item.initiation for item in true))
        self.assertEqual((stats["tests"], stats["dropped_literals"], stats["kept_literals"]),
                         (14, 4, 10))
        self.assertEqual(stats["experiences"], stats["tests"] * options.SKILL_LENGTH)
        self.assertEqual(stats["updates"], stats["experiences"])
        self.assertEqual(len(model.observed), stats["updates"])
        self.assertEqual(stats["pairs"], {(item, op) for item, op, _ in model.observed})

    def test_refinement_uses_observed_base_and_observes_each_step(self):
        option = options.Option((0,), ((0, 0),), ((0, 1),), 1)
        base = (0, 0, 1, 1)
        env, model = _EchoEnv(), _Recorder()
        refined, stats = options.refine_options(
            env, (option,), model=model, bases={option.ops: base})
        self.assertEqual(env.seen, [(1, 0, 1, 1)])
        self.assertEqual(len(model.observed), 1)
        self.assertEqual((stats["experiences"], stats["updates"]), (1, 1))
        self.assertEqual(refined[0].initiation, ())
        _, stats_no_model = options.refine_options(env, (option,), bases={option.ops: base})
        self.assertEqual(stats_no_model["updates"], 0)

    def test_discrimination_tasks_are_forced_and_need_discriminated_conditions(self):
        env, r = options.option_world("val", 0), options.roles("val", 0)
        true = options.true_options("val", 0)
        tasks = options.discrimination_tasks("val", 0, 4)
        self.assertEqual(len({(task.start, task.goal) for task in tasks}), 4)
        for task in tasks:
            self.assertEqual(task.depth, options.SKILL_LENGTH)
            a_task = task.start[r.trigger] == 1
            path = r.ops[0:4] if a_task else r.ops[4:8]
            self.assertEqual(_apply(env, task.start, path), task.goal)
            self.assertIsNone(options.plan_with_options(
                _BlindModel(env), task.start, task.goal, (), 3)[0])
            option = true[0] if a_task else true[1]
            self.assertTrue(option.matches(task.start))
            self.assertEqual(options.plan_with_options(
                _BlindModel(env), task.start, task.goal, (option,), 3)[0], list(path))
        self.assertEqual(len(options.changed_tasks("val", 0, 4)), 4)
        with self.assertRaises(ValueError):
            options.changed_tasks("val", 0, 5)

    def test_rule_change_invalidates_and_relearns_skill(self):
        changed, original = options.changed_world("val", 0), options.option_world("val", 0)
        r = options.roles("val", 0)
        diffs = [i for i, (old, new) in enumerate(zip(original.rules, changed.rules))
                 if old != new]
        self.assertEqual(diffs, [r.ops[7]])
        self.assertNotEqual(changed.rules[r.ops[7]], original.rules[r.ops[7]])
        tasks = options.changed_tasks("val", 0, 4)
        for task in tasks:
            self.assertEqual(task.depth, 2 * options.SKILL_LENGTH)
            path = r.ops[0:4] + r.ops[4:8]
            self.assertEqual(_apply(changed, task.start, path), task.goal)
            self.assertIsNone(options.plan_with_options(
                _BlindModel(changed), task.start, task.goal, (), 3)[0])
        supplied = options.true_changed_options("val", 0)
        task = tasks[0]
        model = _Recorder()
        updated, stats = options.reverify_options(
            changed, model, options.true_options("val", 0))
        self.assertEqual((stats["invalidations"], stats["relearned"]), (1, 1))
        self.assertEqual(stats["experiences"] > 8, True)
        self.assertEqual(stats["updates"], stats["experiences"])
        self.assertEqual(len(model.observed), stats["experiences"])
        self.assertEqual((stats["removed_literals"], stats["added_literals"]), (1, 1))
        self.assertEqual(list(updated[1].initiation), list(supplied[1].initiation))
        self.assertEqual(updated[1].effect, supplied[1].effect)
        self.assertEqual(options.plan_with_options(
            _BlindModel(changed), task.start, task.goal, updated, 3)[0], list(path))
        self.assertIsNone(options.plan_with_options(
            _BlindModel(changed), task.start, task.goal, options.true_options("val", 0), 3)[0])

    def test_evaluate2_and_cli_refuse_test(self):
        report = options.evaluate2("val", 1, 2, (0,), 3, 256, 2, 2)
        discovery = report["condition_discovery"][0]
        self.assertEqual(discovery["option_library"], 2)
        self.assertEqual(discovery["refined_library"], 2)
        self.assertTrue(discovery["refined_matches_true"])
        self.assertGreater(discovery["option_initiation_literals"],
                           discovery["refined_initiation_literals"])
        self.assertGreater(discovery["refinement_experiences"], 0)
        self.assertEqual(discovery["refinement_updates"], discovery["refinement_experiences"])
        self.assertEqual((discovery["refinement_removed_literals"],
                          discovery["refinement_added_literals"]), (17, 0))
        self.assertTrue(discovery["test_state_reset"])
        rows = {(row["agent"], row["family"]): row for row in report["condition_results"]}
        self.assertEqual(rows[("refined", "discrimination")]["solved"], 1.0)
        self.assertEqual(rows[("refined", "composition")]["solved"], 1.0)
        self.assertTrue(rows[("refined", "discrimination")]["harness_reset"])
        self.assertFalse(rows[("options", "discrimination")]["harness_reset"])
        self.assertFalse(rows[("given", "discrimination")]["harness_reset"])
        self.assertLess(rows[("options", "discrimination")]["solved"], 1.0)
        self.assertEqual(rows[("scratch", "discrimination")]["solved"], 0.0)
        self.assertEqual(rows[("given", "discrimination")]["solved"], 1.0)
        self.assertTrue(rows[("given", "discrimination")]["privileged"])
        self.assertGreater(rows[("ungated", "composition")]["cpu_ms"], 0)
        self.assertEqual(report["refined_matches_true_worlds"], 1)
        invalidation = report["invalidation_discovery"][0]
        self.assertEqual((invalidation["invalidations"], invalidation["relearned"]), (1, 1))
        self.assertTrue(invalidation["relearned_matches_true"])
        self.assertEqual((invalidation["change_removed_literals"],
                          invalidation["change_added_literals"]), (1, 1))
        self.assertEqual(invalidation["true_model_solved"], 1.0)
        self.assertEqual(report["relearned_matches_true_worlds"], 1)
        self.assertGreater(invalidation["change_experiences"], 0)
        inv_rows = {row["agent"]: row for row in report["invalidation_results"]}
        self.assertEqual(inv_rows["reverify"]["solved"], 1.0)
        self.assertTrue(inv_rows["reverify"]["harness_reset"])
        self.assertFalse(inv_rows["stale"]["harness_reset"])
        self.assertEqual((inv_rows["reverify"]["invalidations"],
                          inv_rows["reverify"]["relearned"]), (1, 1))
        self.assertEqual((inv_rows["stale"]["invalidations"],
                          inv_rows["stale"]["relearned"]), (0, 0))
        self.assertEqual((inv_rows["scratch"]["invalidations"],
                          inv_rows["scratch"]["relearned"]), (0, 0))
        self.assertEqual((inv_rows["ungated"]["invalidations"],
                          inv_rows["ungated"]["relearned"]), (0, 0))
        self.assertEqual((inv_rows["given"]["invalidations"],
                          inv_rows["given"]["relearned"]), (0, 0))
        self.assertLess(inv_rows["stale"]["solved"], inv_rows["reverify"]["solved"])
        self.assertEqual(inv_rows["scratch"]["solved"], 0.0)
        self.assertEqual(inv_rows["given"]["solved"], 1.0)
        with self.assertRaises(ValueError):
            options.evaluate2("test", 1, 1, (0,), 3, 256, 2, 2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.json"
            code = options.main(["--experiment", "discovery2", "--split", "test",
                                 "--worlds", "1", "--tasks", "1", "--seeds", "0",
                                 "--experience", "256", "--train-tasks", "2",
                                 "--out", str(output)])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())


class EvaluationTest(unittest.TestCase):
    def test_evaluate_measures_controls_and_refuses_test(self):
        report = options.evaluate("val", 1, 2, (0,), 3, 256, 2, 2)
        self.assertEqual([row["agent"] for row in report["summary"]], list(options.AGENTS))
        self.assertEqual({row["agent"] for row in report["results"]}, set(options.AGENTS))
        discovery = report["discovery"][0]
        self.assertEqual(discovery["tasks"], 4)
        self.assertEqual(discovery["solved"], 1.0)
        self.assertEqual(discovery["option_library"], 2)
        self.assertEqual((discovery["ungated_library"], discovery["ungated_ops"]), (2, 8))
        self.assertEqual(discovery["replays"], 0)
        self.assertEqual(discovery["practice_steps"], 256)
        self.assertGreater(discovery["discovery_experiences"], 0)
        self.assertGreater(discovery["experience_memory"], 0)
        practice_set = {(item, op) for item, op in options.practice_pairs("val", 0, 256)}
        self.assertGreaterEqual(discovery["experience_memory"], len(practice_set))
        roles = options.roles("val", 0)
        learned = [tuple(item["ops"]) for item in discovery["options"]]
        self.assertEqual(sorted(learned), sorted([roles.ops[0:4], roles.ops[4:8]]))
        self.assertTrue(all([roles.spare[0], 0] in item["initiation"]
                            for item in discovery["options"]))
        rows = {row["agent"]: row for row in report["results"]}
        self.assertEqual((rows["options"]["solved_known"], rows["options"]["solved_unseen"]),
                         (1.0, 0.0))
        self.assertEqual((rows["ungated"]["solved_known"],
                          rows["ungated"]["solved_unseen"]), (1.0, 1.0))
        self.assertEqual((rows["ungated"]["solved"], rows["ungated"]["privileged"]),
                         (1.0, False))
        self.assertGreater(rows["ungated"]["solved_unseen"],
                           rows["options"]["solved_unseen"])
        self.assertEqual(rows["scratch"]["solved"], 0.0)
        self.assertEqual(rows["given"]["solved"], 1.0)
        self.assertTrue(rows["given"]["privileged"])
        self.assertEqual((rows["given"]["supplied_skills"], rows["given"]["supplied_ops"]),
                         (2, 8))
        self.assertEqual((rows["given"]["practice_steps"], rows["given"]["updates"],
                          rows["given"]["experience_memory"], rows["given"]["test_observations"]),
                         (0, 0, 0, 0))
        for name in ("scratch", "options", "random", "u1", "ungated"):
            row = rows[name]
            self.assertEqual((row["practice_steps"], row["replays"], row["test_observations"]),
                             (256, 0, 0))
            self.assertGreater(row["discovery_experiences"], 0)
            self.assertGreater(row["updates"], 0)
            self.assertGreater(row["experience_memory"], 0)
            self.assertGreater(row["nodes"], 0)
            self.assertGreaterEqual(row["cpu_ms"], 0)
            self.assertEqual(row["seed"], 0)
        summary = {row["agent"]: row for row in report["summary"]}
        self.assertEqual(summary["given"]["experienced_steps"], 8.0)
        self.assertGreater(summary["options"]["experienced_steps"], 0)
        self.assertLessEqual(summary["options"]["experienced_steps"], 16.0)
        self.assertEqual(report["supplied"]["skills"], 2)
        with self.assertRaises(ValueError):
            options.evaluate("test", 1, 1, (0,), 3, 256, 2, 2)

    def test_cli_refuses_test_without_writing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.json"
            code = options.main(["--split", "test", "--worlds", "1", "--tasks", "1",
                                 "--seeds", "0", "--experience", "256", "--train-tasks", "2",
                                 "--out", str(output)])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())


class _RecordingOptionAgent(options.OptionAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen = []

    def observe(self, item, op, result):
        self.seen.append((item, op, result))
        super().observe(item, op, result)


class ReachableCounterexamplesTest(unittest.TestCase):
    def test_sk3_world_context_reachable_and_hazard_is_unavailable(self):
        env, r = options.sk3_world("val", 0), options.roles("val", 0)
        start = options.sk3_start_state("val", 0)
        enable = r.chains[2][2]
        self.assertEqual(start[r.trigger], 1)
        self.assertEqual(start[enable], 1)
        disabled = env.apply(start, r.ops[8])
        self.assertEqual(disabled[enable], 0)
        self.assertEqual(env.apply(disabled, r.ops[8]), start)
        no_trigger = env.apply(start, r.ops[9])
        self.assertEqual(no_trigger[r.trigger], 0)
        self.assertEqual(env.apply(no_trigger, r.ops[9]), start)
        toggled = env.apply(start, r.ops[10])
        self.assertEqual(toggled[r.spare[0]], 1)
        self.assertEqual(env.apply(toggled, r.ops[10]), start)
        training = options.sk3_training_tasks("val", 0, 2)
        for bit in r.chains[2]:
            self.assertGreater(len({task.start[bit] for task in training}), 1)
        true = options.true_options("val", 0)
        self.assertEqual(options.HAZARD_BUDGET, options.SKILL_LENGTH - 1)
        for k, task in enumerate(options.hazard_tasks("val", 0, 4)):
            self.assertFalse(any(option.matches(task.start) for option in true))
            applied = task.start
            for op in true[k % 2].ops:
                applied = env.apply(applied, op)
            self.assertNotEqual(applied, task.goal)
            primitive, _ = options.plan_with_options(
                _BlindModel(env), task.start, task.goal, (), options.HAZARD_PLAN_BUDGET)
            self.assertIsNotNone(primitive)
            self.assertLessEqual(len(primitive), options.HAZARD_BUDGET)
            blind, _ = options.plan_with_options(
                _BlindModel(env), task.start, task.goal, true, 1, blind=True)
            self.assertIsNotNone(blind)
            self.assertEqual(len(blind), options.SKILL_LENGTH)
            self.assertGreater(len(blind), options.HAZARD_BUDGET)
            self.assertIsNone(options.plan_with_options(
                _BlindModel(env), task.start, task.goal, true, 1)[0])

    def test_reachable_refinement_is_contiguous_real_actions_and_classifies_causally(self):
        env, r = options.sk3_world("val", 0), options.roles("val", 0)
        start = options.sk3_start_state("val", 0)
        agent = _RecordingOptionAgent(options.OPS, seed=0, mode="options",
                                      limit=options.DISCOVERY_LIMIT)
        for item, op in options.practice_pairs("val", 0, 256):
            agent.observe(item, op, env.apply(item, op))
        agent.prepare()
        agent.seen.clear()
        true = options.true_options("val", 0)
        raw = (options.Option(true[0].ops, true[0].initiation + ((r.spare[0], 0),),
                              true[0].effect, 2),)
        refined, stats, current = options._reachable_refine(
            env, agent, raw, start, use_voi=True)
        seen = agent.seen
        self.assertGreater(stats["tests"], 0)
        self.assertEqual(stats["experiences"], len(seen))
        self.assertEqual(stats["updates"], len(seen))
        self.assertEqual(stats["experiences"], stats["travel_steps"] + stats["test_steps"])
        self.assertEqual(seen[0][0], start)
        for previous, step in zip(seen, seen[1:]):
            self.assertEqual(step[0], previous[2])
        self.assertEqual(current, seen[-1][2])
        self.assertNotIn((r.spare[0], 0), refined[0].initiation)
        for literal in true[0].initiation:
            self.assertIn(literal, refined[0].initiation)

    def test_multi_change_sequence_changes_distinct_rules_and_true_options(self):
        r = options.roles("val", 0)
        envs = [options.multi_change_world("val", 0, p) for p in range(6)]
        positions = [r.ops[7], r.ops[10], r.ops[7], r.ops[9], r.ops[7]]
        changed = set()
        for p in range(1, 6):
            diffs = [i for i, (old, new) in enumerate(zip(envs[p - 1].rules, envs[p].rules))
                     if old != new]
            self.assertEqual(diffs, [positions[p - 1]])
            changed.add(diffs[0])
        self.assertEqual(len(changed), 3)
        effects = [options.multi_change_options("val", 0, p)[1].effect for p in range(6)]
        self.assertNotEqual(effects[0], effects[1])
        self.assertEqual(effects[1], effects[2])
        self.assertNotEqual(effects[2], effects[3])
        self.assertNotEqual(effects[3], effects[5])
        with self.assertRaises(ValueError):
            options.multi_change_world("val", 0, 6)

    def test_selective_update_public_api_generic_ops_and_i1_compatible(self):
        env, r = options.sk3_world("val", 0), options.roles("val", 0)
        start = options.sk3_start_state("val", 0)
        agent = _RecordingOptionAgent(options.OPS, seed=0, mode="options",
                                      limit=options.DISCOVERY_LIMIT)
        for item, op in options.practice_pairs("val", 0, 256):
            agent.observe(item, op, env.apply(item, op))
        agent.prepare()
        changed = options.changed_world("val", 0)
        updated, stats, current = options.selective_update(
            changed, agent, options.true_options("val", 0), start)
        self.assertEqual((stats["invalidations"], stats["relearned"]), (1, 1))
        self.assertEqual(stats["experiences"],
                         stats["travel_steps"] + stats["test_steps"])
        self.assertEqual(stats["updates"], stats["experiences"])
        self.assertEqual(len(updated), 2)
        self.assertNotEqual(current, start)

        class _Env:
            def apply(self, item, op):
                return (1 - item[op],) + item[op + 1:] if op == 0 else item

        class _NoOpsModel:
            def __init__(self):
                self.observed = []

            def predict(self, item, op):
                return _Env().apply(item, op)

            def observe(self, item, op, result):
                self.observed.append((item, op, result))

        option = options.Option((0,), ((0, 1),), ((0, 0),), 1)
        generic, generic_stats, _ = options.selective_update(
            _Env(), _NoOpsModel(), (option,), (1, 0), ops=1)
        self.assertEqual(generic, (option,))
        self.assertEqual((generic_stats["tests"], generic_stats["invalidations"]),
                         (1, 0))

    def test_voi_full_cost_counts_travel_and_option_test_steps(self):
        env = options.sk3_world("val", 0)
        r = options.roles("val", 0)
        start = options.sk3_start_state("val", 0)
        option = options.Option((r.ops[9],) * 20, ((r.trigger, 1),),
                                ((r.trigger, 0),), 1)

        def model():
            agent = _RecordingOptionAgent(options.OPS, seed=0, mode="options",
                                          limit=options.DISCOVERY_LIMIT)
            for item, op in options.practice_pairs("val", 0, 256):
                agent.observe(item, op, env.apply(item, op))
            agent.prepare()
            return agent

        refined, full, _ = options._reachable_refine(
            env, model(), (option,), start, use_voi=True, full_cost=True)
        self.assertEqual((full["tests"], full["untested_literals"]), (0, 1))
        self.assertEqual(refined[0], option)
        _, legacy, _ = options._reachable_refine(
            env, model(), (option,), start, use_voi=True, full_cost=False)
        self.assertGreater(legacy["tests"], 0)

    def test_evaluate_multi_life_selective_vs_reset_and_test_refusal(self):
        report = options.evaluate_multi("val", 1, 2, (0,), 3, 256, 2, 2)
        self.assertEqual(report["experiment"], "skill-life-multi")
        self.assertTrue(report["full_cost"])
        rows = {(row["agent"], row["phase"]): row for row in report["rows"]}
        for phase in range(6):
            for name in options.MULTI_AGENTS:
                row = rows[(name, phase)]
                self.assertEqual((row["replays"], row["test_observations"]), (0, 0))
                self.assertGreaterEqual(row["cpu_ms"], 0)
                if name != "given":
                    self.assertGreater(row["memory_pairs"], 0)
                self.assertEqual(len(row["rule_change"] or []), 2 if phase else 0)
        sel1, sel2 = rows[("selective", 1)], rows[("selective", 2)]
        self.assertEqual((sel1["invalidations"], sel1["relearned"], sel1["kept"]),
                         (1, 1, 1))
        self.assertEqual((sel2["invalidations"], sel2["relearned"], sel2["kept"]),
                         (0, 0, 2))
        self.assertEqual(rows[("selective", 5)]["total_invalidations"], 3)
        self.assertGreater(rows[("reset_all", 5)]["total_invalidations"],
                           rows[("selective", 5)]["total_invalidations"])
        self.assertGreaterEqual(rows[("reset_all", 5)]["total_invalidations"], 5)
        self.assertEqual(rows[("stale", 5)]["total_invalidations"], 0)
        self.assertLess(rows[("selective", 5)]["experiences"],
                        rows[("reset_all", 5)]["experiences"])
        self.assertLess(rows[("selective", 5)]["updates"],
                        rows[("reset_all", 5)]["updates"])
        self.assertEqual(rows[("stale", 5)]["total_invalidations"], 0)
        self.assertGreater(sel1["changed_solved"], rows[("stale", 1)]["changed_solved"])
        self.assertEqual(sel1["changed_solved"], 1.0)
        self.assertEqual(sel1["retained_solved"], 1.0)
        self.assertEqual(rows[("given", 1)]["changed_solved"], 1.0)
        self.assertTrue(rows[("given", 1)]["privileged"])
        self.assertFalse(sel1["privileged"])
        with self.assertRaises(ValueError):
            options.evaluate_multi("test", 1, 1, (0,), 3, 256, 2, 2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.json"
            code = options.main(["--experiment", "multi", "--split", "test",
                                 "--worlds", "1", "--tasks", "1", "--seeds", "0",
                                 "--experience", "256", "--train-tasks", "2",
                                 "--out", str(output)])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())

    def test_evaluate3_voi_reachable_misuse_and_selective_invalidation_refuse_test(self):
        report = options.evaluate3("val", 1, 2, (0,), 3, 256, 2, 2)
        discovery = report["condition_discovery"][0]
        self.assertFalse(discovery["test_state_reset"])
        self.assertGreater(discovery["voi_experiences"], 0)
        self.assertEqual(discovery["voi_updates"], discovery["voi_experiences"])
        self.assertGreater(discovery["voi_dropped_literals"], 0)
        self.assertLessEqual(discovery["voi_initiation_literals"],
                             discovery["option_initiation_literals"])
        self.assertFalse(any(row["harness_reset"]
                             for row in report["condition_results"] if not row["privileged"]))
        rows = {(row["agent"], row["family"]): row for row in report["condition_results"]}
        self.assertEqual(rows[("voi", "hazard")]["solved"], 1.0)
        self.assertLess(rows[("blind", "hazard")]["solved"], 1.0)
        self.assertEqual(rows[("blind", "hazard")]["experienced_steps"],
                         options.HAZARD_BUDGET * len(options.hazard_tasks("val", 0, 2)))
        self.assertGreater(rows[("blind", "hazard")]["experienced_steps"],
                           rows[("voi", "hazard")]["experienced_steps"])
        self.assertEqual(rows[("given", "hazard")]["solved"], 1.0)
        self.assertFalse(rows[("blind", "hazard")]["harness_reset"])
        invalidation = report["invalidation_discovery"][0]
        self.assertEqual((invalidation["selective_invalidations"],
                          invalidation["selective_relearned"],
                          invalidation["selective_kept"]), (1, 1, 1))
        self.assertEqual(invalidation["selective_skills_after"], 2)
        self.assertEqual((invalidation["reset_invalidations"],
                          invalidation["reset_relearned"]), (2, 2))
        self.assertGreater(invalidation["reset_experiences"],
                           invalidation["selective_experiences"])
        self.assertEqual(
            invalidation["reset_test_steps"],
            invalidation["selective_test_steps"]
            + options.SKILL_LENGTH * invalidation["reset_tests"])
        self.assertGreater(invalidation["reset_retraining_experiences"], 0)
        inv_rows = {row["agent"]: row for row in report["invalidation_results"]}
        self.assertFalse(any(row["harness_reset"]
                             for row in report["invalidation_results"]
                             if not row["privileged"]))
        self.assertEqual(inv_rows["selective"]["solved"], 1.0)
        self.assertEqual(inv_rows["selective"]["retention_solved"], 1.0)
        self.assertEqual(inv_rows["stale"]["solved"], 0.0)
        self.assertEqual(inv_rows["scratch"]["solved"], 0.0)
        self.assertEqual(inv_rows["given"]["solved"], 1.0)
        self.assertEqual(inv_rows["selective"]["kept"], 1)
        self.assertGreater(inv_rows["selective"]["experience_memory"], 0)
        with self.assertRaises(ValueError):
            options.evaluate3("test", 1, 1, (0,), 3, 256, 2, 2)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "out.json"
            code = options.main(["--experiment", "discovery3", "--split", "test",
                                 "--worlds", "1", "--tasks", "1", "--seeds", "0",
                                 "--experience", "256", "--train-tasks", "2",
                                 "--out", str(output)])
            self.assertEqual(code, 2)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
