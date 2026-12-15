"""I1 integrated-life environment and harness: mechanism, controls, refusal, pilot."""
from __future__ import annotations

import contextlib
import inspect
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lab import e5a_voi, i1_env, i1_life, skill_i0
from lab.e5a_voi import (AlwaysAgent, CHOOSE, CheapestOnceAgent, NeverAgent,
                         PrivilegedVoiAgent, ScriptedVoiAgent, ThresholdAgent)
from lab.i1_env import (C_TASKS, CompositeSession, InteractionSession, VOI_ACTIONS,
                        composite_success, composite_tasks, interaction_tasks)
from lab.i1_life import (FrozenVoi, RandomVoi, Resident, SelfAcquirer, _c_episode,
                         _observe_source, _replays, _transition_agent, _voi_agent,
                         evaluate_i1b, render_report_i1b, resolve_components)
from lab.skill_belief import TrackedContext
from lab.skill_agents import ModelAgent
from lab.skill_context import ContextAgent
from lab.skill_i0 import TrueRules


class I1EnvironmentTest(unittest.TestCase):
    def test_world_is_deterministic_with_hidden_changed_and_control_families(self):
        first, second = i1_env.world("val", 0), i1_env.world("val", 0)
        self.assertEqual(first, second)
        diff = [a != b for a, b in zip(first.rules.rules, first.changed.rules)]
        self.assertEqual(sum(diff), i1_env.CHANGED)
        self.assertIn(False, diff)
        stream = i1_env.knowledge_stream("val", 0)
        held = i1_env.heldout_pairs("val", 0)
        self.assertEqual(len(stream), i1_env.KNOWLEDGE)
        self.assertEqual(len(held), i1_env.HELDOUT)
        self.assertFalse(set(stream) & set(held))
        pool = i1_env.a_tasks("val", 0, 6, first.rules)
        self.assertEqual(i1_env.a_tasks("val", 0, 4, first.rules), pool[:4])
        self.assertEqual(len(i1_env.new_problem_tasks("val", 0, 2)), 2)
        self.assertNotEqual(first.rules, i1_env.new_problem_world("val", 0))
        for call in (lambda: i1_env.world("test", 0),
                     lambda: i1_env.knowledge_stream("test", 0),
                     lambda: i1_env.a_tasks("val", -1),
                     lambda: i1_env.composite_tasks("test", 0)):
            with self.assertRaises(ValueError):
                call()

    def test_marked_ceiling_observable_boundary_and_measured_replays(self):
        env = i1_env.world("val", 0)
        model = _transition_agent("resident", env, 0).model
        self.assertIsInstance(model, ContextAgent)
        self.assertIsInstance(model, TrackedContext)
        self.assertTrue(hasattr(model, "replays"))
        self.assertIsInstance(_transition_agent("overwrite", env, 0).model, ModelAgent)
        self.assertIsInstance(_transition_agent("ceiling", env, 0).model, TrueRules)
        self.assertIsInstance(_voi_agent("random", 0), RandomVoi)
        self.assertIsInstance(_voi_agent("always", 0), AlwaysAgent)
        self.assertIsInstance(_voi_agent("threshold", 0), ThresholdAgent)
        self.assertIsInstance(_voi_agent("cheapest_once", 0), CheapestOnceAgent)
        self.assertIsInstance(_voi_agent("scripted", 0), ScriptedVoiAgent)
        resident_voi = _voi_agent("resident", 0)
        self.assertIsInstance(resident_voi, e5a_voi.LearnedVoiAgent)
        self.assertFalse(hasattr(resident_voi, "set_episode"))
        self.assertFalse(hasattr(resident_voi, "set_reliabilities"))
        self.assertTrue(_voi_agent("scripted", 0).scripted)
        ceiling = _voi_agent("ceiling", 0)
        self.assertIsInstance(ceiling, PrivilegedVoiAgent)
        self.assertTrue(ceiling.privileged)
        self.assertEqual(list(inspect.signature(skill_i0.I0Agent.observe).parameters),
                         ["self", "item", "op", "result"])
        self.assertEqual(list(inspect.signature(FrozenVoi.observe).parameters),
                         ["self", "reward", "done"])
        self.assertEqual(list(inspect.signature(RandomVoi.act).parameters),
                         ["self", "observation"])
        agent = _transition_agent("resident", env, 0)
        pairs = i1_env.knowledge_stream("val", 0, 2)
        (item1, op1), (item2, op2) = pairs
        r1, r2 = env.apply(item1, op1), env.apply(item2, op2)
        agent.observe(item1, op1, r1)
        agent.observe(item2, op2, r2)
        agent.observe(item1, op1, tuple(1 - bit for bit in r1))  # new context
        agent.observe(item2, op2, r2)  # also explained by old context
        agent.observe(item1, op1, r1)  # switch back -> replays observations
        self.assertGreater(_replays(agent), 0)
        self.assertGreater(agent.model.replays, 0)

    def test_composite_balanced_hidden_and_prior_majority_control(self):
        tasks = composite_tasks("val", 0, 8)
        self.assertEqual(len(tasks), 8)
        hidden = [task.episode.hidden for task in tasks]
        self.assertEqual(hidden.count(0), 4)
        self.assertEqual(hidden.count(1), 4)

        def run(task, choose, plan):
            session = CompositeSession(task)
            if choose is not None:
                session.step(CHOOSE + choose)
            if plan:
                planner = skill_i0.I0Agent(TrueRules(task.world), 0)
                planner.start_task()
                item, actions, ticks = task.transition.start, 0, 0
                while (item != task.transition.goal
                       and actions < skill_i0.TASK_ACTIONS
                       and ticks < skill_i0.TASK_TICKS
                       and not session._done):
                    op = planner.decide(item, task.transition.goal)
                    if op is not None:
                        session.step(VOI_ACTIONS + op)
                        item = task.world.apply(item, op)
                        actions += 1
                    ticks += 1
            return composite_success(task, session)

        # Prior-majority A-only (fixed object 0 + transition planning) on the balanced sample.
        a_only = {task.episode.hidden: run(task, 0, True) for task in tasks}
        self.assertTrue(all(run(task, 0, True) for task in tasks
                            if task.episode.hidden == 0))
        self.assertFalse(any(run(task, 0, True) for task in tasks
                             if task.episode.hidden == 1))
        # B-only (correct hidden object choice but no transition planning) fails both hidden values.
        self.assertFalse(any(run(task, task.episode.hidden, False) for task in tasks))
        # Combined succeeds on both hidden values and observations expose no hidden object.
        self.assertTrue(all(run(task, task.episode.hidden, True) for task in tasks))
        session = CompositeSession(tasks[0])
        observation = session.observation()
        self.assertEqual(len(observation), 4)
        self.assertEqual(len(observation[1]), e5a_voi.OBSERVATION_SIZE)
        self.assertFalse(hasattr(session, "hidden"))
        self.assertIn("conjunction", CompositeSession.__doc__)
        self.assertEqual(len(a_only), 2)


class I1LifeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = i1_life.evaluate("val", worlds=1, seeds=(0,),
                                      variants=i1_life.VARIANTS)
        cls.rows = {row["variant"]: row for row in cls.report["rows"]}

    def test_report_counters_memory_controls_and_range(self):
        self.assertEqual(len(self.report["rows"]), len(i1_life.VARIANTS))
        self.assertEqual(len(self.report["summary"]), len(i1_life.VARIANTS))
        self.assertEqual(set(self.report["settings"]),
                         {"knowledge", "heldout", "a_tasks", "a_assess", "depth",
                          "b_episodes", "b_assess", "voi_block", "task_actions",
                          "task_ticks"})
        for name, row in self.rows.items():
            self.assertEqual(row["variant"], name)
            self.assertEqual(row["privileged"], name == "ceiling")
            self.assertEqual(row["scripted"], name == "scripted")
            self.assertEqual(row["stages_run"], ["stage1", "stage2", "stage3"])
            self.assertGreaterEqual(row["replays"], 0)
            for stage in ("stage1", "stage2", "stage3"):
                self.assertIn(stage, row)
                self.assertGreaterEqual(row[stage]["lived"], 0)
                self.assertGreaterEqual(row[stage]["delivered"], row[stage]["updates"])
                self.assertGreaterEqual(row[stage]["replays"], 0)
                self.assertGreaterEqual(row[stage]["cpu_us"], 0.0)
            for key in ("predictions", "replays", "updates", "delivered", "lived"):
                self.assertIn(key, row["stage1"])
                self.assertIn(key, row["stage2"])
            self.assertEqual(row["stage2"]["assess_tasks"], i1_env.A_ASSESS)
            self.assertIn("assess_after_hits", row["stage2"])
            self.assertIn("assess_fresh_hits", row["stage2"])
            for key in ("contexts", "observations", "rules", "log"):
                self.assertIn(key, row["memory"]["transition"])
            for key in ("counts", "memory_size"):
                self.assertIn(key, row["memory"]["voi"])
            for key in ("success", "net", "info_cost", "probes", "unnecessary_probes",
                        "experiences", "updates", "timeouts", "curve",
                        "curve_early_success", "curve_late_success"):
                self.assertIn(key, row["stage3"])
            self.assertEqual(len(row["stage3"]["curve"]),
                             (i1_env.B_EPISODES + i1_life.VOI_BLOCK - 1)
                             // i1_life.VOI_BLOCK)
            self.assertIsInstance(row["stage3"]["experiences"], int)
            self.assertIsInstance(row["stage3"]["updates"], int)
            a, b = row["stage2"], row["stage3"]
            self.assertTrue(0.0 <= a["assess_after"] <= 1.0)
            self.assertTrue(0.0 <= a["assess_fresh"] <= 1.0)
            self.assertTrue(0.0 <= b["success"] <= 1.0)
            self.assertTrue(0.0 <= b["assess_success_after"] <= 1.0)
            self.assertTrue(0.0 <= b["assess_success_fresh"] <= 1.0)
        for name in ("resident", "overwrite", "no_voi", "always", "threshold",
                     "cheapest_once", "scripted"):
            self.assertEqual(self.rows[name]["stage1"]["delivered"], i1_env.KNOWLEDGE)
            self.assertEqual(self.rows[name]["stage1"]["lived"], i1_env.KNOWLEDGE)
        self.assertEqual(self.rows["scratch"]["stage1"]["delivered"], 0)
        self.assertEqual(self.rows["random"]["stage1"]["updates"], 0)
        self.assertEqual(self.rows["ceiling"]["stage1"]["knowledge_accuracy"], 1.0)
        self.assertEqual(self.rows["ceiling"]["stage2"]["solved_rate"], 1.0)
        self.assertEqual(self.rows["ceiling"]["stage2"]["assess_after"], 1.0)
        self.assertEqual(self.rows["ceiling"]["stage3"]["success"], 1.0)
        self.assertLess(self.rows["random"]["stage2"]["solved_rate"], 1.0)
        self.assertLess(self.rows["random"]["stage3"]["success"],
                        self.rows["ceiling"]["stage3"]["success"])
        self.assertGreater(self.rows["resident"]["stage3"]["updates"], 0)

    def test_one_resident_object_passes_through_all_stages(self):
        seen, originals = [], (i1_life._stage1, i1_life._stage2, i1_life._stage3)

        def wrap(original):
            def inner(resident, *args, **kwargs):
                seen.append(resident)
                return original(resident, *args, **kwargs)
            return inner

        with patch.object(i1_life, "_stage1", wrap(originals[0])), \
                patch.object(i1_life, "_stage2", wrap(originals[1])), \
                patch.object(i1_life, "_stage3", wrap(originals[2])):
            report = i1_life.evaluate("val", 1, seeds=(0,), variants=("resident",))
        self.assertEqual(len(seen), 3)
        self.assertIs(seen[0], seen[1])
        self.assertIs(seen[1], seen[2])
        self.assertIsInstance(seen[0], Resident)
        self.assertEqual(seen[0].stages, ["stage1", "stage2", "stage3"])
        row = report["rows"][0]
        self.assertEqual(set(row["memory"]), {"transition", "voi"})
        self.assertEqual(row["stages_run"], ["stage1", "stage2", "stage3"])

    def test_cli_refuses_test_and_render_reads_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = i1_life.main(["--split", "test", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            with self.assertRaises(ValueError):
                i1_life.evaluate("test", 1, seeds=(0,))
            with self.assertRaises(ValueError):
                i1_life.evaluate("val", 1, seeds=(0,), variants=("unknown",))
            accepted = Path(tmp) / "val.json"
            code = i1_life.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                                 "--variants", "random", "--out", str(accepted)])
            self.assertEqual(code, 0)
            report = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["worlds"]), ("val", 1))
            self.assertEqual(len(report["rows"]), 1)
            text = i1_life.render_report(report)
            self.assertIn("random", text)
            self.assertNotIn("pending", text)


class I1PilotTest(unittest.TestCase):
    def test_val_pilot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "i1-val.json"
            code = i1_life.main([
                "--split", "val", "--worlds", "5", "--seeds", "0,1,2",
                "--variants", ",".join(i1_life.VARIANTS),
                "--commit", "unknown", "--dirty", "yes",
                "--image", "python:3.13.18-slim", "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]), 5 * 3 * len(i1_life.VARIANTS))
            self.assertEqual(len(report["summary"]), 3 * len(i1_life.VARIANTS))
            text = i1_life.render_report(report)
            print("\n" + text)
            self.assertNotIn("pending", text)
            for marker in ("B_net", "B_unnec", "B_timeouts", "B_curve",
                           "A_life_worlds", "k_pred", "A_pred"):
                self.assertIn(marker, text)
            ceiling = [row for row in report["summary"] if row["variant"] == "ceiling"]
            random_row = [row for row in report["summary"] if row["variant"] == "random"]
            self.assertTrue(all(row["stage2"]["solved_rate"] == 1.0
                                and row["stage3"]["success"] == 1.0
                                for row in ceiling))
            self.assertTrue(all(row["stage3"]["success"] < 1.0 for row in random_row))
            scripted = [row for row in report["summary"] if row["variant"] == "scripted"]
            self.assertTrue(all(row["scripted"] for row in scripted))


class I1bTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate_i1b("val", worlds=1, seeds=(0,),
                                  variants=("delivered", "self"))
        cls.rows = {row["variant"]: row for row in cls.report["rows"]}

    def test_self_acquisition_counts_own_vs_delivered(self):
        delivered, own = self.rows["delivered"], self.rows["self"]
        self.assertEqual(delivered["stage1"]["own"], 0)
        self.assertEqual(delivered["stage1"]["delivered"], i1_env.KNOWLEDGE)
        self.assertEqual(own["stage1"]["own"], i1_env.KNOWLEDGE)
        self.assertEqual(own["stage1"]["delivered"], 0)
        self.assertEqual(own["stage1"]["lived"], i1_env.KNOWLEDGE)
        self.assertGreater(own["stage1"]["updates"], 0)
        self.assertGreaterEqual(own["stage1"]["predictions"], i1_env.HELDOUT)
        self.assertGreater(own["memory"]["transition"]["observations"], 0)
        for name in ("delivered", "self"):
            self.assertGreater(self.rows[name]["stage2"]["own"], 0)
            self.assertEqual(self.rows[name]["stage2"]["delivered"], 0)
        agent = _transition_agent("self", i1_env.world("val", 0), 0)
        env = i1_env.world("val", 0)
        (item0, op0), (item1, op1) = i1_env.knowledge_stream("val", 0, 2)
        _observe_source(agent, item0, op0, env.apply(item0, op0), "own")
        self.assertEqual(agent.stats["own"], 1)
        self.assertEqual(agent.stats["delivered"], 0)
        _observe_source(agent, item1, op1, env.apply(item1, op1), "delivered")
        self.assertEqual((agent.stats["own"], agent.stats["delivered"]), (1, 1))
        resident = Resident("self", env, 0)
        self.assertIsInstance(resident.acquirer, SelfAcquirer)
        self.assertFalse(hasattr(resident.acquirer, "model"))
        meter = []
        i1_life._self_acquire(resident, env, 8,
                              i1_env.knowledge_stream("val", 0, 1)[0][0], meter)
        self.assertEqual(resident.transition.stats["own"], 8)
        self.assertEqual(resident.transition.stats["delivered"], 0)
        self.assertEqual(resident.transition.stats["lived"], 8)
        self.assertEqual(len(meter), 8)
        self.assertGreater(len(resident.acquirer.memory), 0)

    def test_interaction_requires_coupled_a_and_b_and_disjoint_pools(self):
        tasks = interaction_tasks("val", 0, C_TASKS)
        hidden = [task.episode.hidden for task in tasks]
        self.assertEqual(hidden.count(0), C_TASKS // 2)
        self.assertEqual(hidden.count(1), C_TASKS // 2)
        self.assertEqual([task.flip() for task in tasks].count(0), C_TASKS // 2)
        self.assertEqual([task.flip() for task in tasks].count(1), C_TASKS // 2)
        self.assertTrue(all(task.start != task.target() for task in tasks))
        env = tasks[0].world
        pool = i1_env.a_tasks("val", 0, i1_life.A_TASKS + i1_life.A_ASSESS, env.rules)
        jump = i1_life.A_TASKS + i1_life.A_ASSESS
        conj = i1_env.composite_tasks("val", 0, C_TASKS, offset=jump)
        inter = interaction_tasks("val", 0, C_TASKS, offset=jump + C_TASKS)
        stage2 = {(task.start, task.goal) for task in pool}
        conj_set = {(task.transition.start, task.transition.goal) for task in conj}
        inter_set = {(task.transition.start, task.transition.goal) for task in inter}
        self.assertFalse(stage2 & conj_set)
        self.assertFalse(stage2 & inter_set)
        self.assertFalse(conj_set & inter_set)
        plain = InteractionSession(tasks[0])
        self.assertEqual(len(plain.observation()), 4)
        self.assertFalse(hasattr(plain, "hidden"))
        self.assertIn("interaction", InteractionSession.__doc__.lower())

        def run(policy, choice, plan):
            a = skill_i0.I0Agent(TrueRules(env), 0) if plan != "none" else None
            voi = PrivilegedVoiAgent()
            return [_c_episode(task, "interaction", a, voi, choice, plan)
                    for task in policy]

        a_only = run(tasks, "fixed0", "goal_only")
        self.assertEqual(sum(row["success"] for row in a_only if row["flip"] == 1), 0)
        self.assertGreater(sum(row["success"] for row in a_only), 0)
        b_only = run(tasks, "oracle", "none")
        self.assertEqual(sum(row["success"] for row in b_only), 0)
        self.assertTrue(all(row["abandoned"] == 1 and row["finished"] == 0
                            for row in b_only))
        independent = run(tasks, "oracle", "goal_only")
        self.assertEqual(sum(row["success"] for row in independent
                             if row["flip"] == 1), 0)
        self.assertGreater(sum(row["success"] for row in independent), 0)
        coupled = run(tasks, "oracle", "target")
        self.assertEqual(sum(row["success"] for row in coupled), len(tasks))
        for result in coupled:
            self.assertGreater(result["ticks"], result["voi_ticks"])
            self.assertGreater(result["nodes"], 0)
            self.assertTrue(result["finished"])
        for task in tasks[:2]:
            session = InteractionSession(task)
            observation = session.observation()
            self.assertEqual(len(observation), 4)
            self.assertEqual(len(observation[1]), e5a_voi.OBSERVATION_SIZE)
            self.assertFalse(hasattr(session, "hidden"))

    def test_stage4_controls_ranges_and_counters(self):
        for name in ("delivered", "self"):
            row = self.rows[name]
            self.assertEqual(row["stages_run"],
                             ["stage1", "stage2", "stage3", "stage4"])
            for family in ("conjunction", "interaction"):
                block = row["stage4"][family]
                self.assertEqual(block["controls"]["ceiling"]["success"], 1.0)
                self.assertEqual(block["controls"]["b_only"]["success"], 0.0)
                self.assertEqual(block["controls"]["b_only"]["finished"], 0)
                self.assertGreater(block["controls"]["b_only"]["abandoned"], 0)
                for policy in ("a_only", "both_independent", "scratch", "ceiling"):
                    self.assertIn(policy, block["controls"])
                    self.assertGreaterEqual(block["controls"][policy]["tasks"], 1)
                res = block["resident"]
                self.assertGreater(res["tasks"], 0)
                self.assertGreater(res["ticks"], 0)
                self.assertGreater(res["transitions"], 0)
                self.assertGreater(res["cpu_us"], 0.0)
                self.assertGreater(res["nodes"], 0)
                self.assertGreater(res["own"], 0)
                self.assertEqual(res["delivered"], 0)
                self.assertEqual(res["updates"], 0)
                if family == "interaction":
                    self.assertEqual(block["controls"]["a_only"]["flip1_success"], 0.0)
                    self.assertEqual(
                        block["controls"]["both_independent"]["flip1_success"], 0.0)
        interaction = self.rows["self"]["stage4"]["interaction"]["resident"]
        self.assertLessEqual(interaction["success"], 1.0)
        self.assertGreaterEqual(interaction["success"], 0.0)

        calls = []
        original = i1_life._stage4_policies

        def spy(resident, env, seed):
            policies = original(resident, env, seed)
            calls.append(policies)
            return policies

        with patch.object(i1_life, "_stage4_policies", spy):
            evaluate_i1b("val", 1, seeds=(0,), variants=("delivered",))
        self.assertEqual(len(calls), 2)
        self.assertIsNot(calls[0]["scratch"]["a"], calls[1]["scratch"]["a"])
        self.assertIsNot(calls[0]["both_independent"]["a"],
                         calls[1]["both_independent"]["a"])

    def test_i1b_one_resident_object_through_stage4(self):
        seen = []
        originals = (i1_life._stage1, i1_life._stage2, i1_life._stage3, i1_life._stage4)

        def wrap(original):
            def inner(resident, *args, **kwargs):
                seen.append(resident)
                return original(resident, *args, **kwargs)
            return inner

        with patch.object(i1_life, "_stage1", wrap(originals[0])), \
                patch.object(i1_life, "_stage2", wrap(originals[1])), \
                patch.object(i1_life, "_stage3", wrap(originals[2])), \
                patch.object(i1_life, "_stage4", wrap(originals[3])):
            report = evaluate_i1b("val", 1, seeds=(0,), variants=("delivered",))
        self.assertEqual(len(seen), 4)
        self.assertTrue(all(item is seen[0] for item in seen))
        self.assertIsInstance(seen[0], Resident)
        self.assertEqual(seen[0].stages, ["stage1", "stage2", "stage3", "stage4"])
        self.assertEqual(report["rows"][0]["stages_run"],
                         ["stage1", "stage2", "stage3", "stage4"])

    def test_ablation_interface_and_test_refusal(self):
        self.assertEqual(resolve_components(), frozenset({"context", "voi"}))
        self.assertIsInstance(_transition_agent("delivered", i1_env.world("val", 0), 0,
                                                ("context",)).model, TrackedContext)
        self.assertIsInstance(_transition_agent("delivered", i1_env.world("val", 0), 0,
                                                ("voi",)).model, ModelAgent)
        self.assertIsInstance(_voi_agent("delivered", 0, ("context",)), NeverAgent)
        self.assertIsInstance(_voi_agent("delivered", 0, ("voi",)),
                              e5a_voi.LearnedVoiAgent)
        for bad in (("sf",), ("latent_cause",), ("discovered_skills",), ("unknown",)):
            with self.assertRaises(ValueError):
                resolve_components(bad)
        calls = []
        original = i1_life._voi_agent

        def spy(name, seed, components=None):
            calls.append((name, seed, components))
            return original(name, seed, components)

        with patch.object(i1_life, "_voi_agent", spy):
            report = evaluate_i1b("val", 1, seeds=(0,),
                                  variants=("delivered", "ceiling"),
                                  components=("context",))
        delivered_calls = [call for call in calls if call[0] == "delivered"]
        self.assertGreaterEqual(len(delivered_calls), 2)
        self.assertTrue(all(call[2] == frozenset({"context"})
                            for call in delivered_calls))
        self.assertTrue(all(row["privileged"] for row in report["rows"]
                            if row["variant"] == "ceiling"))
        self.assertTrue(all(row["stage3"]["assess_success_fresh"] == 0.7
                            for row in report["rows"] if row["variant"] == "delivered"))
        with self.assertRaises(ValueError):
            evaluate_i1b("test", 1, seeds=(0,), variants=("delivered",))
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = i1_life.main(["--suite", "i1b", "--split", "test",
                                     "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            accepted = Path(tmp) / "i1b.json"
            code = i1_life.main(["--suite", "i1b", "--split", "val", "--worlds", "1",
                                 "--seeds", "0", "--variants", "random",
                                 "--out", str(accepted)])
            self.assertEqual(code, 0)
            report = json.loads(accepted.read_text(encoding="utf-8"))
            text = render_report_i1b(report)
            self.assertNotIn("pending", text)


class I1bPilotTest(unittest.TestCase):
    def test_val_i1b_pilot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "i1b-val.json"
            code = i1_life.main([
                "--suite", "i1b", "--split", "val", "--worlds", "5", "--seeds", "0,1,2",
                "--variants", ",".join(i1_life.VARIANTS_I1B),
                "--commit", "unknown", "--dirty", "yes",
                "--image", "python:3.13.18-slim", "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]),
                             5 * 3 * len(i1_life.VARIANTS_I1B))
            self.assertEqual(len(report["summary"]),
                             3 * len(i1_life.VARIANTS_I1B))
            text = render_report_i1b(report)
            print("\n" + text)
            self.assertNotIn("pending", text)
            for marker in ("k_own", "k_del", "family", "policy", "f0", "f1",
                           "aband", "own", "both_independent", "interaction",
                           "conjunction"):
                self.assertIn(marker, text)
            ceiling = [row for row in report["summary"] if row["variant"] == "ceiling"]
            self.assertTrue(all(row["stage2"]["solved_rate"] == 1.0
                                and row["stage3"]["success"] == 1.0
                                for row in ceiling))
            self.assertTrue(all(row["stage1"]["own"] == i1_env.KNOWLEDGE
                                and row["stage1"]["delivered"] == 0
                                for row in report["summary"] if row["variant"] == "self"))
            self.assertTrue(all(row["stage1"]["own"] == 0
                                and row["stage1"]["delivered"] == i1_env.KNOWLEDGE
                                for row in report["summary"]
                                if row["variant"] == "delivered"))
