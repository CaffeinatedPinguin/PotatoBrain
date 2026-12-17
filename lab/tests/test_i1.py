"""I1 integrated-life environment and harness: mechanism, controls, refusal, pilot."""
from __future__ import annotations

import atexit
import contextlib
import inspect
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lab import e5a_voi, i1_env, i1_life, skill_i0
from lab.e5a_voi import (AlwaysAgent, CHOOSE, CheapestOnceAgent, LearnedVoiAgent,
                         ModelVoiAgent, NeverAgent, PrivilegedVoiAgent, ScriptedVoiAgent,
                         ThresholdAgent)
from lab.i1_env import (C_TASKS, CompositeSession, InteractionSession, VOI_ACTIONS,
                        composite_success, composite_tasks, interaction_tasks)
from lab.i1_life import (CHANGE_TARGET, DIAGNOSTIC_CAUSES, NEW_CHUNKS, NEW_LEARN,
                         NEW_TARGET, FrozenVoi, GapVoiAcquirer, I1C_COMPONENTS,
                         I1D_VARIANTS, I1E_AGENTS, I1E_VARIANTS, MappingLearner,
                         RandomExplorer, RandomVoi, Resident, SelfAcquirer,
                         SkillI0Agent, VARIANTS_I1C, VARIANTS_I1R, _SFNeedSource,
                         _c_episode, _continuity, _i1d_resident, _i1e_resident,
                         _i1e_signature, _learn_skills_stage, _observe_source,
                         _observation_hash, _play_task_source, _reverse, _replays,
                         _stage4_r2, _stage5, _stage6, _transition_agent,
                         _verify_reachable_skills,
                         _voi_agent, evaluate_i1b, evaluate_i1c, evaluate_i1d,
                         evaluate_i1e, evaluate_i1r, render_report_i1b,
                         render_report_i1c, render_report_i1d, render_report_i1e,
                         render_report_i1r, resolve_components)
from lab.skill_belief import BeliefAgent, TrackedContext
from lab.skill_agents import ModelAgent
from lab.skill_context import ContextAgent
from lab.skill_i0 import I0Agent, TrueRules
from lab.skill_latent import LatentCauseAgent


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
        self.assertFalse(hasattr(resident.acquirer, "memory"))
        self.assertIs(resident.acquirer.transition, resident.transition)
        start = i1_env.knowledge_stream("val", 0, 1)[0][0]
        meter = []
        i1_life._self_acquire(resident, env, 8, start, meter)
        self.assertEqual(resident.transition.stats["own"], 8)
        self.assertEqual(resident.transition.stats["delivered"], 0)
        self.assertEqual(resident.transition.stats["lived"], 8)
        self.assertEqual(len(meter), 8)
        self.assertGreater(len(resident.acquirer.known(start)), 0)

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
        for bad in (("sf",), ("discovered_skills",), ("unknown",),
                    ("consequence",), ("context", "latent_cause")):
            with self.assertRaises(ValueError):
                resolve_components(bad)
        self.assertIn("latent_cause", resolve_components(("voi", "latent_cause")))
        self.assertIsInstance(_transition_agent("base", i1_env.world("val", 0), 0,
                                                ("voi", "latent_cause")).model,
                              LatentCauseAgent)
        self.assertIsInstance(_transition_agent("belief", i1_env.world("val", 0), 0,
                                                ("voi", "belief")).model, BeliefAgent)
        self.assertIsInstance(_voi_agent("base_voi_latent_consequence", 0,
                                         ("voi", "latent_cause", "consequence")),
                              ModelVoiAgent)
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


class I1rTest(unittest.TestCase):
    def test_shared_transition_memory_and_gap_voi_acquirer(self):
        env = i1_env.world("val", 0)
        resident = Resident("current", env, 0, I1C_COMPONENTS["current"])
        item, op = i1_env.knowledge_stream("val", 0, 1)[0]
        result = env.apply(item, op)
        _observe_source(resident.transition, item, op, result, "own")
        self.assertFalse(hasattr(resident.acquirer, "memory"))
        self.assertEqual(resident.acquirer.known(item).get(op), result)
        _observe_source(resident.transition, item, op, result, "own")
        self.assertNotIn("memory", resident.acquirer.__dict__)
        # Gap VOI uses e5a_voi._voi_gain and chooses a valid missing pair.
        gap = GapVoiAcquirer(0, resident.transition)
        calls = []
        original = e5a_voi._voi_gain
        def spy(*args):
            calls.append(args)
            return original(*args)
        with patch.object(i1_life.e5a_voi, "_voi_gain", spy):
            choice = gap.choose(item)
        self.assertIn(choice, range(i1_life.OPS))
        self.assertGreater(len(calls), 0)
        self.assertFalse(hasattr(gap, "memory"))
        explore = RandomExplorer(0, resident.transition)
        self.assertIn(explore.choose(item), range(i1_life.OPS))

    def test_mapping_learner_and_discover_episode_without_delivered_rule(self):
        learner = MappingLearner()
        for inferred, flip in ((0, 0), (1, 0), (0, 1), (1, 1)):
            required = inferred ^ flip
            chosen = learner.choose(inferred, flip)
            learner.observe(inferred, flip, chosen, int(chosen == required))
        self.assertEqual(learner.best(), "xor_flip")
        self.assertEqual(learner.choose(0, 1), 1)
        self.assertEqual(learner.choose(1, 0), 1)
        self.assertEqual(learner.choose(1, 1), 0)
        snapshot = learner.snapshot()
        self.assertEqual(snapshot["best"], "xor_flip")
        self.assertGreaterEqual(snapshot["correct"]["xor_flip"],
                               max(v for k, v in snapshot["correct"].items()
                                   if k != "xor_flip"))
        env = i1_env.world("val", 0)
        tasks = interaction_tasks("val", 0, C_TASKS)
        flip_task = next(task for task in tasks if task.flip() == 1)
        row = _c_episode(flip_task, "interaction", I0Agent(TrueRules(env), 0),
                         PrivilegedVoiAgent(), "voi", "target", learn=False,
                         mapping_learner=learner)
        self.assertEqual(row["success"], 1)
        self.assertEqual(row["mapped"], row["inferred"] ^ row["flip"])
        self.assertEqual(row["mapped"], 1 - row["inferred"])
        # Without a pre-learned learner, the delivered rule is not used: choose() default inferred.
        fresh_learner = MappingLearner()
        self.assertEqual(fresh_learner.choose(0, 1), 0)

    def test_fresh_learning_control_and_stage4_r2_policies(self):
        env = i1_env.world("val", 0)
        tasks = interaction_tasks("val", 0, C_TASKS)
        task = tasks[0]
        frozen = I0Agent(ModelAgent(0), 0)
        _c_episode(task, "interaction", frozen, LearnedVoiAgent(0), "voi", "target",
                   learn=False)
        self.assertEqual(frozen.stats["updates"], 0)
        self.assertEqual(len(getattr(frozen.model, "_results", {})), 0)
        learner_a = I0Agent(ModelAgent(0), 0)
        out = _c_episode(task, "interaction", learner_a, LearnedVoiAgent(0), "voi",
                         "target", learn=True)
        self.assertGreater(learner_a.stats["lived"], 0)
        self.assertGreater(len(getattr(learner_a.model, "_results", {})), 0)
        resident = Resident("current", env, 0, I1C_COMPONENTS["current"])
        stage = _stage4_r2(resident, env, "val", 0, 0)
        self.assertEqual(stage["tasks"], C_TASKS)
        self.assertTrue({
            "resident_delivered", "resident_discover", "both_independent",
            "fresh_learning_delivered", "fresh_learning_discover", "ceiling",
        } <= set(stage["policies"]))
        self.assertIn("mapping", stage["policies"]["resident_discover"])
        self.assertIn("mapping", stage["policies"]["fresh_learning_discover"])
        self.assertNotIn("mapping", stage["policies"]["resident_delivered"])
        self.assertEqual(stage["policies"]["ceiling"]["success"], 1.0)
        self.assertEqual(stage["policies"]["fresh_learning_delivered"]["success"]
                         <= 1.0, True)
        self.assertEqual(out["delivered"], 0)

    def test_evaluate_i1r_report_and_test_refusal(self):
        report = evaluate_i1r("val", worlds=1, seeds=(0,),
                              variants=("self", "explore", "gap_voi"))
        self.assertEqual(len(report["rows"]), 3)
        self.assertEqual(len(report["summary"]), 3)
        self.assertTrue(all(row["continuity"]["ok"] for row in report["rows"]))
        self.assertTrue(all(row["stage5"]["delivered"] == 0
                            and row["stage6"]["delivered"] == 0
                            for row in report["rows"]))
        self.assertTrue(all("stage4_r2" in row["stages_run"] for row in report["rows"]))
        text = render_report_i1r(report)
        self.assertNotIn("pending", text)
        for marker in ("resident_discover", "fresh_learning_discover",
                       "best_mapping", "det_after", "ch_chg"):
            self.assertIn(marker, text)
        with self.assertRaises(ValueError):
            evaluate_i1r("test", 1, seeds=(0,))
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = i1_life.main(["--suite", "i1r", "--split", "test",
                                     "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())


class I1rPilotTest(unittest.TestCase):
    def test_val_i1r_pilot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "i1r-val.json"
            code = i1_life.main([
                "--suite", "i1r", "--split", "val", "--worlds", "3", "--seeds", "0,1,2",
                "--variants", ",".join(VARIANTS_I1R),
                "--commit", "unknown", "--dirty", "yes",
                "--image", "python:3.13.18-slim", "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]),
                             3 * 3 * len(VARIANTS_I1R))
            self.assertEqual(len(report["summary"]),
                             3 * len(VARIANTS_I1R))
            text = render_report_i1r(report)
            self.assertNotIn("pending", text)
            self.assertTrue(all(row["continuity"]["ok"] for row in report["rows"]))
            self.assertTrue(all(row["stage5"]["delivered"] == 0
                                and row["stage6"]["delivered"] == 0
                                for row in report["rows"]))
            ceiling = [row["stage4_r2"]["policies"]["ceiling"]
                       for row in report["rows"]]
            self.assertTrue(all(policy["success"] == 1.0 for policy in ceiling))
            self.assertTrue(all(row["stage4_r2"]["policies"]["resident_discover"]["success"]
                                <= 1.0 for row in report["rows"]))


class I1cTest(unittest.TestCase):
    def test_stage5_partial_change_is_self_observed_and_measured(self):
        env = i1_env.world("val", 0)
        resident = Resident("base_voi", env, 0, I1C_COMPONENTS["base_voi"])
        for item, op in i1_env.knowledge_stream("val", 0):
            _observe_source(resident.transition, item, op, env.apply(item, op), "own")
        probes = i1_env.heldout_pairs("val", 0, i1_life.CHANGE_PROBES)
        before = resident.transition.stats["lived"]
        out = _stage5(resident, env, "val", 0, 0, probes)
        self.assertEqual(resident.stages, ["stage5"])
        self.assertGreater(out["unchanged_pairs"], 0)
        self.assertGreater(out["changed_pairs"], 0)
        self.assertGreater(out["experiences"], 0)
        self.assertEqual(out["own"], out["experiences"])
        self.assertEqual(out["delivered"], 0)
        self.assertGreater(out["updates"], 0)
        self.assertEqual(out["fresh_experiences"], out["experiences"])
        self.assertEqual(resident.transition.stats["lived"] - before, out["experiences"])
        self.assertEqual(len(out["curve"]), i1_life.CHANGE_TASKS + 1)
        recovery = out["recovery_experiences"]
        if recovery is not None:
            hit = next(e for e in out["curve"] if e["experiences"] == recovery)
            self.assertGreaterEqual(hit["changed_accuracy"], CHANGE_TARGET)
            self.assertTrue(all(e["changed_accuracy"] is None
                                or e["changed_accuracy"] < CHANGE_TARGET
                                for e in out["curve"] if e["experiences"] < recovery))
        self.assertTrue(0.0 <= out["fresh_unchanged_accuracy"] <= 1.0)
        self.assertTrue(0.0 <= out["fresh_changed_accuracy"] <= 1.0)

        # The ceiling follows the marked changed rules and solves both probe sets.
        ceiling = Resident("ceiling", env, 0, I1C_COMPONENTS["ceiling"])
        c_out = _stage5(ceiling, env, "val", 0, 0, probes)
        self.assertEqual(c_out["unchanged_accuracy"], 1.0)
        self.assertEqual(c_out["changed_accuracy"], 1.0)

    def test_stage6_detour_is_self_observed_with_fresh_controls(self):
        env = i1_env.world("val", 0)
        detour = i1_env.new_problem_world("val", 0)
        resident = Resident("base", env, 0, I1C_COMPONENTS["base"])
        probes = i1_env.heldout_pairs("val", 0, i1_life.CHANGE_PROBES)
        changed = [pair for pair in probes
                   if env.rules.apply(*pair) != env.changed.apply(*pair)]
        before = resident.transition.stats["lived"]
        out = _stage6(resident, env, "val", 0, 0, probes, changed)
        self.assertEqual(resident.stages, ["stage6"])
        self.assertEqual(out["new_experiences"], NEW_LEARN)
        self.assertEqual(out["experiences"], NEW_LEARN)
        self.assertEqual(out["own"], NEW_LEARN)
        self.assertEqual(out["delivered"], 0)
        self.assertEqual(resident.transition.stats["lived"] - before, NEW_LEARN)
        self.assertEqual([e["experiences"] for e in out["curve"]], list(NEW_CHUNKS))
        self.assertEqual(out["ceiling_solved_rate"], 1.0)
        self.assertTrue(0.0 <= out["after_solved_rate"] <= 1.0)
        self.assertTrue(0.0 <= out["fresh_solved_rate"] <= 1.0)
        self.assertTrue(0.0 <= out["scratch_solved_rate"] <= 1.0)
        # Every stored transition observed by the fresh model comes from the detour world.
        stored = resident.transition.model._results
        self.assertGreater(sum(len(v) for v in stored.values()), 0)
        for op, results in stored.items():
            for item, result in results.items():
                self.assertEqual(result, detour.apply(item, op))
        if out["after_recovery_experiences"] is not None:
            hit = next(e for e in out["curve"]
                       if e["experiences"] == out["after_recovery_experiences"])
            self.assertGreaterEqual(hit["after_rate"], NEW_TARGET)
        if out["fresh_recovery_experiences"] is not None:
            hit = next(e for e in out["curve"]
                       if e["experiences"] == out["fresh_recovery_experiences"])
            self.assertGreaterEqual(hit["fresh_rate"], NEW_TARGET)

    def test_save_restore_continuity_and_learning_mechanism(self):
        env = i1_env.world("val", 0)
        resident = Resident("base_voi_latent", env, 0, I1C_COMPONENTS["base_voi_latent"])
        for item, op in i1_env.knowledge_stream("val", 0, 8):
            _observe_source(resident.transition, item, op, env.apply(item, op), "own")
        detour = i1_env.new_problem_world("val", 0)
        tasks = i1_env.new_problem_tasks("val", 0, 1)
        reverse = _reverse(detour)
        probes = i1_env.heldout_pairs("val", 0, 16)
        result = _continuity(resident, env, probes, tasks, reverse, detour)
        self.assertTrue(result["ok"])
        self.assertEqual(result["probe_matches"], len(probes))
        self.assertGreater(result["state_bytes"], 0)
        restored = pickle.loads(pickle.dumps(resident))
        item, op = probes[0]
        result_truth = env.apply(item, op)
        _observe_source(resident.transition, item, op, result_truth, "own")
        _observe_source(restored.transition, item, op, result_truth, "own")
        self.assertEqual(resident.transition.predict(item, op),
                         restored.transition.predict(item, op))
        self.assertEqual(resident.transition.model.active,
                         restored.transition.model.active)
        self.assertEqual(resident.transition.model.switches,
                         restored.transition.model.switches)
        self.assertEqual(resident.transition.stats["lived"],
                         restored.transition.stats["lived"])
        self.assertEqual(resident.voi.estimates, restored.voi.estimates)

    def test_evaluate_i1c_report_ablation_and_test_refusal(self):
        report = evaluate_i1c("val", worlds=1, seeds=(0,),
                              variants=("base_voi", "base_voi_latent_consequence",
                                        "random", "ceiling"))
        self.assertEqual(len(report["rows"]), 4)
        self.assertEqual(len(report["summary"]), 4)
        self.assertEqual(set(report["components"]), {
            "base_voi", "base_voi_latent_consequence", "random", "ceiling"})
        self.assertEqual(report["rows"][0]["stages_run"],
                         ["stage1", "stage2", "stage3", "stage4", "stage5", "stage6"])
        for row in report["rows"]:
            self.assertTrue(row["continuity"]["ok"])
            self.assertIn("latent", row["memory"])
            self.assertGreater(row["state_bytes"], 0)
            self.assertGreaterEqual(row["cpu_us_max"], row["cpu_us_p95"])
            self.assertGreaterEqual(row["cpu_us_p99"], row["cpu_us_p95"])
            self.assertIn("curve", row["stage5"])
            self.assertIn("curve", row["stage6"])
            self.assertEqual(row["stage5"]["delivered"], 0)
            self.assertEqual(row["stage6"]["delivered"], 0)
        ceiling = next(row for row in report["rows"] if row["variant"] == "ceiling")
        self.assertTrue(ceiling["privileged"])
        self.assertEqual(ceiling["stage6"]["after_solved_rate"], 1.0)
        self.assertEqual(ceiling["stage5"]["unchanged_accuracy"], 1.0)
        self.assertEqual(ceiling["stage5"]["changed_accuracy"], 1.0)
        text = render_report_i1c(report)
        self.assertNotIn("pending", text)
        for marker in ("ch_changed", "det_after", "det_gain", "cpu_p99", "state_bytes",
                       "continuity", "Cumulative marginal table", "Per-world ranges"):
            self.assertIn(marker, text)
        with self.assertRaises(ValueError):
            evaluate_i1c("test", 1, seeds=(0,))
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = i1_life.main(["--suite", "i1c", "--split", "test",
                                     "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())


class I1cPilotTest(unittest.TestCase):
    def test_val_i1c_pilot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "i1c-val.json"
            code = i1_life.main([
                "--suite", "i1c", "--split", "val", "--worlds", "3", "--seeds", "0,1,2",
                "--variants", ",".join(VARIANTS_I1C),
                "--commit", "unknown", "--dirty", "yes",
                "--image", "python:3.13.18-slim", "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]),
                             3 * 3 * len(VARIANTS_I1C))
            self.assertEqual(len(report["summary"]),
                             3 * len(VARIANTS_I1C))
            text = render_report_i1c(report)
            self.assertNotIn("pending", text)
            for marker in ("ch_unchanged", "det_fresh", "cpu_p99", "state_bytes",
                           "continuity", "Cumulative marginal table", "latent_causes"):
                self.assertIn(marker, text)
            self.assertTrue(all(row["privileged"] == (row["variant"] == "ceiling")
                                for row in report["rows"]))
            self.assertTrue(all(row["continuity"]["ok"] for row in report["rows"]))
            self.assertTrue(all(row["stage5"]["delivered"] == 0
                                and row["stage6"]["delivered"] == 0
                                for row in report["rows"]))
            ceiling = [row for row in report["summary"]
                       if row["variant"] == "ceiling"]
            self.assertTrue(all(row["stage6"]["after_solved_rate"] == 1.0
                                for row in ceiling))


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


class I1dTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = evaluate_i1d("val", worlds=1, seeds=(0,),
                                  variants=I1D_VARIANTS, workers=1)
        cls.rows = {row["variant"]: row for row in cls.report["rows"]}

    def test_shared_memory_and_sf_skill_mechanisms(self):
        from lab.skill_tasks import shortest_path
        env = i1_env.world("val", 0)
        resident = _i1d_resident("integrated", env, 0)
        self.assertIs(resident.acquirer.transition, resident.transition)
        self.assertIs(resident.sf.agent, resident.transition.model)
        self.assertIsInstance(resident.transition, SkillI0Agent)
        self.assertTrue(resident.sf.agent is resident.acquirer._model())
        # SF reuse and per-cause versioning on the same model object.
        first = self.rows["integrated"]["sf"]["initial"]
        reuse = self.rows["integrated"]["sf"]["initial_reuse"]
        self.assertEqual(first["builds"], reuse["builds"])
        self.assertGreater(reuse["reuses"], first["reuses"])
        self.assertEqual(first["score"], reuse["score"])
        self.assertGreaterEqual(self.rows["integrated"]["sf"]["changed"]["builds"], 1)
        self.assertIn("detour", self.rows["integrated"]["sf"])
        # Skill options learned from own task trajectories use the shared model.
        task = i1_env.a_tasks("val", 0, 1, env.rules)[0]
        ops = shortest_path(env.rules, task.start, task.goal)
        traj = (task.start, tuple(ops), task.goal)
        model = ModelAgent(0)
        state = task.start
        for op in ops:
            nxt = env.rules.apply(state, op)
            model.observe(state, op, nxt)
            state = nxt
        agent = SkillI0Agent(model, 0)
        agent.learn_skills([traj, traj])
        self.assertGreater(len(agent.skills), 0)
        agent.start_task()
        choice = agent.decide(task.start, task.goal)
        self.assertEqual(choice, ops[0])
        self.assertGreaterEqual(agent.skill_uses, 1)

    def test_sf_decision_counts_budget_selective_skills_and_ablations(self):
        from lab.skill_options import Option
        from lab.skill_tasks import shortest_path
        env = i1_env.world("val", 0)
        self.assertGreater(self.rows["integrated"]["sf"]["initial"]["sf_decisions"], 0)
        self.assertEqual(self.rows["integrated"]["sf"]["initial"]["fallback_decisions"], 0)
        self.assertTrue(self.rows["integrated"]["sf"]["initial"]["policy_ready"])
        self.assertEqual(self.rows["no_sf"]["sf"]["initial"]["sf_decisions"], 0)
        self.assertGreater(self.rows["no_sf"]["sf"]["initial"]["fallback_decisions"], 0)
        self.assertNotIn("sf_known_features", self.rows["no_sf"]["components"])
        self.assertNotIn("selective_skills", self.rows["no_skills"]["components"])
        self.assertNotIn("gap_voi", self.rows["no_gap_voi"]["components"])
        self.assertFalse(self.rows["no_sf"]["diagnostic"])
        # Selective invalidation keeps a still-valid option and updates only the changed one.
        good = bad = None
        candidates = [tuple((code >> bit) & 1 for bit in range(8))
                      for code in range(256)]
        for start in candidates:
            for op in range(i1_life.OPS):
                base = env.rules.apply(start, op)
                changed = env.changed.apply(start, op)
                effect = tuple((bit, base[bit]) for bit in range(8)
                               if base[bit] != start[bit])
                option = Option((op,), tuple((bit, start[bit]) for bit in range(8)),
                                effect, 2)
                if base == changed and good is None:
                    good = option
                if base != changed and bad is None:
                    bad = option
            if good is not None and bad is not None:
                break
        self.assertIsNotNone(good)
        self.assertIsNotNone(bad)
        agent = SkillI0Agent(ModelAgent(0), 0, budget=4)
        agent.skills = (good, bad)
        stats = agent.learn_skills([], env=env.changed)
        self.assertIn(good, agent.skills)
        self.assertEqual(stats["invalidation"]["kept"], 1)
        self.assertEqual(stats["invalidation"]["invalidations"], 1)
        self.assertGreater(stats["invalidation"]["experiences"], 0)
        self.assertGreater(agent.stats["lived"], 0)
        # One shared node budget per tick across option planning and I0 planning.
        task = i1_env.a_tasks("val", 0, 1, env.rules)[0]
        ops = shortest_path(env.rules, task.start, task.goal)
        model = ModelAgent(0)
        node = task.start
        for op in ops:
            nxt = env.rules.apply(node, op)
            model.observe(node, op, nxt)
            node = nxt
        budgeted = SkillI0Agent(model, 0, budget=4)
        budgeted.learn_skills([(task.start, tuple(ops), task.goal)] * 2)
        budgeted.start_task()
        with patch("lab.skill_options.plan_with_options",
                   lambda model, start_item, goal, options=(), limit=None, blind=False:
                   (None, min(2, limit))):
            budgeted.decide(task.start, task.goal)
        self.assertLessEqual(budgeted.last_used_nodes, 4)
        self.assertLessEqual(budgeted.max_tick_nodes, 4)
        self.assertEqual(budgeted.used_nodes_total,
                         budgeted.skill_plan_nodes + budgeted.thinker_nodes)
        budgeted.start_task()
        choice = budgeted.decide(task.start, task.goal)
        self.assertIn(choice, range(i1_life.OPS))
        self.assertLessEqual(budgeted.last_used_nodes, 4)
        self.assertLessEqual(budgeted.max_tick_nodes, 4)
        self.assertEqual(budgeted.used_nodes_total,
                         budgeted.skill_plan_nodes + budgeted.thinker_nodes)

    def test_failure_classification_per_attempt(self):
        from lab.skill_tasks import Task
        env = i1_env.world("val", 0)
        task = i1_env.a_tasks("val", 0, 1, env.rules)[0]
        reverse = _reverse(env.rules)
        attempts = []
        _play_task_source(I0Agent(ModelAgent(0), 0), env, task, reverse, False,
                          None, None, attempts=attempts)
        self.assertEqual(len(attempts), 1)
        self.assertEqual(attempts[0]["cause"], "no_knowledge")
        solved = []
        _play_task_source(I0Agent(TrueRules(env), 0), env, task, reverse, False,
                          None, None, attempts=solved)
        self.assertEqual(solved[0]["cause"], "success")

        class NoPlan:
            def __init__(self, true_env):
                self.model = TrueRules(true_env)
                self.stats = {"lived": 0, "delivered": 0, "updates": 0, "predictions": 0}
            def start_task(self):
                pass
            def end_task(self):
                pass
            def decide(self, item, goal):
                return None
            def observe(self, item, op, result):
                pass
            def predict(self, item, op):
                return self.model.predict(item, op)

        stalled = []
        _play_task_source(NoPlan(env), env, task, reverse, False, None, None,
                          attempts=stalled)
        self.assertEqual(stalled[0]["cause"], "no_plan")

    def test_i1d_report_diagnosis_diagnostic_and_test_refusal(self):
        report = self.report
        self.assertEqual(len(report["rows"]), len(I1D_VARIANTS))
        self.assertEqual(len(report["summary"]), len(I1D_VARIANTS))
        self.assertTrue(all(row["continuity"]["ok"] for row in report["rows"]))
        for row in report["rows"]:
            self.assertEqual(row["stage5"]["delivered"], 0)
            self.assertEqual(row["stage6"]["delivered"], 0)
            self.assertIn("attempts", row["stage2"])
            self.assertIn("attempts", row["stage5"])
            diag = row["stage6"]["diagnosis"]
            self.assertGreater(len(diag["after"]), 0)
            self.assertGreater(len(diag["fresh"]), 0)
            for attempt in diag["after"] + diag["fresh"]:
                self.assertIn(attempt["cause"], DIAGNOSTIC_CAUSES)
            policies = row["stage4_r2"]["policies"]
            self.assertTrue({
                "resident_discover", "fresh_learning_discover",
                "diagnostic_correct_model", "ceiling"} <= set(policies))
            self.assertTrue(policies["diagnostic_correct_model"]["diagnostic"])
            self.assertTrue(policies["diagnostic_correct_model"]["privileged"])
            self.assertGreater(policies["fresh_learning_discover"]["updates"], 0)
            for attempt in policies["resident_discover"]["attempts"]:
                self.assertIn("hypothesis_correct", attempt)
                self.assertIn("plan_reached", attempt)
                self.assertIn("target_reached", attempt)
        self.assertTrue(self.rows["diagnostic_model"]["diagnostic"])
        self.assertTrue(self.rows["diagnostic_model"]["privileged"])
        self.assertFalse(self.rows["diagnostic_model"]["agent"])
        self.assertTrue(self.rows["current"]["agent"])
        self.assertIn("sf_known_features", self.rows["integrated"]["components"])
        self.assertIn("selective_skills", self.rows["integrated"]["components"])
        self.assertEqual(self.rows["ceiling"]["stage6"]["after_solved_rate"], 1.0)
        text = render_report_i1d(report)
        self.assertNotIn("pending", text)
        for marker in ("Correct composition hypothesis", "Failure causes", "Shared-memory",
                       "Per-world ranges", "int_diag", "diagnostic_correct_model"):
            self.assertIn(marker, text)
        with self.assertRaises(ValueError):
            evaluate_i1d("test", 1, seeds=(0,))
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = i1_life.main(["--suite", "i1d", "--split", "test",
                                     "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            accepted = Path(tmp) / "i1d.json"
            code = i1_life.main(["--suite", "i1d", "--split", "val", "--worlds", "1",
                                 "--seeds", "0", "--variants", "current",
                                 "--jobs", "1", "--out", str(accepted)])
            self.assertEqual(code, 0)
            payload = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertNotIn("pending", render_report_i1d(payload))


class I1dPilotTest(unittest.TestCase):
    def test_val_i1d_pilot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "i1d-val.json"
            code = i1_life.main([
                "--suite", "i1d", "--split", "val", "--worlds", "5", "--seeds", "0,1,2",
                "--variants", ",".join(I1D_VARIANTS), "--jobs", "2",
                "--commit", "unknown", "--dirty", "yes",
                "--image", "python:3.13.18-slim", "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]), 5 * 3 * len(I1D_VARIANTS))
            self.assertEqual(len(report["summary"]), 3 * len(I1D_VARIANTS))
            text = render_report_i1d(report)
            _, sep_r, rest_r = text.partition("\nPer-world ranges")
            ranges_part = ("\nPer-world ranges" + rest_r.partition(
                "\nCost, state and memory")[0] if sep_r else text)
            atexit.register(lambda: print("\n=== I1D PILOT ===\n" + ranges_part))
            self.assertNotIn("pending", text)
            for marker in ("Correct composition hypothesis", "Failure causes", "Shared-memory",
                           "Per-world ranges", "diagnostic_correct_model", "int_res"):
                self.assertIn(marker, text)
            self.assertTrue(all(row["continuity"]["ok"] for row in report["rows"]))
            self.assertTrue(all(row["stage5"]["delivered"] == 0
                                and row["stage6"]["delivered"] == 0
                                for row in report["rows"]))
            ceiling = [row for row in report["rows"] if row["variant"] == "ceiling"]
            self.assertTrue(all(row["stage6"]["after_solved_rate"] == 1.0
                                for row in ceiling))
            diagnostic = [row for row in report["rows"]
                          if row["variant"] == "diagnostic_model"]
            self.assertTrue(all(row["diagnostic"] and row["privileged"]
                                and not row["agent"] for row in diagnostic))


class I1eTest(unittest.TestCase):
    def test_same_architecture_fresh_vs_experienced_builders(self):
        env = i1_env.world("val", 0)
        item, op = i1_env.knowledge_stream("val", 0, 1)[0]
        result = env.apply(item, op)
        for name in I1E_AGENTS:
            experienced = _i1e_resident(name, env, 0)
            fresh = _i1e_resident(name, env, 0, fresh=True)
            self.assertEqual(_i1e_signature(experienced), _i1e_signature(fresh))
            self.assertEqual(experienced.transition.budget, skill_i0.BUDGET)
            self.assertEqual(fresh.transition.budget, skill_i0.BUDGET)
            if name == "with_sf":
                self.assertTrue(experienced.use_sf)
                self.assertEqual(experienced.sf.tick_budget, skill_i0.BUDGET)
                self.assertEqual(fresh.sf.tick_budget, skill_i0.BUDGET)
            else:
                self.assertFalse(experienced.use_sf)
                self.assertIsNone(experienced.sf)
            self.assertEqual(experienced.use_skills, name == "with_skills")
            self.assertEqual(fresh.use_skills, name == "with_skills")
            self.assertEqual(isinstance(experienced.acquirer, GapVoiAcquirer),
                             name not in ("no_gap_voi", "current"))
            # Fresh has no knowledge; both builders are independent objects/instances.
            self.assertIsNone(fresh.transition.predict(item, op))
            self.assertIsNot(experienced.transition.model, fresh.transition.model)
            experienced.transition.observe(item, op, result)
            fresh.transition.observe(item, op, result)
            self.assertEqual(experienced.transition.predict(item, op),
                             fresh.transition.predict(item, op))
        minimal = _i1e_resident("minimal", env, 0)
        self.assertFalse(minimal.use_sf or minimal.use_skills)
        minimal_extra = _i1e_resident("minimal_extra", env, 0)
        self.assertEqual(_i1e_signature(minimal_extra), _i1e_signature(minimal))
        self.assertFalse(minimal_extra.use_sf or minimal_extra.use_skills)
        with_sf = _i1e_resident("with_sf", env, 0)
        self.assertTrue(with_sf.use_sf and not with_sf.use_skills)
        with_skills = _i1e_resident("with_skills", env, 0)
        self.assertTrue(with_skills.use_skills and not with_skills.use_sf)
        self.assertIsInstance(with_skills.transition, SkillI0Agent)
        self.assertIsInstance(with_skills.transition.model, LatentCauseAgent)

    def test_budgeted_sf_separates_fallback_from_sf_and_shares_budget(self):
        class FakeManager:
            def __init__(self):
                self.budgets, self.ready = [], False

            def advance(self, budget):
                self.budgets.append(budget)
                return min(2, budget)

            def bundle(self, task, max_level=None, weights=None, budget=None):
                if not self.ready:
                    return {"ready": False, "policy": [9] * 16, "fallback": "greedy"}
                return {"ready": True, "policy": [1] * 16}

        class DummyAgent:
            budget = skill_i0.BUDGET

        manager = FakeManager()
        source = _SFNeedSource(None, 3, manager=manager, task=object(),
                               weights=(0.5, 1.0, 2.0))
        args = (DummyAgent(), object(), (0,) * 8, [3, 3], [3, 3],
                [None, None], [None, None], __import__("random").Random(0), 0, 0)
        first = source.choose(*args, path_nodes=2)
        self.assertIn(first, (0, 1))
        self.assertEqual((source.sf_decisions, source.fallback_decisions), (0, 1))
        self.assertFalse(source.ready_seen)
        self.assertEqual(manager.budgets[0], skill_i0.BUDGET - 2)
        self.assertLessEqual(source.combined_nodes_max, skill_i0.BUDGET)
        manager.ready = True
        second = source.choose(*args, path_nodes=2)
        self.assertEqual(second, 1)
        self.assertEqual((source.sf_decisions, source.fallback_decisions), (1, 1))
        self.assertTrue(source.ready_seen)
        self.assertLessEqual(source.combined_nodes_max, skill_i0.BUDGET)

    def test_selective_update_reachable_experiences_counted_and_legacy_not_called(self):
        from lab.skill_options import Option
        from lab.skill_tasks import shortest_path
        env = i1_env.world("val", 0)
        task = i1_env.a_tasks("val", 0, 1, env.rules)[0]
        path = shortest_path(env.rules, task.start, task.goal)
        self.assertTrue(path)
        effect = tuple((bit, task.goal[bit]) for bit in range(len(task.start))
                       if task.start[bit] != task.goal[bit])
        option = Option(tuple(path), tuple((bit, task.start[bit])
                                           for bit in range(len(task.start))), effect, 1)
        agent = SkillI0Agent(ModelAgent(0), 0)
        agent.skills = (option,)
        records = []
        stats = _verify_reachable_skills(agent, env.rules, task.start, observations=records)
        self.assertEqual(stats["mode"], "selective_update")
        self.assertEqual((stats["tests"], stats["invalidations"]), (1, 0))
        self.assertGreater(stats["experiences"], 0)
        self.assertEqual(stats["experiences"], len(records))
        self.assertEqual(stats["experiences"], stats["selective_experiences"])
        self.assertEqual(agent.stats["own"], stats["experiences"])
        self.assertEqual(agent.stats["lived"], stats["experiences"])
        self.assertEqual(agent.stats["updates"], stats["updates"])
        self.assertGreater(stats["updates"], 0)
        self.assertEqual(records[0][0], task.start)
        for item, op, result in records:
            self.assertEqual(result, env.rules.apply(item, op))
        # An unreachable initiation is skipped, not forced by a synthetic own experience.
        blocked = SkillI0Agent(ModelAgent(0), 0)
        blocked.skills = (Option((0,), tuple((bit, 0) for bit in range(len(task.start))),
                                 ((0, 1),), 1),)
        start = tuple(1 for _ in task.start)
        skipped_records = []
        skipped = _verify_reachable_skills(blocked, env.rules, start,
                                           observations=skipped_records)
        self.assertEqual(skipped["skipped_unreachable"], 1)
        self.assertEqual(skipped["experiences"], 0)
        self.assertEqual(skipped_records, [])
        self.assertEqual(blocked.stats.get("own", 0), 0)
        self.assertEqual(len(blocked.skills), 1)
        # The I1e integration path calls public selective_update, not reverify_options.
        resident = _i1e_resident("with_skills", env, 0)
        resident.transition.skills = (option,)
        with patch("lab.skill_options.reverify_options",
                   side_effect=AssertionError("legacy reverify_options called")):
            out = _learn_skills_stage(resident, env=env.rules, start=task.start,
                                      observations=[])
        self.assertEqual(out["invalidation"]["mode"], "selective_update")
        self.assertEqual(out["invalidation"]["tests"], 1)
        self.assertEqual(out["invalidation"]["experiences"], stats["experiences"])

    def test_wrong_hypothesis_knowledge_plan_feedback_split(self):
        env = i1_env.world("val", 0)
        task = interaction_tasks("val", 0, 1)[0]
        attempts = []
        learner = MappingLearner()
        empty = I0Agent(ModelAgent(0), 0)
        _c_episode(task, "interaction", empty, LearnedVoiAgent(0), "voi", "target",
                   learn=False, mapping_learner=learner, diagnose=True, attempts=attempts)
        self.assertEqual(len(attempts), 1)
        failed = attempts[0]
        self.assertFalse(failed["knowledge_ok"])
        self.assertFalse(failed["plan_reached"])
        self.assertFalse(failed["feedback_observed"])
        self.assertEqual(learner.total["inferred"], 0)
        correct = I0Agent(TrueRules(env), 0)
        solved_attempts = []
        learner2 = MappingLearner()
        _c_episode(task, "interaction", correct, LearnedVoiAgent(0), "voi", "target",
                   learn=False, mapping_learner=learner2, diagnose=True,
                   attempts=solved_attempts)
        good = solved_attempts[0]
        self.assertTrue(good["knowledge_ok"])
        self.assertTrue(good["plan_reached"])
        self.assertTrue(good["feedback_observed"])
        self.assertEqual(learner2.total["inferred"], 1)
        self.assertIn(good["feedback_reward"], (0, 1))

    def test_stage5_recomputes_checkpoint_after_verification_and_hashes_streams(self):
        env = i1_env.world("val", 0)
        resident = _i1e_resident("current", env, 0)
        probes = i1_env.heldout_pairs("val", 0, i1_life.CHANGE_PROBES)
        changed_pair = next(pair for pair in probes
                            if env.rules.apply(*pair) != env.changed.apply(*pair))
        item, op = changed_pair
        result = env.changed.apply(item, op)
        self.assertEqual(_observation_hash([]),
                         "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        self.assertNotEqual(_observation_hash([(item, op, result)]),
                            _observation_hash([(item, op, result)] * 2))

        def post_tasks(agent, changed, tasks):
            agent.stats["lived"] += 1
            _observe_source(agent, item, op, result, "own")
            return {"observations": [(item, op, result)], "verification_cpu_us": 2.5}

        fake = {"solved": False, "ticks": 0, "actions": 0, "experiences": 0,
                "first_drop": None}
        with patch.object(i1_life, "_play_task_source", return_value=fake):
            out = _stage5(resident, env, "val", 0, 0, probes,
                          trajectories=None, post_tasks=post_tasks)
        self.assertFalse(out["observation_hash_match"] is False)
        self.assertTrue(out["observation_hash_match"])
        self.assertEqual(out["observation_hash_experienced"],
                         out["observation_hash_fresh"])
        self.assertEqual(out["experiences_before_verification"], 0)
        self.assertEqual(out["actions_before_verification"], 0)
        self.assertEqual(out["ticks_before_verification"], 0)
        self.assertEqual(out["verification_experiences"], 1)
        self.assertEqual(out["verification_actions"], 1)
        self.assertEqual(out["verification_ticks"], 1)
        self.assertEqual(out["verification_observations"], 1)
        self.assertGreaterEqual(out["verification_updates"], 1)
        self.assertEqual(out["verification_cpu_us"], 2.5)
        self.assertGreaterEqual(out["cpu_us"],
                                out["cpu_us_before_verification"] + 2.5)
        self.assertEqual(out["experiences"], 1)
        self.assertEqual(out["actions"], 1)
        self.assertEqual(out["ticks"], 1)
        self.assertEqual(out["changed_accuracy_before_verification"], 0.0)
        self.assertGreater(out["changed_accuracy"], 0.0)
        self.assertEqual(out["changed_accuracy_after_verification"],
                         out["changed_accuracy"])
        self.assertEqual(out["curve"][-1]["changed_accuracy"], out["changed_accuracy"])
        self.assertTrue(out["curve"][-1]["verification"])
        self.assertEqual(out["curve"][-1]["experiences"], 1)
        self.assertEqual(out["fresh_changed_accuracy_before_verification"], 0.0)
        self.assertGreater(out["fresh_changed_accuracy"], 0.0)
        self.assertEqual(out["fresh_changed_accuracy_after_verification"],
                         out["fresh_changed_accuracy"])
        self.assertEqual(out["fresh_experiences"], 1)
        self.assertEqual(out["fresh_own"], 1)
        for suffix in ("before", "after"):
            checkpoint = out[f"checkpoint_{suffix}"]
            fresh_checkpoint = out[f"fresh_checkpoint_{suffix}"]
            self.assertEqual(set(checkpoint), set(fresh_checkpoint))
            for key in ("task", "experiences", "actions", "ticks",
                        "observations", "updates", "unchanged_accuracy",
                        "changed_accuracy"):
                self.assertEqual(checkpoint[key], fresh_checkpoint[key])
        self.assertEqual(out["task_stream_hash"], out["fresh_task_stream_hash"])
        self.assertEqual(out["verification_stream_hash"],
                         out["fresh_verification_stream_hash"])
        self.assertEqual(out["full_stream_hash"], out["observation_hash_fresh"])

    def test_evaluate_i1e_report_mechanisms_and_test_refusal(self):
        from lab.skill_needs import TICKS as NEEDS_TICKS
        report = evaluate_i1e("val", worlds=1, seeds=(0,),
                              variants=("minimal", "with_sf", "with_skills",
                                        "minimal_extra", "diagnostic_model", "ceiling"),
                              workers=1)
        self.assertEqual(len(report["rows"]), 6)
        self.assertEqual(len(report["summary"]), 6)
        rows = {row["variant"]: row for row in report["rows"]}
        for row in report["rows"]:
            self.assertTrue(row["continuity"]["ok"])
            self.assertEqual(row["architecture"], row["fresh_architecture"])
            self.assertEqual(row["stage5"]["delivered"], 0)
            self.assertEqual(row["stage6"]["delivered"], 0)
            self.assertEqual(row["stage5"]["own"], row["stage5"]["experiences"])
            self.assertEqual(row["stage5"]["fresh_own"], row["stage5"]["fresh_experiences"])
            self.assertEqual(row["stage5"]["experiences"],
                             row["stage5"]["experiences_before_verification"]
                             + row["stage5"]["verification_experiences"])
            self.assertEqual(row["stage5"]["actions"],
                             row["stage5"]["actions_before_verification"]
                             + row["stage5"]["verification_actions"])
            self.assertEqual(row["stage5"]["ticks"],
                             row["stage5"]["ticks_before_verification"]
                             + row["stage5"]["verification_ticks"])
            self.assertEqual(row["stage5"]["verification_actions"],
                             row["stage5"]["verification_experiences"])
            self.assertEqual(row["stage5"]["verification_ticks"],
                             row["stage5"]["verification_experiences"])
            self.assertEqual(row["stage5"]["verification_observations"],
                             row["stage5"]["verification_experiences"])
            self.assertEqual(row["stage5"]["verification_own"],
                             row["stage5"]["verification_experiences"])
            self.assertEqual(
                row["stage5"]["updates_after_verification"],
                row["stage5"]["updates_before_verification"]
                + row["stage5"]["verification_updates"])
            self.assertEqual(
                row["stage5"]["observations_after_verification"],
                row["stage5"]["observations_before_verification"]
                + row["stage5"]["verification_observations"])
            self.assertGreaterEqual(row["stage5"]["verification_cpu_us"], 0.0)
            self.assertEqual(row["verification_cpu_us"],
                             row["stage5"]["verification_cpu_us"])
            self.assertAlmostEqual(
                row["verification_cpu_total"],
                row["verification_cpu_us"] + row["verification_fresh_cpu_us"]
                + row["verification_control_cpu_us"])
            for suffix in ("before", "after"):
                checkpoint = row["stage5"][f"checkpoint_{suffix}"]
                fresh_checkpoint = row["stage5"][f"fresh_checkpoint_{suffix}"]
                self.assertEqual(set(checkpoint), set(fresh_checkpoint))
                for key in ("task", "experiences", "actions", "ticks",
                            "observations"):
                    self.assertEqual(checkpoint[key], fresh_checkpoint[key])
                self.assertTrue(
                    fresh_checkpoint["unchanged_accuracy"] is None
                    or 0.0 <= fresh_checkpoint["unchanged_accuracy"] <= 1.0)
                self.assertTrue(
                    fresh_checkpoint["changed_accuracy"] is None
                    or 0.0 <= fresh_checkpoint["changed_accuracy"] <= 1.0)
            self.assertEqual(row["stage5"]["task_stream_hash"],
                             row["stage5"]["fresh_task_stream_hash"])
            self.assertEqual(row["stage5"]["verification_stream_hash"],
                             row["stage5"]["fresh_verification_stream_hash"])
            self.assertEqual(row["stage5"]["full_stream_hash"],
                             row["stage5"]["observation_hash_fresh"])
            self.assertTrue(row["stage5"]["observation_hash_match"])
            self.assertTrue(row["stage6"]["observation_hash_match"])
            self.assertEqual(len(row["stage5"]["observation_hash_experienced"]), 64)
            self.assertEqual(len(row["stage6"]["observation_hash_experienced"]), 64)
            self.assertEqual(row["stage6"]["fresh_experiences"], NEW_LEARN)
            self.assertEqual(row["stage6"]["fresh_own"], NEW_LEARN)
            self.assertIn("attempts", row["stage2"])
            self.assertIn("attempts", row["stage5"])
            self.assertIn("after", row["stage6"]["diagnosis"])
            policies = row["stage4_r2"]["policies"]
            self.assertTrue({"resident_learning_discover", "fresh_learning_discover",
                             "diagnostic_correct_model"} <= set(policies))
            for attempt in policies["resident_learning_discover"]["attempts"]:
                self.assertIn("knowledge_ok", attempt)
                self.assertIn("feedback_observed", attempt)
                self.assertIn("plan_reached", attempt)
            for stage in ("initial", "changed", "detour"):
                sf = row["sf"][stage]
                self.assertEqual(sf["sf_decisions"] + sf["fallback_decisions"],
                                 NEEDS_TICKS)
                self.assertEqual(sf["diagnostic_sync_calls"], 0)
                if not sf["policy_ready"]:
                    self.assertEqual(sf["sf_decisions"], 0)
                if row["variant"] == "with_sf":
                    self.assertEqual(sf["tick_budget"], skill_i0.BUDGET)
                    self.assertLessEqual(sf["combined_nodes_max"], skill_i0.BUDGET)
                    self.assertLessEqual(sf["sf_nodes_max"], skill_i0.BUDGET)
        minimal, with_sf, with_skills = (rows["minimal"], rows["with_sf"],
                                          rows["with_skills"])
        self.assertNotIn("sf_known_features", minimal["components"])
        self.assertNotIn("selective_skills", minimal["components"])
        self.assertIn("gap_voi", minimal["components"])
        self.assertIn("sf_known_features", with_sf["components"])
        self.assertIn("selective_skills", with_skills["components"])
        self.assertTrue(with_skills["stage5"]["curve"][-1]["verification"])
        self.assertEqual(with_skills["stage5"]["curve"][-1]["changed_accuracy"],
                         with_skills["stage5"]["changed_accuracy"])
        matched5 = with_skills["stage5"]["matched_extra_control"]
        self.assertEqual(matched5["mode"], "extra_experiences_without_skills")
        self.assertEqual(matched5["skills_library"], 0)
        self.assertEqual(matched5["verification_experiences"],
                         with_skills["stage5"]["verification_experiences"])
        self.assertEqual(matched5["own"],
                         with_skills["stage5"]["verification_experiences"])
        self.assertTrue(matched5["observation_hash_match"])
        self.assertTrue(matched5["stream_hash_match"])
        self.assertEqual(matched5["verification_observations"],
                         with_skills["stage5"]["verification_experiences"])
        self.assertEqual(matched5["verification_updates"], matched5["updates"])
        self.assertEqual(matched5["changed_accuracy_before_verification"],
                         with_skills["stage5"]["changed_accuracy_before_verification"])
        self.assertEqual(matched5["changed_accuracy_after_verification"],
                         with_skills["stage5"]["changed_accuracy_after_verification"])
        matched6 = with_skills["stage6"]["matched_control"]
        self.assertEqual(matched6["skills_library"], 0)
        self.assertEqual(matched6["experiences"], NEW_LEARN)
        self.assertEqual(matched6["actions"], NEW_LEARN)
        self.assertEqual(matched6["ticks"], NEW_LEARN)
        self.assertEqual(matched6["own"], NEW_LEARN)
        self.assertTrue(matched6["observation_hash_match"])
        self.assertGreaterEqual(matched6["solved_rate"], 0.0)
        for other in (minimal, with_sf):
            self.assertNotIn("matched_extra_control", other["stage5"])
            self.assertNotIn("matched_control", other["stage6"])
        minimal_extra = rows["minimal_extra"]
        self.assertEqual(minimal_extra["architecture"], minimal["architecture"])
        self.assertIsNone(minimal_extra["skills"])
        self.assertNotIn("selective_skills", minimal_extra["components"])
        for name in ("with_sf", "with_skills", "minimal_extra"):
            self.assertEqual(rows[name]["stage5"]["task_stream_hash"],
                             minimal["stage5"]["task_stream_hash"])
            for key in ("actions_before_verification", "ticks_before_verification",
                        "experiences_before_verification"):
                self.assertEqual(rows[name]["stage5"][key], minimal["stage5"][key])
        self.assertEqual(with_skills["stage5"]["verification_stream_hash"],
                         minimal_extra["stage5"]["verification_stream_hash"])
        self.assertEqual(with_skills["stage5"]["full_stream_hash"],
                         minimal_extra["stage5"]["full_stream_hash"])
        for key in ("verification_observations", "verification_updates",
                    "verification_actions", "verification_ticks",
                    "verification_experiences", "experiences", "actions", "ticks"):
            self.assertEqual(with_skills["stage5"][key], minimal_extra["stage5"][key])
        self.assertEqual(with_skills["stage6"]["observation_hash_experienced"],
                         minimal_extra["stage6"]["observation_hash_experienced"])
        self.assertEqual(minimal["stage6"]["observation_hash_experienced"],
                         with_sf["stage6"]["observation_hash_experienced"])
        self.assertGreater(minimal["sf"]["initial"]["fallback_decisions"], 0)
        self.assertEqual(minimal["sf"]["initial"]["sf_decisions"], 0)
        diagnostic = rows["diagnostic_model"]
        self.assertTrue(diagnostic["diagnostic"] and diagnostic["privileged"]
                        and not diagnostic["agent"])
        self.assertTrue(rows["minimal"]["agent"])
        diagnosis = diagnostic["stage4_r2"]["policies"]["diagnostic_correct_model"]
        self.assertGreaterEqual(
            sum(a["plan_reached"] for a in diagnosis["attempts"]),
            sum(a["plan_reached"] for a in
                minimal["stage4_r2"]["policies"]["resident_learning_discover"]["attempts"]))
        text = render_report_i1e(report)
        self.assertNotIn("pending", text)
        for marker in ("Correct composition hypothesis", "knowledge_ok", "plan_ok",
                       "feedback_obs", "Per-world ranges", "Budgeted SF",
                       "Effective summary", "int_exp", "sk_ver_exp",
                       "Verification before/after checkpoint accounting",
                       "Verification counters and CPU costs",
                       "Matched extra-experience control without skills",
                       "Compared variants: identical observation order and budgets"):
            self.assertIn(marker, text)
        with self.assertRaises(ValueError):
            evaluate_i1e("test", 1, seeds=(0,))
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = i1_life.main(["--suite", "i1e", "--split", "test",
                                     "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())
            accepted = Path(tmp) / "i1e.json"
            code = i1_life.main(["--suite", "i1e", "--split", "val", "--worlds", "1",
                                 "--seeds", "0", "--variants", "minimal",
                                 "--jobs", "1", "--out", str(accepted)])
            self.assertEqual(code, 0)
            payload = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertNotIn("pending", render_report_i1e(payload))


class I1ePilotTest(unittest.TestCase):
    def test_val_i1e_pilot_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "i1e-val.json"
            code = i1_life.main([
                "--suite", "i1e", "--split", "val", "--worlds", "3", "--seeds", "0,1,2",
                "--variants", ",".join(I1E_VARIANTS), "--jobs", "2",
                "--commit", "unknown", "--dirty", "yes",
                "--image", "python:3.13.18-slim", "--out", str(output)])
            self.assertEqual(code, 0)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(report["rows"]), 3 * 3 * len(I1E_VARIANTS))
            self.assertEqual(len(report["summary"]), 3 * len(I1E_VARIANTS))
            text = render_report_i1e(report)
            atexit.register(lambda: print("\n=== I1E PILOT ===\n" + text))
            self.assertNotIn("pending", text)
            for marker in ("Correct composition hypothesis", "knowledge_ok", "plan_ok",
                           "feedback_obs", "Per-world ranges", "Budgeted SF",
                           "Effective summary", "sk_ver_exp",
                           "Verification before/after checkpoint accounting",
                           "Verification counters and CPU costs",
                           "Matched extra-experience control without skills",
                           "Compared variants: identical observation order and budgets"):
                self.assertIn(marker, text)
            self.assertTrue(all(row["continuity"]["ok"] for row in report["rows"]))
            self.assertTrue(all(row["stage5"]["observation_hash_match"]
                                and row["stage6"]["observation_hash_match"]
                                for row in report["rows"]))
            self.assertTrue(all(
                row["stage5"]["actions"]
                == row["stage5"]["actions_before_verification"]
                + row["stage5"]["verification_actions"]
                and row["stage5"]["ticks"]
                == row["stage5"]["ticks_before_verification"]
                + row["stage5"]["verification_ticks"]
                for row in report["rows"]))
            skills_rows = [row for row in report["rows"]
                           if row["variant"] == "with_skills"]
            self.assertTrue(all(row["stage5"]["matched_extra_control"]["skills_library"]
                                == 0 for row in skills_rows))
            self.assertTrue(all(row["stage6"]["matched_control"]["skills_library"] == 0
                                for row in skills_rows))
            self.assertTrue(all(row["stage5"]["delivered"] == 0
                                and row["stage6"]["delivered"] == 0
                                for row in report["rows"]))
            self.assertTrue(all(row["architecture"] == row["fresh_architecture"]
                                for row in report["rows"]))
            for row in report["rows"]:
                for suffix in ("before", "after"):
                    checkpoint = row["stage5"][f"checkpoint_{suffix}"]
                    fresh_checkpoint = row["stage5"][f"fresh_checkpoint_{suffix}"]
                    self.assertEqual(set(checkpoint), set(fresh_checkpoint))
                    for key in ("task", "experiences", "actions", "ticks",
                                "observations"):
                        self.assertEqual(checkpoint[key], fresh_checkpoint[key])
                    self.assertTrue(
                        fresh_checkpoint["unchanged_accuracy"] is None
                        or 0.0 <= fresh_checkpoint["unchanged_accuracy"] <= 1.0)
                    self.assertTrue(
                        fresh_checkpoint["changed_accuracy"] is None
                        or 0.0 <= fresh_checkpoint["changed_accuracy"] <= 1.0)
                self.assertEqual(row["stage5"]["verification_observations"],
                                 row["stage5"]["verification_experiences"])
                self.assertGreaterEqual(row["stage5"]["verification_cpu_us"], 0.0)
            by = {(row["world"], row["seed"], row["variant"]): row
                  for row in report["rows"]}
            for world in range(3):
                for seed in report["seeds"]:
                    base = by[(world, seed, "minimal")]
                    control = by[(world, seed, "with_skills")]
                    extra = by[(world, seed, "minimal_extra")]
                    self.assertEqual(by[(world, seed, "with_sf")]["stage5"]
                                     ["task_stream_hash"],
                                     base["stage5"]["task_stream_hash"])
                    self.assertEqual(control["stage5"]["task_stream_hash"],
                                     base["stage5"]["task_stream_hash"])
                    self.assertEqual(extra["stage5"]["task_stream_hash"],
                                     base["stage5"]["task_stream_hash"])
                    self.assertEqual(extra["stage5"]["full_stream_hash"],
                                     control["stage5"]["full_stream_hash"])
                    self.assertEqual(extra["stage5"]["verification_stream_hash"],
                                     control["stage5"]["verification_stream_hash"])
                    self.assertEqual(extra["stage6"]["observation_hash_experienced"],
                                     control["stage6"]["observation_hash_experienced"])
                    self.assertEqual(by[(world, seed, "with_sf")]["stage6"]
                                     ["observation_hash_experienced"],
                                     base["stage6"]["observation_hash_experienced"])
                    self.assertIsNone(extra["skills"])
                    self.assertNotIn("selective_skills", extra["components"])
            ceiling = [row for row in report["rows"] if row["variant"] == "ceiling"]
            self.assertTrue(all(row["stage6"]["after_solved_rate"] == 1.0
                                for row in ceiling))
            diagnostic = [row for row in report["rows"]
                          if row["variant"] == "diagnostic_model"]
            self.assertTrue(all(row["diagnostic"] and row["privileged"]
                                and not row["agent"] for row in diagnostic))
