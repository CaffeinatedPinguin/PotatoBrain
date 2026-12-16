"""LL1 long-life pilot: mechanism, continuity, ceiling and ``test`` refusal."""
import atexit
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from lab import long_life
from lab.skill_i0 import TrueRules
from lab.skill_latent import CAUSE_CAP
from lab.skill_save import TaskState
from lab.skill import composition_ops, composition_roles, composition_world
from lab.skill_tasks import composition_practice, composition_tasks, shortest_path
from lab.skill_transfer import target_world

SMALL = {"ticks": 120, "checkpoint": 60, "phase_ticks": 60,
         "new_learn": 16, "new_tasks": 1, "check_tasks": 1}


class LongLifeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = long_life.evaluate(
            "val", 1, seeds=(0,), variants=long_life.VARIANTS, **SMALL)

    def test_life_learning_memory_and_idle_time_control(self):
        report = self.report
        rows = {row["variant"]: row for row in report["rows"]}
        self.assertEqual(list(rows), list(long_life.VARIANTS))
        for row in rows.values():
            self.assertEqual((row["world"], row["seed"], row["ticks"]), (0, 0, 120))
            self.assertEqual([entry["tick"] for entry in row["curves"]], [0, 60, 120])
            self.assertEqual(sum(entry["cpu_interval"]["ticks"] for entry in row["curves"]),
                             120)
            self.assertGreater(row["cpu_us_mean"], 0.0)
            self.assertLessEqual(row["cpu_us_mean"], row["cpu_us_p99"])
            self.assertLessEqual(row["cpu_us_p99"], row["cpu_us_max"])
            self.assertEqual(row["replays"], 0)
            for entry in row["curves"]:
                value = entry["interference"]["old_pair_accuracy"]
                self.assertTrue(0.0 <= value <= 1.0)
                for side in ("fresh", "after"):
                    if entry["further"][side] is not None:
                        self.assertTrue(0.0 <= entry["further"][side] <= 1.0)
                self.assertTrue(entry["further"]["new_experiences"] <= SMALL["new_learn"])
                for family in entry["seen_families"]:
                    self.assertIsNotNone(entry["retention"][family])
        context, idle = rows["context"], rows["idle"]
        self.assertGreater(context["experiences"], report["learn"])
        self.assertEqual(context["new_experiences"],
                         context["experiences"] - report["learn"])
        self.assertGreater(context["new_experiences"], 0)
        self.assertGreater(context["updates"], report["learn"])
        self.assertEqual(idle["experiences"], report["learn"])
        self.assertEqual(idle["new_experiences"], 0)
        self.assertEqual(idle["updates"], report["learn"])
        self.assertEqual(idle["curves"][-1]["memory"]["log"], report["learn"])
        self.assertEqual(idle["curves"][1]["memory"]["log"], report["learn"])
        self.assertEqual(idle["curves"][-1]["memory"]["observations"],
                         idle["curves"][1]["memory"]["observations"])
        self.assertGreater(context["curves"][-1]["memory"]["log"],
                           context["curves"][1]["memory"]["log"])
        # Total serialized Resident includes live planner search predictions (after #114),
        # which can shrink between checkpoints; persistent memory is covered by log/observations.
        self.assertGreater(context["curves"][-1]["memory"]["state_bytes"],
                           context["curves"][0]["memory"]["state_bytes"])
        self.assertEqual(idle["curves"][-1]["interference"]["old_pair_accuracy"], 1.0)
        self.assertEqual(context["curves"][0]["interference"]["old_pair_accuracy"], 0.0)
        self.assertEqual(context["curves"][-1]["retention"].keys(), {"A", "B"})
        self.assertEqual(idle["curves"][1]["retention"].keys(), {"A"})
        self.assertEqual(context["curves"][0]["further"]["fresh"],
                         context["curves"][0]["further"]["after"])
        self.assertEqual(report["privileged"],
                         ["ceiling_true_rules", "per_context_retrieval_diagnostic"])
        diagnostic = context["curves"][-1]["retrieval_diagnostic"]
        self.assertTrue(diagnostic["privileged"])
        self.assertTrue(0.0 <= diagnostic["old_pair_accuracy"] <= 1.0)
        self.assertTrue(0.0 <= diagnostic["retention_A"] <= 1.0)
        self.assertIsNone(rows["overwrite"]["curves"][-1]["retrieval_diagnostic"])
        for ceiling in report["ceiling"]:
            self.assertTrue(ceiling["privileged"])
            self.assertEqual(set(ceiling["families"].values()), {1.0})
            self.assertEqual(ceiling["further"], 1.0)
        self.assertTrue(all(not row["privileged"] for row in report["rows"]))
        for variant in long_life.VARIANTS:
            self.assertNotIsInstance(long_life._new_runner("val", 0, 0, variant).agent.model,
                                     TrueRules)

    def test_state_bytes_serialize_live_planner_and_knowledge(self):
        plan = long_life._make_plan("val", 0, 1, 8, 1)
        resident = long_life._new_runner("val", 0, 0, "context")
        for _ in range(long_life.LEARN):
            long_life._tick(resident, plan, True)
        quiet = copy.deepcopy(resident)
        quiet.agent.end_task()
        quiet.task = None
        before = long_life._state_bytes(quiet)
        for _ in range(120 - long_life.LEARN):
            long_life._tick(resident, plan, True)
        after_resident = copy.deepcopy(resident)
        after_resident.agent.end_task()
        after_resident.task = None
        self.assertGreater(len(resident.agent.model.log), long_life.LEARN)
        self.assertGreater(long_life._state_bytes(after_resident), before)
        live = copy.deepcopy(resident)
        live.agent.start_task()
        task = plan["life"]["A"][0]
        live.agent.decide(task.start, task.goal)
        bare = copy.deepcopy(live)
        bare.agent.end_task()
        self.assertGreater(long_life._state_bytes(live), long_life._state_bytes(bare))

    def test_interference_responds_to_contradictory_experience(self):
        plan = long_life._make_plan("val", 0, 1, 8, 1)
        resident = long_life._new_runner("val", 0, 0, "context")
        for _ in range(long_life.LEARN):
            long_life._tick(resident, plan, True)
        env_a, env_b = plan["envs"]["A"], plan["envs"]["B"]
        self.assertEqual(long_life._pair_acc(resident.agent, plan["pairs_a"], env_a), 1.0)
        item, op = next((i, o) for i, o in plan["pairs_a"]
                        if env_a.apply(i, o) != env_b.apply(i, o))
        resident.agent.observe(item, op, env_b.apply(item, op))
        self.assertLess(long_life._pair_acc(resident.agent, plan["pairs_a"], env_a), 1.0)
        diagnostic = long_life._stored_context_diagnostic(resident.agent, plan)
        self.assertEqual(diagnostic["old_pair_accuracy"], 1.0)
        self.assertTrue(diagnostic["privileged"])

    def test_tasks_solved_counts_phase_boundary_and_final_tick(self):
        plan = long_life._make_plan("val", 0, 1, 8, 1)
        resident = long_life._new_runner("val", 0, 0, "context")
        goal = plan["life"]["A"][0].goal
        resident.ll_state.update(tick=long_life.LEARN + 6, phase=0,
                                 tasks_started=1, tasks_solved=0)
        resident.task = TaskState(0, goal, goal, 1, 1, 0)
        long_life._tick(resident, plan, True, phase_ticks=6)
        self.assertEqual(resident.ll_state["tasks_solved"], 1)
        resident.task = TaskState(1, goal, goal, 1, 2, 0)
        long_life._finish_task(resident)
        self.assertEqual(resident.ll_state["tasks_solved"], 2)

    def test_continuity_save_resume_identical_long_trajectory(self):
        result = long_life.continuity(
            "val", 0, seed=0, variant="context", ticks=90, checkpoint=30,
            phase_ticks=30, new_learn=8, new_tasks=1, check_tasks=1)
        self.assertTrue(result["save_hash_equal"])
        self.assertEqual(result["action_mismatches"], 0)
        self.assertEqual(result["state_hash_mismatches"], 0)
        self.assertEqual(result["compared_ticks"], 45)
        self.assertEqual(result["mid_tick"], 45)
        self.assertGreaterEqual(result["hash_points"], 1)
        self.assertEqual(len(result["state_hash_mid"]), 64)

    def test_latent_self_directed_recovery_and_bounded_history(self):
        plan = long_life._make_plan("val", 0, 1, 8, 1, extra=True)
        latent = long_life._new_runner("val", 0, 0, "latent")
        context = long_life._new_runner("val", 0, 0, "context")
        overwrite = long_life._new_runner("val", 0, 0, "overwrite")
        a_pairs, b_pairs = plan["pairs_a"], plan["pairs_a"]
        env_a, env_b = plan["envs"]["A"], plan["envs"]["B"]
        for resident in (latent, context, overwrite):
            for item, op in a_pairs:
                resident.agent.observe(item, op, env_a.apply(item, op))
        for _ in range(4):
            for item, op in b_pairs:
                latent.agent.observe(item, op, env_b.apply(item, op))
                context.agent.observe(item, op, env_b.apply(item, op))
                overwrite.agent.observe(item, op, env_b.apply(item, op))
        self.assertGreaterEqual(len(latent.agent.model.causes), 2)
        self.assertLessEqual(len(latent.agent.model.causes), CAUSE_CAP)
        a_probes = plan["pairs_a"]
        recovery_plan = {**plan, "probes": a_probes, "recovery": a_pairs}
        recovered = long_life._recovery_probe(latent.agent, recovery_plan)["A"]
        self.assertGreaterEqual(recovered["probe_after"], 0.99)
        self.assertLessEqual(recovered["counts_after"]["contexts"], CAUSE_CAP)
        for _ in range(4):
            for item, op in a_pairs:
                latent.agent.observe(item, op, env_a.apply(item, op))
        after = long_life._recovery_probe(latent.agent, recovery_plan)["A"]
        self.assertGreaterEqual(after["probe_before"], 0.99)
        self.assertLessEqual(len(latent.agent.model.causes), CAUSE_CAP)
        memory = long_life._memory_info(latent.agent)
        self.assertEqual(memory["log"], 0)
        self.assertGreater(memory["observations"], 0)
        self.assertLessEqual(memory["causes"], CAUSE_CAP)
        self.assertGreater(long_life._state_bytes(latent), 0)
        self.assertGreater(long_life._memory_info(context.agent)["log"], 0)
        self.assertTrue(long_life._stored_context_diagnostic(latent.agent, plan)
                        ["privileged"])
        self.assertIsNone(long_life._stored_context_diagnostic(overwrite.agent, plan))
        self.assertTrue(0.0 <= long_life._pair_acc(latent.agent, plan["probes"], env_a)
                        <= 1.0)

    def test_diagnostics_separate_loss_access_interference(self):
        plan = long_life._make_plan("val", 0, 1, 96, 2, extra=True)
        env_a, env_b = plan["envs"]["A"], target_world("val", 0, 8)
        probe_plan = {**plan, "envs": {**plan["envs"], "B": env_b}}
        history = {"A": {}, "B": {}, "detour": {}}
        context = long_life._new_runner("val", 0, 0, "context")
        overwrite = long_life._new_runner("val", 0, 0, "overwrite")
        for resident in (context, overwrite):
            for item, op in plan["pairs_a"]:
                result = env_a.apply(item, op)
                resident.agent.observe(item, op, result)
                history["A"][(item, op)] = result
        for item, op in plan["pairs_a"]:
            result = env_b.apply(item, op)
            context.agent.observe(item, op, result)
            overwrite.agent.observe(item, op, result)
            history["B"][(item, op)] = result
        ctx = long_life._state_access(context.agent, probe_plan, history)["A"]
        ow = long_life._state_access(overwrite.agent, probe_plan, history)["A"]
        self.assertEqual(ctx["facts_in_state"], 1.0)
        self.assertLess(ctx["active_predict"], ctx["best_stored_predict"] - 0.2)
        self.assertGreater(ctx["access_gap"], 0.2)
        self.assertLess(ow["facts_in_state"], 1.0)
        self.assertEqual(ow["access_gap"], 0.0)
        self.assertEqual(ow["active_predict"], ow["facts_in_state"])
        fast_plan = {
            **plan,
            "further": {**plan["further"], "tasks": plan["further"]["tasks"][:1]}}
        hard = long_life._hard_learning_probe(overwrite.agent.model, "overwrite",
                                              0, fast_plan)
        self.assertTrue(hard["privileged"])
        self.assertTrue(hard["ceiling"]["privileged"])
        self.assertEqual(hard["ceiling"]["tasks"], 1.0)
        self.assertEqual(hard["budget"], long_life.HARD_BUDGET)
        self.assertLess(hard["at_budget"]["fresh"]["tasks"], 1.0)
        self.assertLess(hard["histories"]["fresh"]["tasks"][0], 0.8)
        self.assertEqual(len(hard["histories"]["fresh"]["tasks"]),
                         len(long_life.LEARN_STEPS))
        cleanup = long_life._cleanup_probe(overwrite.agent.model, "overwrite",
                                           0, fast_plan)
        self.assertTrue(cleanup["privileged"])
        self.assertEqual(cleanup["new_facts_in_state"], 1.0)
        self.assertEqual(cleanup["new_active_exact"], 1.0)
        self.assertGreater(cleanup["removed_after"], 0)
        self.assertGreaterEqual(cleanup["clean_after"], cleanup["after_life"])
        self.assertGreaterEqual(cleanup["fresh"], cleanup["after_life"])

    def test_diagnostics_flag_and_new_refusal(self):
        report = long_life.evaluate(
            "val", 1, seeds=(0,), variants=("overwrite",), ticks=40, checkpoint=40,
            phase_ticks=40, new_learn=8, new_tasks=1, check_tasks=1, diagnostics=True)
        row = report["rows"][0]
        self.assertTrue(row["diagnostics"]["privileged"])
        self.assertEqual(report["hard_changed"], 8)
        self.assertTrue(row["diagnostics"]["hard_learning"]["ceiling"]["privileged"])
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                long_life.evaluate(split, 1, seeds=(0,), variants=("latent",),
                                   diagnostics=True)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = long_life.main([
                "--split", "test", "--worlds", "1", "--seeds", "0",
                "--variants", "latent", "--diagnostics", "--ticks", "40",
                "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())

    def test_context_controls_and_persistent_planning_memory_split(self):
        plan = long_life._make_plan("val", 0, 1, 8, 1, extra=True, shared=True)
        normal = long_life._new_runner("val", 0, 0, "context").agent
        noverify = long_life._new_runner("val", 0, 0, "context_noverify").agent
        for agent in (normal, noverify):
            agent.start_task()
            agent.thinker.plan_predictions = ((plan["pairs_a"][0][0], 0, (9,)),)
        self.assertTrue(normal._predictions_changed())
        self.assertFalse(noverify._predictions_changed())
        noplan = long_life._new_runner("val", 0, 0, "context_noplan")
        for _ in range(long_life.LEARN):
            long_life._tick(noplan, plan, True)
        long_life._tick(noplan, plan, True)
        self.assertEqual(noplan.agent.last_path, "noplan")
        self.assertGreater(noplan.agent.stats["predictions"], 0)
        shared = long_life._new_runner("val", 0, 0, "context_shared")
        for _ in range(long_life.LEARN):
            long_life._tick(shared, plan, True, tracker=None, shared=True)
        tracker = {"A": {}, "B": {}, "detour": {}}
        long_life._tick(shared, plan, True, tracker=tracker, shared=True)
        self.assertIn(plan["shared"]["A"][0], tracker["A"])
        resident = long_life._new_runner("val", 0, 0, "context")
        for _ in range(long_life.LEARN):
            long_life._tick(resident, plan, True)
        resident.agent.model.prepare()
        persistent = long_life._model_bytes(resident.agent.model)
        resident.agent.start_task()
        live_planning = long_life._planning_bytes(resident.agent)
        bare = copy.deepcopy(resident.agent)
        bare.end_task()
        self.assertEqual(long_life._model_bytes(bare.model), persistent)
        self.assertGreater(live_planning, long_life._planning_bytes(bare))
        report = long_life.evaluate(
            "val", 2, seeds=(0,), variants=("overwrite",), ticks=40,
            checkpoint=40, phase_ticks=40, new_learn=8, new_tasks=1,
            check_tasks=1, jobs=2)
        self.assertEqual(report["worlds"], 2)
        self.assertEqual([row["world"] for row in report["rows"]], [0, 1])
        self.assertIn("persistent_bytes", report["rows"][0]["curves"][-1]["memory"])
        self.assertIn("planning_bytes", report["rows"][0]["curves"][-1]["memory"])
        with self.assertRaises(ValueError):
            long_life.evaluate("test", 2, seeds=(0,),
                               variants=("context_noverify",), jobs=2)

    def test_refusals_and_cli_write_no_output_for_test(self):
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                long_life.evaluate(split, 1, seeds=(0,))
        with self.assertRaises(ValueError):
            long_life.evaluate("val", 1, seeds=(0,), variants=("ceiling",))
        with self.assertRaises(ValueError):
            long_life.continuity("test", 0, ticks=10, checkpoint=5, phase_ticks=5)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ok.json"
            code = long_life.main([
                "--split", "val", "--worlds", "1", "--seeds", "0", "--variants", "idle",
                "--ticks", "40", "--checkpoint", "40", "--phase-ticks", "40",
                "--new-learn", "4", "--new-tasks", "1", "--check-tasks", "1",
                "--out", str(out)])
            self.assertEqual(code, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], len(report["rows"])), ("val", 1))
            self.assertEqual(report["rows"][0]["seed"], 0)
            refused = Path(tmp) / "refused.json"
            code = long_life.main([
                "--split", "test", "--worlds", "1", "--seeds", "0", "--variants", "idle",
                "--ticks", "40", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())


class LL3TransferTest(unittest.TestCase):
    def test_ll3_self_acquired_main_equal_budget_controls_and_refusal(self):
        report = long_life.evaluate_ll3(
            "val", worlds=1, seeds=(0,), variants=("context", "overwrite"),
            life_ticks=40, phase_ticks=40, held_depth=8, target_budget=16, jobs=1)
        self.assertEqual(report["experiment"], "ll3")
        self.assertEqual(report["target_family"], "composition_world")
        self.assertEqual(report["held_depth"], 8)
        self.assertEqual(report["target_budget"], 16)
        rows = {(row["variant"], row["arm"]): row for row in report["rows"]}
        self.assertEqual(set(rows), {(variant, arm) for variant in ("context", "overwrite")
                                     for arm in long_life.LL3_ARMS})
        for variant in ("context", "overwrite"):
            main = rows[(variant, "main")]
            self.assertEqual((main["source"], main["delivered"], main["diagnostic"]),
                             ("own", False, False))
            self.assertEqual(main["target_experiences"], 16)
            self.assertEqual(main["experiences"], main["life_experiences"]
                             + main["target_experiences"])
            self.assertEqual(len(main["sequence_hash"]), 64)
            self.assertEqual(main["replays"], 0)
            yoked = rows[(variant, "yoked")]
            self.assertEqual((yoked["source"], yoked["delivered"], yoked["diagnostic"]),
                             ("delivered", True, True))
            self.assertEqual(yoked["target_experiences"], main["target_experiences"])
            self.assertEqual(yoked["experiences"], yoked["target_experiences"])
            self.assertEqual(yoked["sequence_hash"], main["sequence_hash"])
            for arm in ("diverse", "repeat", "coverage"):
                control = rows[(variant, arm)]
                self.assertEqual(control["target_experiences"], 16)
                self.assertEqual(control["experiences"], 16)
                self.assertEqual(control["source"], "delivered")
                self.assertTrue(control["delivered"])
                self.assertEqual(control["privileged"], arm == "coverage")
            zero = rows[(variant, "fresh_zero")]
            self.assertEqual((zero["target_experiences"], zero["experiences"],
                              zero["source"]), (0, 0, "none"))
            for arm, row in ((a, rows[(variant, a)]) for a in long_life.LL3_ARMS):
                self.assertGreaterEqual(row["target_distinct_pairs"], 0)
                self.assertTrue(0.0 <= row["observed_path_coverage"] <= 1.0)
                if row["final_rate"] is not None:
                    self.assertTrue(0.0 <= row["final_rate"] <= 1.0)
                if row["half_rate"] is not None:
                    self.assertTrue(0.0 <= row["half_rate"] <= 1.0)
                    self.assertAlmostEqual(row["experience_gain"],
                                           row["final_rate"] - row["half_rate"])
                self.assertEqual(row["replays"], 0)
                self.assertIsInstance(row["memory"], dict)
                if arm != "fresh_zero":
                    self.assertGreater(row["cpu_us_total"], 0.0)
            self.assertLessEqual(rows[(variant, "repeat")]["target_distinct_pairs"], 4)
            self.assertGreaterEqual(rows[(variant, "coverage")]["observed_path_coverage"],
                                    0.0)
            probes = main["probes"]
            self.assertTrue(probes["privileged"])
            self.assertGreater(probes["path_pairs"], 0)
            self.assertTrue(0.0 <= probes["clean_rate"] <= 1.0)
            self.assertTrue(0.0 <= probes["extra_practice_rate"] <= 1.0)
            self.assertGreaterEqual(probes["removed_stale"], 0)
            if variant == "context":
                self.assertGreaterEqual(probes["contexts"], 1)
            else:
                self.assertEqual(probes["contexts"], 1)
            selective = main["selective"]
            self.assertEqual(selective["changed_rule_diff"], 1)
            self.assertGreaterEqual(selective["kept"], 0)
            self.assertIsNone(rows[(variant, "yoked")]["probes"])
        for ceiling in report["ceilings"]:
            self.assertTrue(ceiling["privileged"])
            self.assertEqual(ceiling["rate"], 1.0)
        self.assertEqual(len(report["summary"]), 2 * len(long_life.LL3_ARMS))
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                long_life.evaluate_ll3(split, 1, (0,), ("context",), 10, 10,
                                       held_depth=4, target_budget=8)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = long_life.main([
                "--ll3", "--split", "test", "--worlds", "1", "--seeds", "0",
                "--variants", "context", "--life-ticks", "10", "--phase-ticks", "10",
                "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())

    def test_ll3_train_calibration_criterion_and_refusal(self):
        calibration = long_life.calibrate_ll3(
            "train", worlds=1, seed=0, budgets=(8, 16), jobs=1)
        self.assertEqual(calibration["experiment"], "ll3-calibration")
        self.assertEqual(calibration["split"], "train")
        self.assertEqual(len(calibration["rows"]), 1)
        row = calibration["rows"][0]
        self.assertEqual(set(row["budgets"]), {"8", "16"})
        for budget in ("8", "16"):
            self.assertEqual(row["budgets"][budget]["budget"], int(budget))
            self.assertTrue(0.0 <= row["budgets"][budget]["rate"] <= 1.0)
        means = calibration["means"]
        expected = next((budget for budget in (8, 16)
                         if means[str(budget)] is not None
                         and 0.2 <= means[str(budget)] <= 0.8), None)
        if expected is not None:
            self.assertTrue(calibration["calibrated"])
            self.assertEqual(calibration["selected_budget"], expected)
        else:
            self.assertFalse(calibration["calibrated"])
            self.assertIn(calibration["selected_budget"], (8, 16))
        self.assertEqual(calibration["statistic"], "mean")
        self.assertEqual(calibration["criterion"]["low"], 0.2)
        self.assertEqual(calibration["criterion"]["high"], 0.8)
        for split in ("val", "test"):
            with self.assertRaises(ValueError):
                long_life.calibrate_ll3(split, worlds=1, budgets=(8,))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = long_life.main([
                "--ll3-calibrate", "--split", "test", "--worlds", "1", "--seeds", "0",
                "--target-budget", "16", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())

    def test_ll3_selective_update_reuses_resident_and_keeps_unchanged_option(self):
        split, index = "val", 0
        env = composition_world(split, index)
        roles = composition_roles(split, index)
        ops = composition_ops(split, index)

        def state(configs, spares):
            item = [0] * 8
            for gadget, config in enumerate(configs):
                for bit, value in zip(roles[gadget][:3], config):
                    item[bit] = value
                item[roles[gadget][3]] = spares[gadget]
            return tuple(item)

        ready, other = (0, 0, 0), (1, 1, 1)
        trajectories = []
        for gadget in range(2):
            sequence = tuple(ops[4 * gadget:4 * gadget + 4])
            for other_config, spares in ((ready, (0, 0)), (other, (1, 1))):
                configs = [ready, ready]
                configs[gadget] = ready
                configs[1 - gadget] = other_config
                start = state(configs, spares)
                item = start
                for op in sequence:
                    item = env.apply(item, op)
                trajectories.append((start, sequence, item))
        changed = long_life._changed_composition_world(split, index)
        diffs = [k for k, (a, b) in enumerate(zip(env.rules, changed.rules)) if a != b]
        self.assertEqual(len(diffs), 1)
        agent = long_life._make_agent("context", env, 0)
        for item, op in composition_practice(split, index, 192):
            long_life._observe(agent, item, op, env.apply(item, op))
        probes = long_life._selective_option_probe(agent, "context", 0, split, index,
                                                   trajectories)
        self.assertEqual(probes["options_before"], 2)
        self.assertEqual(probes["changed_rule_diff"], 1)
        self.assertEqual(probes["invalidations"], 1)
        self.assertEqual(probes["kept"], 1)
        self.assertEqual(probes["relearned"], 1)
        self.assertGreater(probes["selective_experiences"], 0)
        self.assertEqual(probes["selective_updates"], probes["selective_experiences"])
        self.assertGreater(probes["selective_pairs"], 0)
        self.assertLess(probes["stale_rate"], probes["updated_rate"])
        self.assertLessEqual(probes["stale_after_rate"], probes["updated_rate"])

    def test_zz_ll3_pilot_export(self):
        calibration = long_life.calibrate_ll3(
            "train", worlds=8, seed=0, budgets=long_life.LL3_CAL_BUDGETS, jobs=4)
        budget = calibration["selected_budget"]
        report = long_life.evaluate_ll3(
            "val", worlds=4, seeds=(0,), variants=long_life.LL3_VARIANTS,
            life_ticks=400, phase_ticks=400, held_depth=8, target_budget=budget,
            jobs=4, calibration=calibration, commit="uncommitted", dirty="yes",
            image="python:3.13.18-slim")
        self.assertEqual(len(report["rows"]), 4 * 2 * len(long_life.LL3_ARMS))
        for variant in long_life.LL3_VARIANTS:
            for world in range(4):
                main = next(row for row in report["rows"]
                            if row["world"] == world and row["variant"] == variant
                            and row["arm"] == "main")
                yoked = next(row for row in report["rows"]
                             if row["world"] == world and row["variant"] == variant
                             and row["arm"] == "yoked")
                self.assertEqual(main["sequence_hash"], yoked["sequence_hash"])
                self.assertEqual(main["target_experiences"],
                                 yoked["target_experiences"])
        lines = ["LL3PILOT-BEGIN"]
        cal = {"selected": calibration["selected_budget"],
               "calibrated": calibration["calibrated"],
               "means": calibration["means"], "budget": budget}
        lines.append("CAL " + json.dumps(cal, separators=(",", ":"), sort_keys=True))
        for row in calibration["rows"]:
            lines.append("CALROW " + json.dumps(
                [row["world"], {key: value["rate"]
                                for key, value in row["budgets"].items()}],
                separators=(",", ":"), sort_keys=True))
        for row in report["rows"]:
            compact = [row["world"], row["seed"], row["variant"], row["arm"],
                       row["life_experiences"], row["target_experiences"],
                       row["target_distinct_pairs"], row["experiences"], row["updates"],
                       row["predictions"], row["target_life_solved"], row["half_rate"],
                       row["final_rate"], row["experience_gain"],
                       row["observed_path_coverage"], round(row["cpu_us_total"], 1),
                       row["persistent_bytes"], row["planning_bytes"],
                       row["state_bytes"]]
            lines.append("ROW " + json.dumps(compact, separators=(",", ":")))
            if row["arm"] == "main":
                p, s = row["probes"], row["selective"]
                lines.append("MAIN " + json.dumps(
                    [row["world"], row["variant"],
                     [p["facts_old_stored"], p["facts_old_wrong"],
                      p["facts_new_stored"], p["facts_new_wrong"], p["removed_stale"],
                      p["clean_rate"], p["active_rate"], p["contexts"],
                      p["active_path_pred"], p["best_stored_path_pred"], p["access_gap"],
                      p["best_context_task_rate"], p["task_gap"], p["path_prediction"],
                      p["no_plan_rate"], p["large_budget_rate"],
                      p["observed_path_coverage"], p["stored_path_coverage"],
                      p["distribution_lift"], p["extra_practice_rate"]],
                     [s["options_before"], s["options_after"], s["invalidations"],
                      s["relearned"], s["kept"], s["selective_experiences"],
                      s["selective_updates"], s["selective_pairs"], s["changed_tasks"],
                      s["stale_rate"], s["stale_after_rate"], s["updated_rate"]],
                     row["memory"]],
                    separators=(",", ":"), sort_keys=True))
        summary = []
        for entry in report["summary"]:
            summary.append({
                "v": entry["variant"], "a": entry["arm"], "n": entry["runs"],
                "exp": entry["experiences"], "upd": entry["updates"],
                "dist": entry["target_distinct_pairs"], "life": entry["life_experiences"],
                "tgt": entry["target_experiences"], "sol": entry["target_life_solved"],
                "half": entry["half_rate"], "final": entry["final_rate"],
                "gain": entry["experience_gain"], "cov": entry["observed_path_coverage"],
                "cpu": entry["cpu_us_total"], "pers": entry["persistent_bytes"],
                "plan": entry["planning_bytes"], "state": entry["state_bytes"],
                "pr": entry.get("probes"), "sel": entry.get("selective")})
        lines.append("SUMMARY " + json.dumps(summary, separators=(",", ":"),
                                             sort_keys=True))
        lines.append("CEILINGS " + json.dumps(report["ceilings"], separators=(",", ":"),
                                              sort_keys=True))
        lines.append("LL3PILOT-END")
        atexit.register(lambda: print("\n".join(lines), file=sys.stderr, flush=True))


if __name__ == "__main__":
    unittest.main()
