"""MEM2 mechanism tests: eviction trace, bookkeeping split, restore hashes, trends, refusal."""
import copy
import pickle
import tempfile
import unittest
from pathlib import Path

from lab import i1_env, i1_life, mem_growth, mem_growth2
from lab.skill_i0 import TrueRules
from lab.skill_latent import Cause
from lab.skill_latent_life import LatentModel


class MemGrowth2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = i1_env.world("val", 0)

    def test_eviction_trace_confirms_lru_non_active_policy(self):
        model = LatentModel(0, capacity=3)
        model._next_id = 3
        cause0, cause1, cause2 = Cause(1, 0), Cause(2, 1), Cause(3, 2)
        cause0.weight, cause0.last = 5, 0
        cause1.weight, cause1.last = 9, 5
        cause2.weight, cause2.last = 7, 3
        model.causes, model.active, model.tick = [cause0, cause1, cause2], 0, 10
        trace = mem_growth2._EvictionTrace(model, 4)
        trace.attach()
        try:
            model._append_cause()
        finally:
            trace.detach()
        self.assertNotIn("_append_cause", model.__dict__)
        self.assertEqual(len(model.causes), 3)
        self.assertEqual(model.evictions, 1)
        self.assertEqual(len(trace.events), 1)
        event = trace.events[0]
        self.assertEqual(event["evicted_cid"], 2)  # oldest non-active, not active c0
        self.assertEqual(event["evicted_last"], 3)
        self.assertEqual(event["age_at_eviction"], 7)
        self.assertEqual(event["active_before"], 0)
        self.assertTrue(event["lru_expected"])
        self.assertEqual(event["created_cids"], [3])
        # Even when the active cause is the least recently touched, it is excluded.
        model2 = LatentModel(0, capacity=2)
        model2.causes, model2.active, model2.tick = [cause0, cause1], 0, 10
        trace2 = mem_growth2._EvictionTrace(model2, 5)
        trace2.attach()
        try:
            model2._append_cause()
        finally:
            trace2.detach()
        self.assertEqual(trace2.events[0]["evicted_cid"], 1)
        self.assertTrue(trace2.events[0]["lru_expected"])

    def test_organism_size_excludes_world_harness_and_diagnostics(self):
        resident = i1_life._i1e_resident("minimal", self.env, 0)
        resident.stages = ["stage1", "stage2"]
        first = {"state_bytes": len(pickle.dumps(resident)),
                 "python_current_bytes": mem_growth._python_bytes(resident)}
        mem_growth2._extra_checkpoint(resident, first)
        self.assertGreater(first["organism_state_bytes"], 0)
        self.assertGreater(first["organism_python_bytes"], 0)
        self.assertGreaterEqual(first["benchmark_state_bytes"], 0)
        self.assertEqual(first["benchmark_state_bytes"],
                         first["state_bytes"] - first["organism_state_bytes"])
        self.assertEqual(first["benchmark_python_bytes"],
                         first["python_current_bytes"] - first["organism_python_bytes"])
        self.assertGreaterEqual(first["benchmark_python_bytes"], 0)
        self.assertGreater(first["world_state_bytes"], 0)
        self.assertIn("world_env", first["benchmark_fields"])
        self.assertIn("model", first["organism_fields"])
        self.assertEqual(first["cause_capacity"], 4)
        self.assertEqual(first["max_cause_pairs"], 0)
        self.assertFalse(first["context_limit_reached"])
        self.assertFalse(first["rule_limit_reached"])
        # Harness/world/diagnostic changes must not enter organism size.
        resident.stages = ["stage1", "stage2", "stage3", "stage4", "stage5"]
        resident.name = "renamed"
        resident.seed = 99
        resident.env = i1_env.world("val", 1)
        resident.transition.stats["lived"] = 999999
        resident.transition.last_path = "new"
        resident.transition.last_nodes = 999
        resident.transition.invalidations = 42
        resident.voi.train_ns = 123456789
        second = {"state_bytes": len(pickle.dumps(resident)),
                  "python_current_bytes": mem_growth._python_bytes(resident)}
        mem_growth2._extra_checkpoint(resident, second)
        self.assertEqual(second["organism_state_bytes"],
                         first["organism_state_bytes"])
        self.assertEqual(second["organism_python_bytes"],
                         first["organism_python_bytes"])
        self.assertNotEqual(second["benchmark_state_bytes"],
                            first["benchmark_state_bytes"])
        self.assertEqual(len(resident.stages), 5)
        # Learned model/VOI state must enter the organism snapshot.
        learner = i1_life._i1e_resident("minimal", self.env, 0)
        before = mem_growth2._organism_snapshot(learner)
        item, op = i1_env.heldout_pairs("val", 0, 1)[0]
        learner.transition.observe(item, op, self.env.apply(item, op))
        after_model = mem_growth2._organism_snapshot(learner)
        self.assertNotEqual(before["model"], after_model["model"])
        learner.voi.counts[0][0] += 3
        learner.voi.counts[0][1] += 4
        after_voi = mem_growth2._organism_snapshot(learner)
        self.assertEqual(after_voi["voi"]["counts"][0], [3, 4])
        ceiling = i1_life._i1e_resident("ceiling", self.env, 0)
        ceiling.voi._hidden = 1
        ceil_snapshot = mem_growth2._organism_snapshot(ceiling)
        self.assertEqual(ceil_snapshot["voi"], {"type": "PrivilegedVoiAgent"})
        self.assertEqual(ceil_snapshot["model"], {"type": "TrueRules"})

    def test_restore_state_and_action_hashes_match_and_change_with_state(self):
        resident = i1_life._i1e_resident("minimal", self.env, 0)
        probes = i1_env.heldout_pairs("val", 0, mem_growth2.RESTORE_PAIRS)
        task = i1_env.a_tasks("val", 0, 1, self.env.rules)[0]
        reverse = i1_life.skill_i0._reverse(self.env.rules)
        check = mem_growth2._restore_check(resident, probes, self.env, task, reverse)
        self.assertTrue(check["state_hash_match"])
        self.assertTrue(check["action_hash_match"])
        self.assertTrue(check["restore_ok"])
        self.assertGreater(check["state_bytes"], 0)
        changed = copy.deepcopy(resident)
        item, op = probes[0]
        changed.transition.observe(item, op, self.env.apply(item, op))
        other = mem_growth2._restore_check(changed, probes, self.env, task, reverse)
        self.assertNotEqual(check["state_hash"], other["state_hash"])

    def test_cycle_rates_extract_existing_stage_fields(self):
        stages = {
            "stage1": {"knowledge_accuracy": 0.5},
            "stage2": {"solved_rate": 0.75},
            "stage3": {"success": 0.8},
            "stage4_r2": {"policies": {"resident_discover": {"success": 0.4}}},
            "stage5": {"unchanged_accuracy": 0.6, "changed_accuracy": 0.3},
            "stage6": {"after_solved_rate": 0.2, "fresh_solved_rate": 0.1},
        }
        rates = mem_growth2._cycle_rates(stages)
        self.assertEqual(rates["knowledge_accuracy"], 0.5)
        self.assertEqual(rates["stage4_success"], 0.4)
        self.assertEqual(rates["stage5_changed"], 0.3)
        self.assertEqual(rates["stage6_fresh"], 0.1)
        self.assertEqual(set(rates), set(mem_growth2.TASK_FIELDS))

    def test_task_degradation_and_tail_stabilization_thresholds(self):
        trace = []
        for cycle in range(1, 9):
            trace.append({"cycle": cycle, "knowledge_accuracy": 1.0 if cycle <= 4 else 0.7,
                          "stage2_solved_rate": 0.8 if cycle <= 4 else 0.75,
                          "stage3_success": 0.5 if cycle <= 4 else 0.8})
        trends = mem_growth2._task_trends(trace)
        self.assertEqual(trends["knowledge_accuracy"]["verdict"], "degraded")
        self.assertEqual(trends["stage2_solved_rate"]["verdict"], "inconclusive")
        self.assertEqual(trends["stage3_success"]["verdict"], "improved")
        flat = []
        rising = []
        slowing = []
        for cycle in range(1, 65):
            experiences = 100 * cycle
            flat.append({"cycle": cycle, "experiences": experiences, "x": 5})
            rising.append({"cycle": cycle, "experiences": experiences, "x": 2.0 * cycle})
            x = 2.0 * cycle if cycle <= 32 else 64.0 + 0.2 * (cycle - 32)
            slowing.append({"cycle": cycle, "experiences": experiences, "x": x})
        self.assertEqual(mem_growth2._tail_from_trace(flat, "x", 64)["verdict"],
                         "stabilized")
        self.assertEqual(mem_growth2._tail_from_trace(rising, "x", 64)["verdict"],
                         "not_stabilized")
        self.assertEqual(mem_growth2._tail_from_trace(slowing, "x", 64)["verdict"],
                         "slowing")
        # Non-positive early slope cannot yield slowing; ratio is undefined there.
        falling = []
        falling_stable = []
        for cycle in range(1, 65):
            experiences = 100 * cycle
            if cycle <= 32:
                y_fall = 100.0 - 2.0 * cycle
                y_rise = 10.0 + 0.5 * cycle
            else:
                y_fall = 36.0 + 3.0 * (cycle - 32)
                y_rise = 26.0 - 0.5 * (cycle - 32)
            falling.append({"cycle": cycle, "experiences": experiences, "x": y_fall})
            falling_stable.append({"cycle": cycle, "experiences": experiences,
                                   "x": y_rise})
        neg = mem_growth2._tail_from_trace(falling, "x", 64)
        self.assertIsNone(neg["ratio"])
        self.assertEqual(neg["verdict"], "not_stabilized")
        pos_stable = mem_growth2._tail_from_trace(falling_stable, "x", 64)
        self.assertLess(pos_stable["ratio"], 0.0)
        self.assertEqual(pos_stable["verdict"], "stabilized")
        self.assertEqual(
            mem_growth2._stab_summary_verdict(["stabilized", "not_stabilized"]),
            "not_stabilized")
        self.assertEqual(
            mem_growth2._stab_summary_verdict(["stabilized", "slowing"]), "slowing")
        self.assertEqual(
            mem_growth2._stab_summary_verdict(["stabilized", "stabilized"]),
            "stabilized")
        self.assertEqual(
            mem_growth2._stab_summary_verdict(["unmeasured", "stabilized"]),
            "unmeasured")

    def test_short_long_life_run_reports_mechanism_fields_and_restore(self):
        row = mem_growth2._run_one(("val", "cyclic", 0, 0, "minimal", 1, (1, 2)))
        self.assertEqual(row["cycles"], 2)
        self.assertEqual(sorted(row["checkpoints"], key=int), ["1", "2"])
        self.assertEqual(len(row["trace"]), 2)
        self.assertEqual(len(row["rates_trace"]), 2)
        self.assertTrue(row["restore_all_ok"])
        for length in ("1", "2"):
            check = row["checkpoints"][length]["restore_check"]
            self.assertTrue(check["state_hash_match"])
            self.assertTrue(check["action_hash_match"])
            self.assertTrue(check["restore_ok"])
        final = row["checkpoints"]["2"]
        self.assertGreater(final["organism_state_bytes"], 0)
        self.assertGreater(final["organism_python_bytes"], 0)
        self.assertEqual(final["benchmark_state_bytes"],
                         final["state_bytes"] - final["organism_state_bytes"])
        self.assertEqual(final["benchmark_python_bytes"],
                         final["python_current_bytes"] - final["organism_python_bytes"])
        self.assertGreaterEqual(final["stage_log"], 0)
        self.assertIn("max_cause_pairs", final)
        self.assertIn("evictions", final)
        summary = mem_growth2._summarize([row], ("cyclic",), ("minimal",), (1, 2))
        self.assertEqual(len(summary), 1)
        self.assertTrue(summary[0]["restore"]["all_ok"])
        self.assertEqual(summary[0]["evictions"]["total"], row["evictions"])
        self.assertIn("organism_state_bytes", summary[0]["final"])

    def test_agent_variants_have_no_oracle_and_ceiling_is_marked(self):
        minimal = i1_life._i1e_resident("minimal", self.env, 0)
        current = i1_life._i1e_resident("current", self.env, 0)
        ceiling = i1_life._i1e_resident("ceiling", self.env, 0)
        for resident in (minimal, current):
            self.assertNotIsInstance(resident.transition.model, TrueRules)
            self.assertFalse(getattr(resident.voi, "privileged", False))
        self.assertIsInstance(ceiling.transition.model, TrueRules)
        self.assertTrue(getattr(ceiling.voi, "privileged", False))
        self.assertNotIn("ceiling", mem_growth2.AGENT_VARIANTS)

    def test_test_split_refused_by_api_and_cli(self):
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                mem_growth2.evaluate(split, worlds=1, control_worlds=1, seeds=(0,),
                                     regimes=("cyclic",), variants=("minimal",),
                                     lengths=(1,), jobs=1, isolate=False)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = mem_growth2.main(
                ["--split", "test", "--worlds", "1", "--control-worlds", "1",
                 "--seeds", "0", "--regimes", "cyclic", "--variants", "minimal",
                 "--lengths", "1", "--jobs", "1", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())

    def test_mem_growth_accepts_extended_length_bound(self):
        # Backward-compatible extension: MEM1 validates up to 128 but still refuses test.
        with self.assertRaises(ValueError):
            mem_growth.evaluate("test", worlds=1, seeds=(0,), regimes=("stable",),
                                variants=("minimal",), lengths=(128,), jobs=1,
                                isolate=False)


if __name__ == "__main__":
    unittest.main()
