"""Acceptance tests for E5a step 2: free acquisition, learning, controls and causal checks."""
from __future__ import annotations
import unittest
from lab import e5a_agents, e5a_learn
from lab.e5a import E5a


class FreeAcquisitionTest(unittest.TestCase):
    def test_free_environment_agents_and_learning_budget(self):
        free = E5a(9, delivered=False)
        self.assertFalse(free.episode("val", 0).begin().forced)
        with self.assertRaises(ValueError):
            e5a_learn.evaluate_free(E5a(9), e5a_learn.ScriptedProbeAgent(), "val", 1)
        with self.assertRaises(ValueError):
            e5a_learn.evaluate_free(free, e5a_learn.ScriptedProbeAgent(), "test", 1)
        self.assertEqual(set(e5a_learn.AGENT_NAMES),
                         {"learner", "learner_reset", "retry_planner", "cheap_automaton",
                          "random", "probe_reference", "privileged"})
        agent = e5a_learn.LearnedProbeAgent(seed=0)
        result = e5a_learn.evaluate_free(free, agent, "val", 20)
        self.assertEqual(agent.updates, 20)
        self.assertNotEqual((agent.weight, agent.baseline), (0.0, 0.0))
        self.assertGreater(result.probes_before_need, 0.0)
        self.assertTrue(0.0 <= result.out_of_view <= result.success <= 1.0)
        reset = e5a_learn.LearnedProbeAgent(seed=0, reset_each=True)
        e5a_learn.evaluate_free(free, reset, "val", 20)
        self.assertEqual(reset.updates, 0)
        self.assertFalse(hasattr(agent, "set_episode"))
        self.assertTrue(e5a_learn.ScriptedProbeAgent().scripted)
        self.assertFalse(e5a_learn.ScriptedProbeAgent().learning)
        self.assertTrue(e5a_learn.FreePrivilegedAgent().privileged)

    def test_scripted_reference_ceiling_causal_and_transfer(self):
        free = E5a(9, delivered=False)
        reference = e5a_learn.evaluate_free(free, e5a_learn.ScriptedProbeAgent(), "val", 20)
        random = e5a_learn.evaluate_free(free, e5a_agents.RandomAgent(0), "val", 20)
        self.assertGreaterEqual(reference.success - random.success, 0.2)
        self.assertGreater(reference.out_of_view, 0.0)
        self.assertGreater(reference.probes_before_need, 0.0)
        ceiling = e5a_learn.evaluate_free(free, e5a_learn.FreePrivilegedAgent(), "val", 20)
        self.assertEqual(ceiling.success, 1.0)
        standard = e5a_learn.evaluate_free(free, e5a_learn.ScriptedProbeAgent(), "val", 100)
        causal = e5a_learn.evaluate_free(E5a(9, causal=True, delivered=False),
                                         e5a_learn.ScriptedProbeAgent(), "val", 100)
        self.assertGreaterEqual(standard.success - causal.success, 0.2)
        self.assertGreaterEqual(standard.out_of_view - causal.out_of_view, 0.2)
        open_ref = e5a_learn.evaluate_free(E5a(9, "open", delivered=False),
                                           e5a_learn.ScriptedProbeAgent(), "val", 20)
        open_random = e5a_learn.evaluate_free(E5a(9, "open", delivered=False),
                                              e5a_agents.RandomAgent(0), "val", 20)
        self.assertGreaterEqual(open_ref.success - open_random.success, 0.2)

    def test_determinism_curve_and_cross_episode_learning(self):
        free = E5a(9, delivered=False)
        first = e5a_learn.evaluate_free(free, e5a_learn.LearnedProbeAgent(0), "val", 10)
        second = e5a_learn.evaluate_free(free, e5a_learn.LearnedProbeAgent(0), "val", 10)
        self.assertEqual((first.trace_sha256, first.success, first.worlds),
                         (second.trace_sha256, second.success, second.worlds))
        curve = e5a_learn.learning_curve(first, block=5)
        self.assertEqual((len(curve), sum(c["episodes"] for c in curve)), (2, 10))
        rows = e5a_learn.run(E5a(9, "open", delivered=False),
                             ("learner", "learner_reset"), "val", 20, (0, 1, 2),
                             block=20, lives=5)
        medians = {r["agent"]: r for r in e5a_learn.medians(rows)}
        self.assertGreater(medians["learner"]["probes_before_need"],
                           medians["learner_reset"]["probes_before_need"])
        learner_rows = [r for r in rows if r["agent"] == "learner"]
        first_probe = sorted(r["curve"][0]["probes_before_need"] for r in learner_rows)[1]
        last_probe = sorted(r["curve"][-1]["probes_before_need"] for r in learner_rows)[1]
        self.assertGreater(last_probe, first_probe)

    def test_training_cost_updates_worlds_and_helpers(self):
        free = E5a(9, delivered=False)
        rows = e5a_learn.run(free, ("learner", "learner_reset", "random"),
                             "val", 20, (0, 1), block=10)
        medians = {r["agent"]: r for r in e5a_learn.medians(rows)}
        self.assertGreater(medians["learner"]["updates"], 0.0)
        self.assertEqual(medians["learner_reset"]["updates"], 0.0)
        self.assertEqual(medians["random"]["updates"], 0.0)
        self.assertGreater(medians["learner"]["train_cpu_us"], 0.0)
        self.assertEqual(medians["learner_reset"]["train_cpu_us"], 0.0)
        self.assertEqual(medians["random"]["train_cpu_us"], 0.0)
        self.assertTrue(all("worlds" in row and len(row["worlds"]) == 20 for row in rows))
        learner = [r for r in rows if r["agent"] == "learner"]
        self.assertTrue(all(r["weight"] is not None and r["baseline"] is not None
                            for r in learner))
        spread = {r["agent"]: r for r in e5a_learn.spread(rows)}
        self.assertEqual(spread["learner"]["worlds"], 20)
        curves = e5a_learn.curve_medians(rows)
        self.assertEqual(len(curves["learner"]), 2)
        ci = e5a_learn.paired_ci(rows, "learner", "learner_reset",
                                 "probes_before_need", samples=200)
        self.assertEqual(ci["worlds"], 20)
        self.assertLessEqual(ci["lo"], ci["hi"])


if __name__ == "__main__":
    unittest.main()
