"""MEM1 memory-growth study: mechanism, structure growth, slopes, ceiling and refusal."""
import tempfile
import unittest
from pathlib import Path

from lab import i1_env, i1_life, mem_growth, perf_life
from lab.skill_i0 import TrueRules
from lab.skill_transfer import target_world


class MemGrowthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = i1_env.world("val", 0)
        cls.changed = target_world("val", 0, 2)
        stream = i1_env.knowledge_stream("val", 0, i1_env.KNOWLEDGE)
        heldout = i1_env.heldout_pairs("val", 0, i1_env.HELDOUT)
        pairs = i1_env.knowledge_stream("val", 0, 16)
        cls.checkpoints = {}
        cls.residents = {}
        for variant in mem_growth.VARIANTS:
            resident = i1_life._i1e_resident(variant, cls.env, 0)
            cls.residents[variant] = resident
            entries = []
            for cycle in (1, 2):
                env = cls.env if cycle == 1 else _WorldEnv(cls.changed)
                i1_life._stage1(resident, env, stream, heldout, learn=True)
                entries.append(mem_growth._checkpoint(
                    resident, pairs, cycle, 100 * cycle,
                    perf_life._rss()["rss_current_kib"], 0.0, 1.0, 100,
                    [100_000] * 10))
            cls.checkpoints[variant] = entries
        cls.slopes = {variant: mem_growth._slopes(entries, mem_growth.SLOPE_FIELDS)
                      for variant, entries in cls.checkpoints.items()}

    def test_checkpoints_measure_separate_memory_save_restore_and_cpu(self):
        for variant, entries in self.checkpoints.items():
            self.assertEqual([entry["cycle"] for entry in entries], [1, 2])
            for entry in entries:
                self.assertGreater(entry["state_bytes"], 0)
                self.assertGreater(entry["persistent_bytes"], 0)
                self.assertGreaterEqual(entry["planning_bytes"], 0)
                self.assertGreater(entry["rss_current_kib"], 0)
                self.assertGreater(entry["python_current_bytes"], 0)
                self.assertTrue(entry["state_restore_ok"])
                self.assertGreater(entry["state_save_cpu_ms"], 0.0)
                self.assertGreater(entry["state_restore_cpu_ms"], 0.0)
                self.assertGreater(entry["predict_cpu_us_mean"], 0.0)
                self.assertAlmostEqual(entry["cpu_resident_us_per_tick"], 10.0)
                self.assertLessEqual(entry["cpu_us_mean"], entry["cpu_us_max"])
                self.assertLessEqual(entry["cpu_us_p95"], entry["cpu_us_max"])
                self.assertGreater(entry["experiences"], 0)
                self.assertEqual(entry["replays"], 0)
                if variant == "ceiling":
                    self.assertEqual(entry["updates"], 0)
                else:
                    self.assertGreater(entry["updates"], 0)
                for key in ("contexts", "log", "model_entries", "cache",
                            "plan_entries", "stage_log", "model_pending"):
                    self.assertIsInstance(entry[key], int)
                    self.assertGreaterEqual(entry[key], 0)
                self.assertEqual(entry["stage_log"], entry["cycle"])

    def test_control_log_grows_while_default_log_is_bounded(self):
        minimal, current, ceiling = (self.checkpoints[name]
                                     for name in ("minimal", "current", "ceiling"))
        self.assertEqual(minimal[-1]["log"], 0)
        self.assertEqual(ceiling[-1]["log"], 0)
        self.assertGreater(current[-1]["log"], current[0]["log"])
        self.assertGreater(current[-1]["contexts"], minimal[-1]["contexts"])
        self.assertGreater(self.slopes["current"]["log"]["slope_second"], 0)
        self.assertNotEqual(self.slopes["current"]["log"]["verdict"], "bounded")
        self.assertEqual(self.slopes["minimal"]["log"]["verdict"], "bounded")
        self.assertEqual(self.slopes["ceiling"]["model_entries"]["verdict"], "bounded")
        self.assertGreater(minimal[-1]["model_entries"], 0)
        self.assertEqual(minimal[-1]["cache"], 0)

    def test_planning_state_is_temporary_and_separate(self):
        resident = self.residents["minimal"]
        resident.transition.start_task()
        resident.transition.decide((0, 0, 0, 0, 0, 0, 0, 0),
                                   (1, 1, 1, 1, 1, 1, 1, 1))
        live = mem_growth._structures(resident)
        live_planning = mem_growth.long_life._planning_bytes(resident.transition)
        resident.transition.end_task()
        idle = mem_growth._structures(resident)
        self.assertGreater(live["plan_entries"], idle["plan_entries"])
        self.assertGreaterEqual(live_planning,
                                mem_growth.long_life._planning_bytes(
                                    resident.transition))
        self.assertEqual(idle["plan_entries"], 0)

    def test_no_oracle_inside_agent_variants_and_marked_ceiling(self):
        self.assertEqual(self.residents["minimal"].transition.model.__class__.__name__,
                         "LatentModel")
        for variant in mem_growth.AGENT_VARIANTS:
            resident = self.residents[variant]
            self.assertNotIsInstance(resident.transition.model, TrueRules)
            self.assertFalse(getattr(resident.voi, "privileged", False))
        ceiling = self.residents["ceiling"]
        self.assertIsInstance(ceiling.transition.model, TrueRules)
        self.assertTrue(getattr(ceiling.voi, "privileged", False))

    def test_world_schedules_are_stable_cyclic_and_variable(self):
        self.assertEqual({mem_growth.world_index("stable", 1, c, 3) for c in range(5)},
                         {1})
        self.assertEqual([mem_growth.world_index("cyclic", 1, c, 3) for c in range(4)],
                         [1, 4, 1, 4])
        self.assertEqual([mem_growth.world_index("variable", 1, c, 3) for c in range(3)],
                         [1, 4, 7])
        with self.assertRaises(ValueError):
            mem_growth.world_index("other", 0, 0, 1)

    def test_slope_classification_and_world_intervals(self):
        checkpoints = [{"cycle": c, "experiences": 100 * c, "ticks": 100 * c,
                        "bounded": 10, "linear": 10 * c,
                        "sublinear": int(20 * (c ** 0.3))} for c in range(1, 17)]
        slopes = mem_growth._slopes(checkpoints, ("bounded", "linear", "sublinear"))
        self.assertEqual(slopes["bounded"]["verdict"], "bounded")
        self.assertEqual(slopes["linear"]["verdict"], "unbounded_linear")
        self.assertEqual(slopes["sublinear"]["verdict"], "unbounded_sublinear")
        self.assertEqual(slopes["linear"]["x_basis"], "experiences_per_1000")
        self.assertGreater(slopes["linear"]["slope_second"], 0)
        rows = []
        for world, multiplier in ((0, 1), (1, 3)):
            rows.append({
                "regime": "stable", "variant": "minimal", "world": world, "seed": 0,
                "privileged": False,
                "checkpoints": {"16": {"log": 2 * multiplier}},
                "slopes": {metric: {key: multiplier * val
                                    for key, val in slopes["linear"].items()
                                    if key in ("slope_first", "slope_second", "ratio",
                                               "delta")}
                           for metric in mem_growth.SLOPE_FIELDS},
                "task_rates": {"stage2_solved_rate": 0.5},
            })
        summary = mem_growth._summarize(rows, ("stable",), ("minimal",), (1, 16))
        metric = summary[0]["metrics"]["log"]
        self.assertEqual(metric["verdict"], "unbounded_linear")
        self.assertEqual(metric["final"]["min"], 2)
        self.assertEqual(metric["final"]["max"], 6)
        self.assertEqual(metric["world_classes"], {"unbounded_linear": 2})

    def test_test_split_refused_by_api_and_cli(self):
        for split in ("test", "train"):
            with self.assertRaises(ValueError):
                mem_growth.evaluate(split, worlds=1, seeds=(0,), regimes=("stable",),
                                    variants=("minimal",), lengths=(1,),
                                    jobs=1, isolate=False)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "refused.json"
            code = mem_growth.main(["--split", "test", "--worlds", "1", "--seeds", "0",
                                    "--regimes", "stable", "--variants", "minimal",
                                    "--lengths", "1", "--jobs", "1", "--out", str(out)])
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())


class _WorldEnv:
    def __init__(self, rules):
        self.rules = rules

    def apply(self, item, op):
        return self.rules.apply(item, op)
