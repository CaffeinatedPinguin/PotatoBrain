"""Acceptance tests for ab1: behavioural material abstraction, controls and refusal."""
from __future__ import annotations
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from lab import skill_abstraction as sa


class FirstRng:
    """Deterministic tie-break: always take the first option."""
    def choice(self, options):
        return options[0]

    def randrange(self, stop):
        return 0


def run_episode(agent, episode):
    """Drive one episode and return (reward, steps)."""
    agent.reset()
    session = episode.begin()
    if getattr(agent, "privileged", False) and hasattr(agent, "set_episode"):
        agent.set_episode(episode)
    done, reward, steps = False, 0, 0
    while not done:
        observation = session.observation()
        action = agent.act(observation)
        reward, done = session.step(action)
        agent.observe(reward, done)
        steps += 1
    return reward, steps


def prime(agent, need=0, material=0, appearance=None):
    agent.reset_life()
    agent.prototypes = set(sa.SIGNATURES)
    agent.need_sig = {need: sa.SIGNATURES[material]}
    if appearance is not None and hasattr(agent, "appearance_sig"):
        agent.appearance_sig = {appearance: sa.SIGNATURES[material]}
    agent.reset()


class AbstractionEnvironmentTest(unittest.TestCase):
    def test_test_split_is_refused_everywhere_and_cli_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = sa.main(["--split", "test", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
            with self.assertRaises(ValueError):
                sa.evaluate("test", worlds=1, seeds=(0,))
            with self.assertRaises(ValueError):
                sa.episodes("test", 0)
            accepted = Path(tmp) / "val.json"
            code = sa.main(["--split", "val", "--worlds", "1", "--seeds", "0",
                            "--agents", "prototypes,ceiling", "--experience", "1",
                            "--transfer", "1", "--out", str(accepted)])
            self.assertEqual(code, 0)
            report = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["agents"]), ("val", ["prototypes", "ceiling"]))
            self.assertEqual(len(report["rows"]), 2)
            self.assertEqual(len(report["by_seed"]), 2)

    def test_world_determinism_session_observation_and_budget(self):
        for split in ("val", "train"):
            self.assertEqual(sa.episodes(split, 0), sa.episodes(split, 0))
        experience, transfer = sa.episodes("val", 0)
        self.assertEqual(len(experience), sa.EXPERIENCE)
        self.assertEqual(len(transfer), len(sa.KINDS) * sa.TRANSFER)
        self.assertEqual(sorted(ep.kind for ep in transfer),
                         sorted(k for k in sa.KINDS for _ in range(sa.TRANSFER)))
        self.assertTrue(all(ep.kind == "experience" for ep in experience))
        first = experience[0]
        session = first.begin()
        observation = session.observation()
        self.assertEqual(len(observation), sa.OBSERVATION_SIZE)
        self.assertEqual(observation[:sa.OBJECTS], first.appearances)
        self.assertEqual(observation[sa.OBJECTS], first.need)
        self.assertEqual(observation[sa.OBJECTS + 1: sa.OBJECTS + 4], (-1, -1, -1))
        self.assertEqual(observation[-1], sa.BUDGET)
        probe_object, probe_action = 0, 1
        action = probe_object * sa.PROBES + probe_action
        self.assertEqual(session.step(action)[0], 0)
        reaction = session.observation()[sa.OBJECTS + 3]
        self.assertEqual(reaction, sa.SIGNATURES[first.materials[0]][1])
        with self.assertRaises(ValueError):
            session.step(99)
        while True:
            reward, done = session.step(action)
            if done:
                break
        self.assertEqual((reward, session._done), (0, True))
        with self.assertRaises(RuntimeError):
            session.step(0)
        target = first.materials.index(first.target_material)
        fresh = first.begin()
        self.assertEqual(fresh.step(sa.CHOOSE_BASE + target), (1, True))
        wrong = next(i for i, m in enumerate(first.materials) if m != first.target_material)
        self.assertEqual(first.begin().step(sa.CHOOSE_BASE + wrong), (0, True))
        with self.assertRaises(ValueError):
            sa.episodes("foo", 0)
        with self.assertRaises(ValueError):
            sa.episodes("val", -1)

    def test_transfer_categories_and_appearance_trap(self):
        experience, transfer = sa.episodes("val", 0)
        seen = {}
        for episode in experience:
            for appearance, material in zip(episode.appearances, episode.materials):
                seen.setdefault(appearance, material)
        fresh_seen = set()
        for episode in transfer:
            for appearance in episode.appearances:
                if appearance not in seen:
                    self.assertNotIn(appearance, fresh_seen)
                    fresh_seen.add(appearance)
        for kind in sa.KINDS:
            group = [episode for episode in transfer if episode.kind == kind]
            self.assertEqual(len(group), sa.TRANSFER)
            for episode in group:
                self.assertIn(episode.target_material, episode.materials)
                if kind == "new_look":
                    self.assertTrue(all(a not in seen for a in episode.appearances))
                elif kind == "trap":
                    stale = [a for a, m in zip(episode.appearances, episode.materials)
                             if a in seen and seen[a] != m]
                    self.assertTrue(stale)
                elif kind == "same_look":
                    self.assertTrue(any(a in seen for a in episode.appearances))
        # trap object really has an experienced appearance with another material
        traps = [episode for episode in transfer if episode.kind == "trap"]
        self.assertTrue(any(a in seen and seen[a] != m
                            for episode in traps
                            for a, m in zip(episode.appearances, episode.materials)))


class MechanismTest(unittest.TestCase):
    def test_prototype_agent_builds_behaviour_clusters_and_need_map(self):
        agent = sa.PrototypeAgent(0)
        agent.reset_life()
        for signature in sa.SIGNATURES:
            agent.reset()
            agent._appearances = (-1,) * sa.OBJECTS
            agent._record_reaction(0, 0, signature[0])
            agent._record_reaction(0, 1, signature[1])
        self.assertEqual(agent.prototypes, set(sa.SIGNATURES))
        self.assertEqual(agent.prototype_updates, 4)
        for episode in sa.episodes("val", 0)[0]:
            run_episode(agent, episode)
        expected = {ep.need: sa.SIGNATURES[ep.target_material]
                    for ep in sa.episodes("val", 0)[0]}
        self.assertGreater(agent.updates, 0)
        self.assertGreater(agent.train_ns, 0)
        self.assertTrue(agent.need_sig)
        for need, signature in agent.need_sig.items():
            self.assertEqual(signature, expected[need])

    def test_behaviour_clusters_pick_by_observed_signature_not_appearance(self):
        # object 0 looks like the previously rewarding appearance but has a different
        # material; object 1 is a new look with the right material.
        episode = sa.Episode("trap", 0, (8, 9, 10, 11), (1, 0, 2, 3), 0, 0)
        behaviour = sa.PrototypeAgent(0)
        prime(behaviour, need=0, material=0)
        behaviour._rng = FirstRng()
        self.assertEqual(run_episode(behaviour, episode)[0], 1)
        appearance = sa.AppearanceMemoryAgent(0)
        prime(appearance, need=0, material=0, appearance=8)
        # trust stale appearance: 8 is remembered as material 0 (target), so it picks
        # object 0 although object 0 actually has material 1 (wrong).
        self.assertEqual(run_episode(appearance, episode)[0], 0)
        self.assertIn(8, appearance.appearance_sig)

    def test_random_grouping_ignores_reactions_and_no_oracle_in_residents(self):
        grouping = sa.RandomGroupingAgent(0)
        prime(grouping, need=0, material=0)
        grouping._rng = FirstRng()
        observation = (0, 1, 2, 3, 0, -1, -1, -1, sa.BUDGET)
        grouping._ingest(observation)
        # observed reaction (0,0) is replaced by the random group label (0,0);
        # a second observation with the opposite reaction gives the same label.
        grouping._record_reaction(0, 0, 0)
        grouping._record_reaction(0, 1, 0)
        self.assertEqual((grouping._partial[0][0], grouping._partial[0][1]), (0, 0))
        grouping.reset()
        grouping.prototypes = set()
        grouping._ingest(observation)
        grouping._record_reaction(0, 0, 1)
        grouping._record_reaction(0, 1, 1)
        self.assertIn((grouping._partial[0][0], grouping._partial[0][1]),
                      grouping.prototypes)
        for name in ("prototypes", "no_prototypes", "appearance_memory",
                     "no_transfer", "random_grouping"):
            agent = sa.AGENT_FACTORIES[name](0)
            self.assertFalse(getattr(agent, "privileged", False))
            self.assertFalse(getattr(agent, "provided", False))
            self.assertFalse(hasattr(agent, "set_episode"))
        ceiling = sa.AGENT_FACTORIES["ceiling"](0)
        self.assertTrue(ceiling.privileged and ceiling.provided)

    def test_controls_learning_costs_and_per_seed_rows(self):
        report = sa.evaluate("val", worlds=10, seeds=(0, 1, 2))
        summary = {s["agent"]: s for s in report["summary"]}
        self.assertEqual(len(report["rows"]), 180)
        self.assertEqual(set(summary), set(sa.AGENT_NAMES))
        self.assertTrue(summary["ceiling"]["provided"])
        self.assertEqual(summary["ceiling"]["transfer_success"], 1.0)
        self.assertEqual(summary["ceiling"]["updates"], 0)
        self.assertGreaterEqual(summary["prototypes"]["prototypes"], 3)
        self.assertEqual(summary["no_prototypes"]["prototypes"], 0)
        self.assertEqual(summary["no_prototypes"]["prototype_updates"], 0)
        self.assertGreater(summary["no_prototypes"]["need_updates"], 0)
        self.assertGreater(summary["prototypes"]["experiences"],
                           summary["no_transfer"]["experiences"])
        self.assertGreater(summary["prototypes"]["updates"], 0)
        for entry in report["summary"]:
            self.assertEqual(entry["updates"], entry["prototype_updates"]
                             + entry["need_updates"] + entry["appearance_updates"])
        for row in report["rows"]:
            self.assertEqual(row["replays"], 0)
            self.assertEqual(row["updates"], row["prototype_updates"]
                             + row["need_updates"] + row["appearance_updates"])
            self.assertGreaterEqual(row["experiences"], 0)
            self.assertGreater(row["cpu_us_per_step"], 0)
        self.assertGreaterEqual(summary["prototypes"]["new_look"]
                                - summary["no_transfer"]["new_look"], 0.2)
        self.assertGreaterEqual(summary["prototypes"]["trap"]
                                - summary["appearance_memory"]["trap"], 0.2)
        self.assertGreaterEqual(summary["prototypes"]["transfer_success"]
                                - summary["random_grouping"]["transfer_success"], 0.2)
        keys = ("experience_success", *sa.KINDS, "transfer_success",
                "wrong_generalizations", "experiences", "transfer_experiences",
                "updates", "prototype_updates", "need_updates", "appearance_updates",
                "prototypes", "appearance_entries", "memory_entries",
                "cpu_us_per_step", "update_cpu_us")
        for entry in report["summary"]:
            print("AB1-S", entry["agent"], entry["provided"],
                  " | ".join(str(round(entry[key], 4)) if isinstance(entry[key], float)
                             else str(entry[key]) for key in keys))
        for entry in report["by_seed"]:
            print("AB1-B", entry["agent"], entry["seed"],
                  " | ".join(str(round(entry[key], 4)) if isinstance(entry[key], float)
                             else str(entry[key]) for key in
                             ("same_look", "new_look", "trap", "transfer_success",
                              "wrong_generalizations", "experiences", "updates",
                              "prototype_updates", "need_updates", "appearance_updates",
                              "prototypes", "memory_entries", "cpu_us_per_step",
                              "update_cpu_us")))
        print("AB1-M", json.dumps(report["manifest"], sort_keys=True))
        repeat = sa.evaluate("val", worlds=1, seeds=(0,), agents=("prototypes", "ceiling"),
                             experience=4, transfer=1)
        again = sa.evaluate("val", worlds=1, seeds=(0,), agents=("prototypes", "ceiling"),
                            experience=4, transfer=1)
        self.assertEqual([r["trace_sha256"] for r in repeat["rows"]],
                         [r["trace_sha256"] for r in again["rows"]])


class AB2Test(unittest.TestCase):
    def test_ab2_refuses_test_split_and_cli_writes_nothing(self):
        with self.assertRaises(ValueError):
            sa.episodes2("test", 0)
        with self.assertRaises(ValueError):
            sa.evaluate_ab2("test", worlds=1, seeds=(0,), new_episodes=1)
        with self.assertRaises(ValueError):
            sa.episodes2("val", 0, noise=0.7, dropout=0.4)
        with self.assertRaises(ValueError):
            sa.Episode("application", 0, (1, 2, 3, 4), (0, 1, 2, 3), 0, 0, noise=1.5)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = sa.main(["--protocol", "ab2", "--split", "test",
                                "--worlds", "1", "--seeds", "0",
                                "--new-episodes", "1", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
            accepted = Path(tmp) / "val-ab2.json"
            code = sa.main(["--protocol", "ab2", "--split", "val", "--worlds", "1",
                            "--seeds", "0", "--agents", "simple,ceiling",
                            "--experience", "2", "--new-episodes", "2",
                            "--out", str(accepted)])
            self.assertEqual(code, 0)
            report = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["agents"]),
                             ("val", ["simple", "ceiling"]))
            self.assertEqual(len(report["rows"]), 2)
            self.assertEqual(len(report["by_seed"]), 2)
            self.assertEqual(report["new_episodes"], 2)

    def test_ab2_noise_partial_reactions_and_fresh_unknown_application(self):
        discovery, application = sa.episodes2("val", 0, noise=0.15, dropout=0.15,
                                             new_episodes=6)
        repeat = sa.episodes2("val", 0, noise=0.15, dropout=0.15, new_episodes=6)
        self.assertEqual((discovery, application), repeat)
        self.assertEqual(len(discovery), sa.EXPERIENCE)
        self.assertEqual(len(application), 6)
        seen = {appearance for ep in discovery for appearance in ep.appearances}
        fresh = set()
        for episode in application:
            self.assertEqual(episode.kind, "application")
            self.assertEqual((episode.noise, episode.dropout), (0.15, 0.15))
            for appearance in episode.appearances:
                self.assertNotIn(appearance, seen)
                self.assertNotIn(appearance, fresh)
                fresh.add(appearance)
            self.assertEqual(episode.materials.count(episode.target_material), 1)
            decoy = episode.target_material ^ (sa.MATERIALS - 1)
            self.assertEqual(episode.materials.count(decoy), sa.OBJECTS - 1)
            self.assertNotIn(decoy, (episode.target_material,))
        # Missing reactions are -1 and flipped reactions invert the true probe bit.
        missing_episode = sa.Episode("application", 0, (1, 2, 3, 4),
                                     (0, 1, 2, 3), 0, 0, noise=0.0, dropout=1.0)
        session = missing_episode.begin()
        self.assertEqual(session.step(0), (0, False))
        self.assertEqual(session.observation()[sa.OBJECTS + 3], -1)
        flipped_episode = sa.Episode("application", 0, (1, 2, 3, 4),
                                     (0, 1, 2, 3), 0, 0, noise=1.0, dropout=0.0)
        session = flipped_episode.begin()
        session.step(0)
        true_bit = sa.SIGNATURES[0][0]
        self.assertEqual(session.observation()[sa.OBJECTS + 3], 1 - true_bit)
        agent = sa.NoPrototypeSetAgent(0)
        agent.reset_life()
        agent._ingest((0, 1, 2, 3, 0, 0, 0, -1, 4))
        self.assertEqual(agent._partial[0], {})
        # The deterministic noise stream actually drops and flips reactions.
        total = dropped = flipped = correct = 0
        for i in range(20):
            episode = sa.Episode("application", 0, (1, 2, 3, 4), (0, 1, 2, 3), 0, i,
                                 noise=0.25, dropout=0.25, noise_seed=i)
            session = episode.begin()
            for action in range(4):
                obj, probe = divmod(action, sa.PROBES)
                session.step(action)
                reaction = session.observation()[sa.OBJECTS + 3]
                total += 1
                if reaction == -1:
                    dropped += 1
                elif reaction != sa.SIGNATURES[episode.materials[obj]][probe]:
                    flipped += 1
                else:
                    correct += 1
        self.assertGreater(dropped, 0)
        self.assertGreater(flipped, 0)
        self.assertGreater(correct, 0)
        self.assertLess(dropped / total, 0.45)
        self.assertLess(flipped / total, 0.45)

    def test_ab2_simple_mechanism_and_threshold(self):
        agent = sa.NoPrototypeSetAgent(0)
        agent.reset_life()
        agent.reset()
        agent._taken = sa.CHOOSE_BASE
        agent._need = 0
        agent._chosen_sig = (0, 0)
        agent.observe(1, True)
        self.assertEqual(agent.need_sig[0], (0, 0))
        self.assertEqual(agent.prototypes, set())
        self.assertEqual(agent.prototype_updates, 0)
        self.assertEqual(agent.updates, agent.need_updates)
        agent._chosen_sig = (1, 1)
        agent.observe(0, True)
        self.assertIn((1, 1), agent.need_excluded[0])
        self.assertEqual(agent.memory_size(), 2)
        prototype = sa.PrototypeAgent(0)
        prototype.reset_life()
        prototype.reset()
        prototype._appearances = (-1,) * sa.OBJECTS
        prototype._record_reaction(0, 0, 1)
        prototype._record_reaction(0, 1, 0)
        self.assertEqual(prototype.prototypes, {(1, 0)})
        self.assertEqual(prototype.prototype_updates, 1)
        self.assertEqual(sa._first_streak([0, 1, 1, 1, 0], 3), 4)
        self.assertEqual(sa._first_streak([1, 1, 1], 3), 3)
        self.assertIsNone(sa._first_streak([1, 1, 0, 1, 1], 3))
        report = sa.evaluate_ab2("val", worlds=1, seeds=(0,),
                                 agents=("simple", "fresh", "no_transfer", "ceiling"),
                                 experience=4, new_episodes=6,
                                 noise=0.15, dropout=0.15)
        self.assertEqual(len(report["rows"]), 4)
        self.assertEqual(len(report["by_seed"]), 4)
        rows = {row["agent"]: row for row in report["rows"]}
        self.assertEqual(rows["fresh"]["discovery_experiences"], 0)
        self.assertIsNone(rows["fresh"]["discovery_success"])
        self.assertGreater(rows["simple"]["discovery_experiences"], 0)
        self.assertEqual(rows["ceiling"]["new_success"], 1.0)
        self.assertEqual(rows["ceiling"]["updates"], 0)
        self.assertTrue(rows["ceiling"]["threshold_reached"])
        self.assertEqual(rows["ceiling"]["new_episodes_to_threshold"], 3)
        self.assertEqual(rows["ceiling"]["new_experiences_to_threshold"], 3)
        for row in report["rows"]:
            self.assertEqual(row["replays"], 0)
            self.assertEqual(row["updates"], row["prototype_updates"]
                             + row["need_updates"] + row["appearance_updates"])
            self.assertLessEqual(row["new_experiences_to_threshold"],
                                 row["new_experiences"])
            self.assertGreater(row["cpu_us_per_step"], 0)
            self.assertGreater(row["memory_entries"], 0)
        summary = {entry["agent"]: entry for entry in report["summary"]}
        self.assertTrue(summary["ceiling"]["provided"])
        self.assertEqual(summary["ceiling"]["threshold_share"], 1.0)
        by_seed = {entry["agent"]: entry for entry in report["by_seed"]}
        self.assertEqual(by_seed["simple"]["seed"], 0)
        self.assertIn("threshold_share", by_seed["simple"])
        again = sa.evaluate_ab2("val", worlds=1, seeds=(0,),
                                agents=("simple", "fresh", "no_transfer", "ceiling"),
                                experience=4, new_episodes=6,
                                noise=0.15, dropout=0.15)
        self.assertEqual([row["trace_sha256"] for row in report["rows"]],
                         [row["trace_sha256"] for row in again["rows"]])

    def test_ab2_val_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ab2-val.json"
            code = sa.main(["--protocol", "ab2", "--split", "val",
                            "--worlds", "10", "--seeds", "0,1,2",
                            "--commit", "local", "--dirty", "no",
                            "--image", "python:3.13.18-slim", "--out", str(path)])
            self.assertEqual(code, 0)
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(report["rows"]),
                         10 * 3 * len(sa.AB2_ARMS))
        self.assertEqual(len(report["summary"]), len(sa.AB2_ARMS))
        self.assertEqual(len(report["by_seed"]), 3 * len(sa.AB2_ARMS))
        summary = {entry["agent"]: entry for entry in report["summary"]}
        self.assertTrue(summary["ceiling"]["provided"])
        self.assertEqual(summary["ceiling"]["new_success"], 1.0)
        self.assertEqual(summary["ceiling"]["updates"], 0)
        keys = ("discovery_success", "discovery_experiences", "new_success",
                "new_experiences", "new_experiences_to_threshold",
                "new_episodes_to_threshold", "threshold_share", "updates",
                "prototype_updates", "need_updates", "appearance_updates",
                "prototypes", "memory_entries", "cpu_us_per_step", "update_cpu_us",
                "new_update_cpu_us")
        for entry in report["summary"]:
            print("AB2-S", entry["agent"], entry["provided"],
                  " | ".join(str(round(entry[key], 4)) if isinstance(entry[key], float)
                             else str(entry[key]) for key in keys))
        seed_keys = ("new_success", "new_experiences_to_threshold",
                     "threshold_share", "updates", "need_updates",
                     "prototype_updates", "memory_entries")
        for entry in report["by_seed"]:
            print("AB2-B", entry["agent"], entry["seed"],
                  " | ".join(str(round(entry[key], 4)) if isinstance(entry[key], float)
                             else str(entry[key]) for key in seed_keys))
        print("AB2-M", json.dumps(report["manifest"], sort_keys=True))


def app_episode(need=0, appearances=(10, 11), materials=(0, 3), target_material=3,
                index=0, costs=(1, 4, 10, 20), available=(True,) * 4, **kwargs):
    return sa.AppEpisode(need, appearances, materials, target_material, index,
                         costs, available, **kwargs)


class AB3Test(unittest.TestCase):
    def test_ab3_refuses_test_split_and_cli_writes_nothing(self):
        with self.assertRaises(ValueError):
            sa.episodes3("test", 0)
        with self.assertRaises(ValueError):
            sa.evaluate_ab3("test", worlds=1, seeds=(0,), new_episodes=1)
        with self.assertRaises(ValueError):
            sa.episodes3("val", 0, noise=0.8, dropout=0.3)
        with self.assertRaises(ValueError):
            app_episode(costs=(0, 1, 1, 1))
        with self.assertRaises(ValueError):
            app_episode(available=(1, 1, 1, 1))
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = sa.main(["--protocol", "ab3", "--split", "test",
                                "--worlds", "1", "--seeds", "0",
                                "--new-episodes", "1", "--out", str(refused)])
            self.assertEqual(code, 2)
            self.assertFalse(refused.exists())
            accepted = Path(tmp) / "val-ab3.json"
            code = sa.main(["--protocol", "ab3", "--split", "val", "--worlds", "1",
                            "--seeds", "0", "--agents",
                            "voi,fresh,no_abstraction,appearance_memory,heuristic,ceiling",
                            "--experience", "2", "--new-episodes", "2",
                            "--out", str(accepted)])
            self.assertEqual(code, 0)
            report = json.loads(accepted.read_text(encoding="utf-8"))
            self.assertEqual((report["split"], report["agents"]),
                             ("val", list(sa.AB3_ARMS)))
            self.assertEqual(len(report["rows"]), len(sa.AB3_ARMS))
            self.assertEqual(len(report["by_seed"]), len(sa.AB3_ARMS))
            self.assertEqual(report["new_episodes"], 2)

    def test_ab3_new_application_complement_cost_availability(self):
        discovery, application = sa.episodes3("val", 0, noise=0.15, dropout=0.15,
                                              new_episodes=6)
        repeat = sa.episodes3("val", 0, noise=0.15, dropout=0.15, new_episodes=6)
        self.assertEqual((discovery, application), repeat)
        self.assertEqual(len(discovery), sa.EXPERIENCE)
        need_material = {}
        for episode in discovery:
            need_material.setdefault(episode.need, episode.target_material)
            self.assertEqual(need_material[episode.need], episode.target_material)
            self.assertEqual((episode.noise, episode.dropout), (0.15, 0.15))
        seen = {a for ep in discovery for a in ep.appearances}
        fresh = set()
        for episode in application:
            self.assertEqual(episode.kind, "application")
            self.assertEqual((episode.noise, episode.dropout), (0.15, 0.15))
            for appearance in episode.appearances:
                self.assertNotIn(appearance, seen)
                self.assertNotIn(appearance, fresh)
                fresh.add(appearance)
            source = need_material[episode.need]
            self.assertNotEqual(episode.target_material, source)
            self.assertEqual(episode.target_material, source ^ (sa.MATERIALS - 1))
            self.assertEqual(episode.materials.count(episode.target_material), 1)
            self.assertEqual(episode.materials.count(source), 1)
            self.assertEqual(sa.SIGNATURES[episode.target_material],
                             tuple(1 - b for b in sa.SIGNATURES[source]))
            self.assertEqual(len(episode.costs), sa.APP3_CHOOSE)
            self.assertTrue(all(c in sa.APP3_COST_OPTIONS for c in episode.costs))
            self.assertTrue(all(isinstance(a, bool) for a in episode.available))
        missing = app_episode(costs=(1, 2, 4, 8), noise=0.0, dropout=1.0)
        session = missing.begin()
        self.assertEqual(len(session.observation()), sa.APP3_OBSERVATION_SIZE)
        self.assertEqual(session.step(0), (0, False))
        self.assertEqual(session.observation()[sa.APP3_OBJECTS + 2], -1)
        self.assertEqual(session.step(sa.APP3_CHOOSE + 1), (19, True))
        flipped = app_episode(costs=(1, 2, 4, 8), noise=1.0, dropout=0.0)
        session = flipped.begin()
        session.step(0)
        self.assertEqual(session.observation()[sa.APP3_OBJECTS + 2],
                         1 - sa.SIGNATURES[0][0])
        session = app_episode(costs=(1, 2, 4, 8)).begin()
        session.step(0)
        with self.assertRaises(ValueError):
            session.step(0)
        unavailable = app_episode(available=(False, True, True, True))
        with self.assertRaises(ValueError):
            unavailable.begin().step(0)
        wrong = app_episode()
        session = wrong.begin()
        session.step(0)
        self.assertEqual(session.step(sa.APP3_CHOOSE)[0], -1)
        resident = sa.ApplicationVoiAgent(0, {0: (1, 1)}, "voi")
        self.assertFalse(getattr(resident, "privileged", False))
        self.assertFalse(getattr(resident, "provided", False))
        self.assertFalse(hasattr(resident, "set_episode"))
        lookup = sa.AppLookupAgent(0)
        self.assertFalse(getattr(lookup, "privileged", False))
        ceiling = sa.AppCeilingAgent()
        self.assertTrue(ceiling.privileged and ceiling.provided)

    def test_ab3_voi_cost_availability_and_target_learning(self):
        high = app_episode(appearances=(101, 102), costs=(100, 100, 100, 100))
        agent = sa.ApplicationVoiAgent(0, {0: (1, 1)}, "voi")
        agent.reset_life()
        agent.reset()
        self.assertGreaterEqual(agent.act(high.begin().observation()),
                                sa.APP3_CHOOSE)
        self.assertLessEqual(sa._voi_gain(0.5, 0, agent._q(0), 100), 0)
        low = app_episode(appearances=(101, 102), costs=(1, 1, 1, 1))
        agent.reset()
        action = agent.act(low.begin().observation())
        self.assertLess(action, sa.APP3_CHOOSE)
        obj, probe = divmod(action, sa.PROBES)
        self.assertGreater(sa._voi_gain(0.5, obj, agent._q(probe), 1), 0)
        self.assertGreater(agent.probes, 0)
        self.assertGreater(agent.info_cost, 0)
        blocked = app_episode(appearances=(101, 102), costs=(1, 1, 1, 1),
                              available=(False,) * 4)
        agent.reset()
        self.assertGreaterEqual(agent.act(blocked.begin().observation()),
                                sa.APP3_CHOOSE)
        heuristic = sa.ApplicationVoiAgent(0, {0: (1, 1)}, "heuristic")
        heuristic.reset_life()
        heuristic.reset()
        priced = app_episode(appearances=(101, 102), costs=(8, 4, 1, 2),
                             available=(False, True, True, True))
        session = priced.begin()
        first = heuristic.act(session.observation())
        self.assertEqual(first, 2)
        session.step(first)
        self.assertGreaterEqual(heuristic.act(session.observation()),
                                sa.APP3_CHOOSE)
        played = app_episode(appearances=(101, 102), costs=(1, 1, 1, 1))
        session = played.begin()
        agent.reset()
        done = False
        while not done:
            action = agent.act(session.observation())
            reward, done = session.step(action)
            agent.observe(reward, done)
        self.assertGreater(agent.reliability_updates, 0)
        self.assertEqual(agent.updates,
                         agent.need_updates + agent.reliability_updates)
        fresh = sa.ApplicationVoiAgent(0, {}, "voi")
        fresh.reset_life()
        fresh.reset()
        fresh._need, fresh._partial[0] = 0, {0: 0, 1: 0}
        fresh._taken, fresh._spent = sa.APP3_CHOOSE, 0
        fresh.observe(sa.VOI_PAYOFF, True)
        self.assertEqual(fresh.target_sig[0], (0, 0))
        self.assertEqual(fresh.need_updates, 1)
        fresh.reset()
        fresh._need, fresh._partial[0] = 1, {0: 1, 1: 0}
        fresh._taken, fresh._spent = sa.APP3_CHOOSE, 0
        fresh.observe(0, True)
        self.assertEqual(fresh.target_sig[1], (0, 1))

    def test_ab4_transfer_from_own_discovery_memory_without_handed_rule(self):
        original = sa._complement_map

        def forbidden(_):
            raise AssertionError("handed transfer rule must not be used")

        sa._complement_map = forbidden
        try:
            report = sa.evaluate_ab4(
                "val", worlds=1, seeds=(0,), experience=24, new_episodes=40,
                agents=("transfer", "no_transfer", "fresh", "no_abstraction",
                        "ceiling"))
        finally:
            sa._complement_map = original
        rows = {row["agent"]: row for row in report["rows"]}
        self.assertEqual(report["protocol"], "ab4")
        self.assertEqual(set(rows), set(sa.AB4_ARMS))
        for name in ("transfer", "no_transfer", "no_abstraction"):
            self.assertGreater(rows[name]["discovery_experiences"], 0)
        self.assertEqual(rows["fresh"]["discovery_experiences"], 0)
        self.assertEqual(rows["ceiling"]["new_success"], 1.0)
        self.assertGreater(rows["transfer"]["new_updates"], 0)
        self.assertGreater(rows["no_transfer"]["new_updates"], 0)
        agent = sa.ApplicationVoiAgent(0, {0: (1, 0)}, "voi")
        agent.reset_life()
        agent.reset()
        agent._need, agent._partial[0] = 0, {0: 1, 1: 0}
        agent._taken, agent._spent = sa.APP3_CHOOSE, 0
        agent.observe(0, True)
        self.assertEqual(agent.target_sig[0], (0, 1))
        with self.assertRaises(ValueError):
            sa.evaluate_ab4("test", worlds=1, seeds=(0,), new_episodes=1)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = sa.main(["--protocol", "ab4", "--split", "test",
                                "--worlds", "1", "--seeds", "0",
                                "--new-episodes", "1", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())

    def test_ab5_separates_property_usefulness_and_rejects_prior(self):
        agent = sa.RejectablePriorAgent(0, {0: (1, 0)}, "voi", reject_after=1)
        agent.reset_life()
        agent.reset()
        agent._need, agent._partial[0] = 0, {0: 1, 1: 0}
        agent.property_signatures.add((1, 0))
        agent.property_updates = 1
        agent._taken, agent._spent = sa.APP3_CHOOSE, 0
        agent.observe(0, True)
        self.assertEqual(agent.prior_rejections, 1)
        self.assertIn(0, agent.rejected_needs)
        self.assertNotIn(0, agent.target_sig)
        self.assertEqual(agent.rejected_sigs[0], {(1, 0)})
        self.assertEqual(agent.property_signatures, {(1, 0)})
        self.assertEqual(agent.property_updates, 1)
        self.assertGreater(agent.usefulness_updates, 0)
        self.assertNotIn((0, 1), agent.target_sig.values())
        agent._partial = [{0: 1, 1: 0}, {0: 0, 1: 1}]
        self.assertEqual(agent._fallback_choice(), 1)

        sticky = sa.RejectablePriorAgent(0, {0: (1, 0)}, "voi", reject_after=None)
        sticky.reset_life()
        sticky.reset()
        sticky._need, sticky._partial[0] = 0, {0: 1, 1: 0}
        sticky._taken, sticky._spent = sa.APP3_CHOOSE, 0
        sticky.observe(0, True)
        self.assertEqual(sticky.prior_rejections, 0)
        self.assertNotIn(0, sticky.rejected_needs)
        self.assertEqual(sticky.target_sig[0], (1, 0))
        self.assertEqual(sticky.prior_contradictions, 1)

    def test_ab5_val_pilot_controls_and_test_refusal(self):
        original = sa._complement_map

        def forbidden(_):
            raise AssertionError("handed transfer rule must not be used")

        sa._complement_map = forbidden
        try:
            report = sa.evaluate_ab5("val", worlds=1, seeds=(0,),
                                     experience=24, new_episodes=20)
        finally:
            sa._complement_map = original
        self.assertEqual(report["protocol"], "ab5")
        rows = {row["agent"]: row for row in report["rows"]}
        self.assertEqual(set(rows), set(sa.AB5_ARMS))
        self.assertEqual(rows["ceiling"]["new_success"], 1.0)
        self.assertEqual(rows["ceiling"]["updates"], 0)
        self.assertEqual(rows["sticky_prior"]["rejection_events"], 0)
        self.assertGreater(rows["sticky_prior"]["prior_contradictions"], 0)
        self.assertGreater(rows["rejectable_prior"]["rejection_events"], 0)
        self.assertGreater(rows["rejectable_prior"]["prior_rejection_events"], 0)
        self.assertIsNotNone(rows["rejectable_prior"]["success_after_rejection"])
        self.assertIsNotNone(rows["rejectable_prior"]["success_after_prior_rejection"])
        self.assertEqual(rows["sticky_prior"]["prior_rejection_events"], 0)
        self.assertGreater(rows["rejectable_prior"]["property_signatures"], 0)
        for row in report["rows"]:
            self.assertEqual(row["replays"], 0)
            self.assertGreaterEqual(row["cpu_us_per_step"], 0)
        with self.assertRaises(ValueError):
            sa.evaluate_ab5("test", worlds=1, seeds=(0,), new_episodes=1)
        with tempfile.TemporaryDirectory() as tmp:
            refused = Path(tmp) / "refused.json"
            with contextlib.redirect_stderr(io.StringIO()):
                code = sa.main(["--protocol", "ab5", "--split", "test",
                                "--worlds", "1", "--seeds", "0",
                                "--new-episodes", "1", "--out", str(refused)])
            self.assertNotEqual(code, 0)
            self.assertFalse(refused.exists())

    def test_ab3_val_screening(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ab3-val.json"
            code = sa.main(["--protocol", "ab3", "--split", "val",
                            "--worlds", "10", "--seeds", "0,1,2",
                            "--commit", "local", "--dirty", "no",
                            "--image", "python:3.13.18-slim", "--out", str(path)])
            self.assertEqual(code, 0)
            report = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(report["rows"]), 10 * 3 * len(sa.AB3_ARMS))
        self.assertEqual(len(report["summary"]), len(sa.AB3_ARMS))
        self.assertEqual(len(report["by_seed"]), 3 * len(sa.AB3_ARMS))
        summary = {entry["agent"]: entry for entry in report["summary"]}
        self.assertTrue(summary["ceiling"]["provided"])
        self.assertEqual(summary["ceiling"]["new_success"], 1.0)
        self.assertEqual(summary["ceiling"]["updates"], 0)
        self.assertEqual(summary["ceiling"]["threshold_share"], 1.0)
        for row in report["rows"]:
            self.assertEqual(row["replays"], 0)
            self.assertEqual(row["updates"], row["discovery_updates"]
                             + row["new_updates"])
            self.assertEqual(row["updates"], row["prototype_updates"]
                             + row["need_updates"] + row["reliability_updates"]
                             + row["appearance_updates"])
            self.assertGreater(row["memory_entries"], 0)
            self.assertGreater(row["cpu_us_per_step"], 0)
        keys = ("discovery_success", "new_success", "net",
                "new_experiences_to_threshold", "new_episodes_to_threshold",
                "threshold_share", "probes", "info_cost", "probe_episodes",
                "no_probe_episodes", "no_probe_episodes_max", "unnecessary_probes",
                "unnecessary_probes_max", "updates",
                "discovery_updates", "new_updates", "prototype_updates",
                "need_updates", "reliability_updates", "appearance_updates",
                "memory_entries", "cpu_us_per_step", "update_cpu_us")
        for entry in report["summary"]:
            print("AB3-S", entry["agent"], entry["provided"],
                  " | ".join(str(round(entry[key], 4))
                             if isinstance(entry[key], float) else str(entry[key])
                             for key in keys))
        for entry in report["by_seed"]:
            print("AB3-B", entry["agent"], entry["seed"],
                  " | ".join(str(round(entry[key], 4))
                             if isinstance(entry[key], float) else str(entry[key])
                             for key in ("new_success", "net",
                                         "new_experiences_to_threshold",
                                         "new_episodes_to_threshold",
                                         "threshold_share", "probes", "info_cost",
                                         "no_probe_episodes", "unnecessary_probes",
                                         "updates", "reliability_updates",
                                         "memory_entries")))
        print("AB3-M", json.dumps(report["manifest"], sort_keys=True))


if __name__ == "__main__":
    unittest.main()
