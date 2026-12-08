"""Acceptance tests for G-1a: memory task, controls, leaks and split refusals."""

from __future__ import annotations

import hashlib
import tempfile
import unittest

from lab.env import SPLITS, derive_seed
from lab.mem import MemoryTask
from lab.mem_agents import FixedOffset, FullStore, LatchAutomaton, LastValue, RandomAgent, SlotMemory
from lab.mem_eval import evaluate

KEYS, VALUES = 32, 4


def _hot(symbol: int, size: int) -> tuple[int, ...]:
    return tuple(int(index == symbol) for index in range(size))


def _pair(key: int, value: int) -> tuple[int, ...]:
    return _hot(key, KEYS) + _hot(value, VALUES) + (1, 0)


def _query(key: int) -> tuple[int, ...]:
    return _hot(key, KEYS) + (0,) * VALUES + (0, 1)


def _fingerprint(split: str, episodes: int = 5) -> str:
    digest = hashlib.sha256()
    task = MemoryTask(4, 5)
    for index in range(episodes):
        episode = task.episode(split, index)
        digest.update(repr((index, episode.observations(), episode.answer)).encode("utf-8"))
    return digest.hexdigest()


class GeneratorFingerprintTest(unittest.TestCase):
    EXPECTED = {
        "train": "e26696297ba22e85adf434e731ee12ed67d0a75a5d99011503e5b3bb2cf4af19",
        "val": "f42f3ce998d893598332914d4e88cfd7c000fb299d827a2ccab83081e947a219",
        "test": "258de534659452098a3d0ccd6213295d9f08eb2163cc70c91b67328f6d36ae3d",
    }

    def test_fingerprints_are_pinned_and_split_specific(self) -> None:
        actual = {split: _fingerprint(split) for split in SPLITS}
        self.assertEqual(actual, self.EXPECTED)
        self.assertEqual(len(set(actual.values())), len(SPLITS))


class SlotMemoryTest(unittest.TestCase):
    def test_slots_evict_the_oldest_after_an_overwrite(self) -> None:
        agent = SlotMemory(4, KEYS, VALUES)
        for key, value in ((1, 1), (2, 2), (3, 3), (4, 4)):
            agent.act(_pair(key, value))
        agent.act(_pair(1, 0))  # the overwritten key moves to the newest slot
        agent.act(_pair(5, 3))  # the fifth key evicts key 2, the oldest slot
        self.assertEqual(agent.act(_query(1)), 0)
        self.assertEqual(agent.act(_query(5)), 3)
        self.assertEqual(agent.act(_query(2)), 0)  # evicted; key 2 had value 2


class HintRemovalTest(unittest.TestCase):
    def test_zeroing_the_queried_pair_drops_controls_to_chance(self) -> None:
        task, episodes, offset = MemoryTask(1, 5, jitter=0, spread=0), 200, 6

        def controls() -> tuple[tuple[str, object], ...]:
            return (("full", FullStore()), ("fixed_offset", FixedOffset(offset)),
                    ("last_value", LastValue()))

        def score(observations: list[tuple[int, ...]], answer: int,
                  hits: dict[str, int]) -> None:
            for name, agent in controls():
                agent.reset()
                hits[name] += [agent.act(o) for o in observations][-1] == answer

        kept = {name: 0 for name, _ in controls()}
        removed = dict(kept)
        for index in range(episodes):
            episode = task.episode("val", index)
            observations = list(episode.observations())
            tick = max(n for n, observation in enumerate(observations[:-1])
                       if observation[-2] and observation.index(1) == episode.query_key)
            score(observations, episode.answer, kept)
            observations[tick] = (0,) * (KEYS + VALUES + 2)
            score(observations, episode.answer, removed)
        self.assertEqual(set(kept.values()), {episodes})
        for name, count in removed.items():
            self.assertTrue(0.1 < count / episodes < 0.4, (name, count / episodes))


def _answer(agent: FullStore, observations: list[tuple[int, ...]]) -> int:
    return [agent.act(observation) for observation in observations][-1]


class MemoryTaskTest(unittest.TestCase):
    def test_determinism_disjoint_splits_and_moving_positions(self) -> None:
        task = MemoryTask(4, 5)
        self.assertEqual(task.episode("val", 0), task.episode("val", 0))
        self.assertEqual(len(task.episode("val", 0).observation(0)), KEYS + VALUES + 2)
        seeds = {split: {derive_seed("memory_task", split, index) for index in range(200)} for split in SPLITS}
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            self.assertFalse(seeds[left] & seeds[right])
        episodes = [task.episode("val", index) for index in range(100)]
        self.assertGreater(len({next(n for n, o in enumerate(e.observations()) if o[-2]) for e in episodes}), 1)
        self.assertGreater(len({e.length for e in episodes}), 1)

    def test_newest_overwrite_is_the_answer(self) -> None:
        task = MemoryTask(4, 3, overwrites=2)
        seen_rewritten = 0
        for index in range(50):
            episode = task.episode("val", index)
            latest = {key: value for key, value, is_pair in episode.sequence if is_pair}
            self.assertEqual(latest[episode.query_key], episode.answer)
            if episode.rewritten:
                seen_rewritten += 1
                self.assertGreater(
                    sum(is_pair and key == episode.query_key for key, _, is_pair in episode.sequence), 1
                )
        self.assertGreater(seen_rewritten, 0)

    def test_validation_and_test_split_refusal(self) -> None:
        for arguments in ((0, 0), (2, 0, 0, 1), (1, -1), (1, 0, 0, 32, 4, -1), (1, 0, 1, 32, 1)):
            self.assertRaises(ValueError, MemoryTask, *arguments)
        task = MemoryTask(1, 0)
        self.assertRaises(ValueError, task.episode, "nope", 0)
        self.assertRaises(ValueError, task.episode, "val", -1)
        for split in ("test", "nope"):
            self.assertRaises(ValueError, evaluate, task, FullStore(), split, 2)
        with tempfile.TemporaryDirectory() as directory:
            open(directory + "/EXP-000-memory.md", "w", encoding="utf-8").close()
            self.assertEqual(evaluate(task, FullStore(), "test", 2, "EXP-000",
                                      experiments_dir=directory), 1.0)

    def test_changing_the_queried_pair_changes_only_that_pair(self) -> None:
        episode = MemoryTask(1, 0).episode("val", 5)
        observations = list(episode.observations())
        tick = max(n for n, observation in enumerate(observations[:-1])
                   if observation[-2] and observation.index(1) == episode.query_key)
        new_value = (episode.answer + 1) % VALUES
        edited = list(observations)
        edited[tick] = observations[tick][:KEYS] + _hot(new_value, VALUES) + observations[tick][KEYS + VALUES :]
        self.assertEqual(edited[:tick] + edited[tick + 1 :], observations[:tick] + observations[tick + 1 :])
        self.assertEqual(_answer(FullStore(), edited), new_value)
        self.assertEqual(_answer(FullStore(), observations), episode.answer)

    def test_masking_or_resetting_before_the_query_scores_at_chance(self) -> None:
        task, mask_hits, reset_hits = MemoryTask(4, 5), 0, 0
        for index in range(200):
            episode = task.episode("val", index)
            observations = list(episode.observations())
            tick = max(n for n, observation in enumerate(observations[:-1])
                       if observation[-2] and observation.index(1) == episode.query_key)
            masked = observations[:tick] + [observations[tick][: KEYS + VALUES] + (0,) + observations[tick][-1:]] + observations[tick + 1 :]
            mask_hits += _answer(FullStore(), masked) == episode.answer
            agent = FullStore()
            for observation in observations[:-1]:
                agent.act(observation)
            agent.reset()
            reset_hits += agent.act(observations[-1]) == episode.answer
        self.assertTrue(all(0.1 < hits / 200 < 0.4 for hits in (mask_hits, reset_hits)))

    def test_controls_break_where_expected(self) -> None:
        for pairs in (1, 2, 4, 8, 16, 32):
            self.assertEqual(evaluate(MemoryTask(pairs, 5), FullStore(), "val", 50), 1.0)
        for pairs in (1, 2, 4):
            self.assertEqual(evaluate(MemoryTask(pairs, 5), SlotMemory(4), "val", 50), 1.0)
        for pairs in (16, 32):
            self.assertLess(evaluate(MemoryTask(pairs, 5), SlotMemory(4), "val", 50), 0.6)
        self.assertEqual(evaluate(MemoryTask(1, 200), LatchAutomaton(), "val", 50), 1.0)
        self.assertLess(evaluate(MemoryTask(8, 5), LatchAutomaton(), "val", 50), 0.6)
        self.assertTrue(0.15 < evaluate(MemoryTask(4, 5), RandomAgent(7), "val", 400) < 0.35)


if __name__ == "__main__":
    unittest.main()
