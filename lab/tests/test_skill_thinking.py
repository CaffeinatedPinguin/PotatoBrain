"""p1 thinking: resumable search matches full search and restarts after a state change."""

import json
import tempfile
import unittest
from pathlib import Path

from lab.skill import composition_world, detour_world
from lab.skill_tasks import composition_tasks, detour_tasks
from lab.skill_thinking import Rules, Searcher, Thinker, UNLIMITED, main, resume


class _TableModel:
    def __init__(self, table):
        self.table = table

    def predict(self, item, op):
        return self.table.get((item, op))


def _flip(item, bit):
    return item[:bit] + (1 - item[bit],) + item[bit + 1:]


def _chain(index):
    return (0,) + tuple((index >> bit) & 1 for bit in range(7))


def _play(thinker, env, task, ticks=200):
    item, actions, nodes = task.start, [], []
    for _ in range(ticks):
        if item == task.goal:
            return actions, item, nodes
        op = thinker.decide(item, task.goal)
        nodes.append(thinker.last_nodes)
        if op is not None:
            actions.append(op)
            item = env.apply(item, op)
    return actions, item, nodes


class ThinkingTest(unittest.TestCase):
    def test_resume_detour_matches_full_trajectory(self):
        for world in range(30):
            env, tasks = detour_world("val", world, 8), detour_tasks("val", world, 8, 1)
            if tasks:
                break
        task = tasks[0]
        full = Thinker(Rules(env), UNLIMITED, "full")
        thinker = resume(Rules(env), 4)
        full_actions, full_end, _ = _play(full, env, task)
        actions, end, nodes = _play(thinker, env, task)
        self.assertEqual((full_end, end), (task.goal, task.goal))
        self.assertEqual(actions, full_actions)
        self.assertLessEqual(max(nodes), 4)
        self.assertEqual(thinker.restarts, 0)

    def test_state_change_discards_the_tree(self):
        env, task = composition_world("val", 0), composition_tasks("val", 0, 8, 1)[0]
        thinker = resume(Rules(env), 4)
        while not thinker.plan:
            thinker.decide(task.start, task.goal)
        old_search = thinker.search
        bits = sorted({rule.target for rule in env.rules})[:2]
        changed = _flip(_flip(task.start, bits[0]), bits[1])
        thinker.decide(changed, task.goal)
        self.assertIsNot(thinker.search, old_search)
        self.assertEqual(thinker.search.root, changed)
        self.assertEqual(thinker.restarts, 1)

    def test_unfinished_item_search_resumes_safely_over_many_ticks(self):
        root, goal, steps = _chain(0), (1,) * 8, 8
        table = {(_chain(index), 0): (_chain(index + 1) if index + 1 < steps else goal)
                 for index in range(steps)}
        model = _TableModel(table)
        thinker = Thinker(model, 2, "resume")
        item, actions, ticks = root, [], []
        for _ in range(40):
            if item == goal:
                break
            plan_active = bool(thinker.plan)
            op = thinker.decide(item, goal)
            self.assertLessEqual(thinker.last_nodes, thinker.budget)
            if not plan_active:
                self.assertIsNotNone(thinker.search)
                self.assertLessEqual(thinker.search.last_nodes, thinker.last_nodes)
                ticks.append((thinker.last_nodes, thinker.search.last_nodes))
            if op is not None:
                actions.append(op)
                item = model.predict(item, op)
        self.assertEqual(item, goal)
        self.assertEqual(thinker.restarts, 0)
        self.assertEqual(actions, [0] * steps)
        self.assertTrue(any(total > expanded for total, expanded in ticks))
        self.assertTrue(all(total <= 2 for total, _ in ticks))

    def test_unfinished_item_search_restarts_after_deeper_prediction_change(self):
        root, goal, steps = _chain(0), (1,) * 8, 30
        table = {(_chain(index), 0): (_chain(index + 1) if index + 1 < steps else goal)
                 for index in range(steps)}
        model = _TableModel(table)
        thinker = Thinker(model, 2, "resume")
        item = root
        for _ in range(3):
            self.assertIsNone(thinker.decide(item, goal))
            self.assertLessEqual(thinker.last_nodes, 2)
        search = thinker.search
        self.assertIsInstance(search, Searcher)
        self.assertIsNone(search.plan)
        self.assertTrue(search.queue)
        self.assertGreater(search.expanded, 2)
        deeper = (_chain(1), 0)
        self.assertIn(deeper, search.predictions)
        model.table = {**table, deeper: goal}
        restarted = False
        for _ in range(120):
            op = thinker.decide(item, goal)
            self.assertLessEqual(thinker.last_nodes, 2)
            if thinker.restarts > 0:
                restarted = True
                if op is not None:
                    item = model.predict(item, op)
                if item == goal:
                    break
            else:
                self.assertIsNone(op)
        self.assertTrue(restarted)
        self.assertEqual(item, goal)

    def test_cli_writes_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            code = main(["--split", "val", "--family", "composition", "--worlds", "1",
                         "--seeds", "0", "--ticks", "4", "--out", str(output)])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(output.read_text(encoding="utf-8"))["summary"])


if __name__ == "__main__":
    unittest.main()
