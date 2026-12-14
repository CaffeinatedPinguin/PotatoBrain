"""p1 thinking: resumable search matches full search and restarts after a state change."""

import json
import tempfile
import unittest
from pathlib import Path

from lab.skill import composition_world, detour_world
from lab.skill_tasks import composition_tasks, detour_tasks
from lab.skill_thinking import Rules, Thinker, UNLIMITED, main, resume


def _flip(item, bit):
    return item[:bit] + (1 - item[bit],) + item[bit + 1:]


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

    def test_cli_writes_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            code = main(["--split", "val", "--family", "composition", "--worlds", "1",
                         "--seeds", "0", "--ticks", "4", "--out", str(output)])
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(output.read_text(encoding="utf-8"))["summary"])


if __name__ == "__main__":
    unittest.main()
