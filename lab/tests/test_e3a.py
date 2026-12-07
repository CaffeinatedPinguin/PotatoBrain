"""Acceptance tests for E3a: cone leaks, deterministic tours, and both memory controls."""

from __future__ import annotations

import unittest

from lab import grid, grid_agents, grid_eval
from lab.e3a import E3a, view


def cone(pos, heading):
    forward, right = grid.DIRECTIONS[heading], grid.DIRECTIONS[(heading + 1) % 4]
    return [(pos[0] + d * forward[0] + l * right[0], pos[1] + d * forward[1] + l * right[1])
            for d, l in grid.VIEW_LAYOUT]


def free_cells(episode):
    return {(r, c) for r in range(episode.size) for c in range(episode.size) if (r, c) not in episode.walls}


def to_query(session):
    while session.forced:
        session.step(grid.FORWARD)


def observation(codes, query=0, last_action=grid.TURN_LEFT, bumped=0):
    view_codes = [grid.UNKNOWN] * grid.VIEW_SIZE
    for offset, code in codes.items():
        view_codes[grid.VIEW_INDEX[offset]] = code
    return tuple(view_codes + [query, last_action, bumped])


class ViewTest(unittest.TestCase):
    def test_codes_unknown_and_hidden_target(self):
        walls = frozenset({(2, 2)})
        codes = view(walls, 5, (0, 0), (3, 2), 0)
        assert len(codes) == grid.VIEW_SIZE
        assert codes[grid.VIEW_INDEX[(1, 0)]] == grid.WALL
        hidden = ((2, 0), (3, 0), (3, -1), (3, 1))
        assert [codes[grid.VIEW_INDEX[o]] for o in hidden] == [0] * 4
        assert codes[grid.VIEW_INDEX[(0, -1)]] == grid.FREE
        assert view(frozenset(), 5, (4, 4), (0, 0), 0)[0] == grid.WALL
        assert view(frozenset(), 5, (1, 2), (2, 2), 0)[grid.VIEW_INDEX[(1, 0)]] == grid.TARGET
        assert grid.TARGET not in view(walls, 5, (1, 2), (3, 2), 0)

    def test_a_wall_on_the_shared_edge_hides_the_cell(self):
        pos = (4, 4)

        def at(offset):
            return (pos[0] - offset[0], pos[1] + offset[1])  # heading 0: forward=(-1, 0)

        def code(target, *walls):
            return view(frozenset(at(wall) for wall in walls), 9, at(target), pos, 0)

        for target, walls in (
            ((2, 1), ((1, 0),)),
            ((2, 1), ((1, 1),)),
            ((2, -1), ((1, -1),)),
            ((2, -1), ((1, 0),)),
        ):
            index = grid.VIEW_INDEX[target]
            assert code(target)[index] == grid.TARGET
            assert code(target, *walls)[index] == grid.UNKNOWN

    def test_invisible_and_out_of_cone_changes_do_not_leak(self):
        for size in (5, 9):
            for index in range(2):
                episode = E3a(size).episode("val", index)
                for pos, heading in ((episode.start, episode.heading), (max(free_cells(episode)), 3)):
                    codes = view(episode.walls, size, episode.target, pos, heading)
                    visible = {c for c, code in zip(cone(pos, heading), codes) if code}
                    cells = {(r, c) for r in range(size) for c in range(size)} - visible - {pos}
                    for cell in cells:
                        assert view(episode.walls ^ {cell}, size, episode.target, pos, heading) == codes
                        hidden = view(episode.walls - {cell}, size, cell, pos, heading)
                        assert hidden == view(episode.walls - {cell}, size, (-9, -9), pos, heading)


class EpisodeTest(unittest.TestCase):
    def test_deterministic_tour_solvable_and_target_hidden(self):
        for size in (5, 9, 15):
            for index in range(2):
                episode = E3a(size).episode("val", index)
                assert episode == E3a(size).episode("val", index)
                path = grid.plan(episode.walls, size, episode.query_pos, episode.query_heading, episode.target)
                assert (episode.optimal, episode.budget) == (len(path), 2 * len(path) + 4)
                session, pos, heading = episode.begin(), episode.start, episode.heading
                seen, target_seen, ticks = set(), False, 0
                while session.forced:
                    observation = session.observation()
                    assert observation[grid.QUERY] == 0
                    for code, cell in zip(observation[: grid.VIEW_SIZE], cone(pos, heading)):
                        seen.add(cell) if code else None
                        target_seen |= code == grid.TARGET
                    action = episode.tour[ticks]
                    pos, heading, _ = grid.move(episode.walls, size, pos, heading, action)
                    assert session.step((action + 1) % 3) == (0, False)
                    assert session.observation()[grid.LAST_ACTION] == action
                    ticks += 1
                assert (pos, heading) == (episode.query_pos, episode.query_heading)
                assert target_seen and free_cells(episode) <= seen | {episode.start}
                query = session.observation()
                assert query[grid.QUERY] == 1 and grid.TARGET not in query[: grid.VIEW_SIZE]

    def test_query_reward_budget_and_validation(self):
        episode = E3a(5).episode("val", 0)
        session = episode.begin()
        to_query(session)
        for action in grid.plan(episode.walls, 5, episode.query_pos, episode.query_heading, episode.target):
            last = session.step(action)
        assert last == (1, True)
        try:
            session.step(grid.FORWARD)
        except RuntimeError:
            pass
        else:
            raise AssertionError("step after done")
        session = episode.begin()
        to_query(session)
        for _ in range(episode.budget):
            last = session.step(grid.TURN_LEFT)
        assert last == (0, True)
        for size in (3, 4, 6, -5):
            try:
                E3a(size)
            except ValueError:
                pass
            else:
                raise AssertionError(size)
        seeds = {split: {E3a(5).episode(split, i).seed for i in range(20)} for split in ("train", "val", "test")}
        assert not seeds["train"] & seeds["val"] and not (seeds["train"] | seeds["val"]) & seeds["test"]


class AgentTest(unittest.TestCase):
    def test_map_memory_reaches_the_threshold(self):
        for size in (5, 9, 15):
            result = grid_eval.evaluate(E3a(size), grid_agents.MapMemoryAgent(), "val", 100)
            assert result.success >= 0.95 and result.spl >= 0.95, result
            again = grid_eval.evaluate(E3a(size), grid_agents.MapMemoryAgent(), "val", 100)
            assert result.trace_sha256 == again.trace_sha256

    def test_memoryless_is_stateless(self):
        observation = E3a(9).episode("val", 0).begin().observation()
        agent = grid_agents.MemorylessViewAgent()
        first = agent.act(observation)
        assert {agent.act(observation) for _ in range(5)} == {first}
        assert grid_agents.MemorylessViewAgent().act(observation) == first

    def test_memoryless_stays_below_the_control_threshold(self):
        for size in (5, 9, 15):
            result = grid_eval.evaluate(E3a(size), grid_agents.MemorylessViewAgent(), "val", 20)
            assert result.success <= 0.5, (size, result)

    def test_map_memory_replans_after_a_bump_on_an_incomplete_map(self):
        agent = grid_agents.MapMemoryAgent()
        agent.reset()
        agent.act(observation({}, last_action=grid.TURN_RIGHT))
        action = agent.act(
            observation({(1, 0): grid.FREE, (2, 0): grid.TARGET}, query=1, last_action=grid.TURN_RIGHT)
        )
        assert action == grid.FORWARD
        bumped = observation({(1, 0): grid.WALL}, query=1, last_action=grid.FORWARD, bumped=1)
        assert agent.act(bumped) != grid.FORWARD


if __name__ == "__main__":
    unittest.main()
