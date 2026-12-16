"""I1 environment family: hidden transition rules plus hidden probe properties.

The resident lives in one unknown world and sees only transition observations
``(item, op, result)``, public probe observations ``(last_action, last_result, costs)``
and task rewards.  It is never given rules, reliabilities, the hidden good object,
stage labels or an experience order.  Skill A is learning the transition rules and
planning with them (``lab.skill_i0`` / ``lab.skill_model``); skill B is choosing
informative probes under cost and noise (``lab.e5a_voi``).  A composite task C
requires both: the chosen object must match the hidden good object and the
transition task must be solved.  ``test`` is refused.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from lab.env import SPLITS
from lab.e5a_voi import CHOOSE, E5aVoi, PROBES
from lab.skill import OPS, Item, World, detour_world, world as skill_world
from lab.skill_tasks import Task, detour_tasks, practice, tasks
from lab.skill_transfer import target_world

CHANGED = 2
DEPTH = 4
KNOWLEDGE = 32
HELDOUT = 16
A_TASKS = 4
A_ASSESS = 8
B_EPISODES = 30
B_ASSESS = 10
C_TICKS = 64
C_TASKS = 8
VOI_ACTIONS = PROBES + 2


def _check(split: str, index: int) -> None:
    if split not in SPLITS or split == "test":
        raise ValueError("only train or val are allowed; the test split is refused")
    if not isinstance(index, int) or index < 0:
        raise ValueError("world index must be a non-negative integer")


@dataclass(frozen=True)
class I1World:
    split: str
    index: int
    rules: World
    changed: World
    voi: E5aVoi = field(compare=False)

    def apply(self, item: Item, op: int) -> Item:
        return self.rules.apply(item, op)


def world(split: str, index: int) -> I1World:
    _check(split, index)
    return I1World(split, index, skill_world(split, index),
                   target_world(split, index, CHANGED), E5aVoi("standard"))


def knowledge_stream(split: str, index: int, count: int = KNOWLEDGE):
    _check(split, index)
    return practice(split, index, count)


def heldout_pairs(split: str, index: int, count: int = HELDOUT):
    _check(split, index)
    return practice(split, index, KNOWLEDGE + count)[KNOWLEDGE:]


def a_tasks(split: str, index: int, count: int = A_TASKS, rules: World | None = None):
    _check(split, index)
    env = skill_world(split, index) if rules is None else rules
    return tasks(split, index, DEPTH, count, env=env)


class EpisodeSlice:
    """Map zero-based evaluation episodes to a disjoint slice of the VOI stream."""

    def __init__(self, base: E5aVoi, offset: int):
        self.base, self.offset = base, offset

    def episode(self, split: str, index: int):
        return self.base.episode(split, self.offset + index)


def new_problem_world(split: str, index: int) -> World:
    _check(split, index)
    return detour_world(split, index, DEPTH)


def new_problem_tasks(split: str, index: int, count: int = 2):
    _check(split, index)
    return detour_tasks(split, index, DEPTH, count)


@dataclass(frozen=True)
class CompositeTask:
    world: I1World
    transition: Task
    episode: object
    ticks: int = C_TICKS


def balanced_episodes(voi: E5aVoi, split: str, offset: int, count: int):
    """Draw episodes from the existing VOI stream until hidden=0/1 are balanced."""
    need = [count // 2, count - count // 2]
    buckets, cursor = [[], []], offset
    while len(buckets[0]) < need[0] or len(buckets[1]) < need[1]:
        episode = voi.episode(split, cursor)
        cursor += 1
        if len(buckets[episode.hidden]) < need[episode.hidden]:
            buckets[episode.hidden].append(episode)
    out = []
    for position in range(max(need)):
        for hidden in (0, 1):
            if position < len(buckets[hidden]):
                out.append(buckets[hidden][position])
    return out[:count]


def composite_tasks(split: str, index: int, count: int = 4, offset: int = 0):
    _check(split, index)
    env = world(split, index)
    pool = tasks(split, index, DEPTH, offset + count, env=env.rules)[offset:]
    episodes = balanced_episodes(env.voi, split, index * 10000 + 1000 + offset * 100,
                                 len(pool))
    return [CompositeTask(env, pool[i], episodes[i]) for i in range(len(pool))]


class CompositeSession:
    """Combined action space: VOI actions ``0..VOI_ACTIONS-1`` then transition ops.

    Observations expose the item, the public VOI observation (last action/result,
    costs) and the public chosen/last operation, never the hidden good object,
    reliabilities or transition rules.  This is explicitly a **conjunction** of
    two required subtasks (identify the hidden good object and reach the
    transition goal), not an interaction; balanced hidden episodes remove the
    prior-majority shortcut.  Terminal reward is 1 only when the chosen object is
    the hidden good one *and* the transition goal is reached.
    """
    def __init__(self, task: CompositeTask):
        self._task = task
        self._voi = task.episode.begin()
        self._item = task.transition.start
        self._chosen = None
        self._last_op = None
        self._voi_done = False
        self._ticks = 0
        self._done = False

    def observation(self):
        return (self._item, self._voi.observation(), self._chosen, self._last_op)

    def step(self, action: int):
        if self._done:
            raise RuntimeError("the episode is already finished")
        if not isinstance(action, int) or not 0 <= action < VOI_ACTIONS + OPS:
            raise ValueError(f"unknown action: {action}")
        if action < VOI_ACTIONS:
            if self._voi_done:
                raise ValueError("VOI part is already finished")
            self._voi.step(action)
            if action >= CHOOSE:
                self._chosen = action - CHOOSE
                self._voi_done = True
            elif getattr(self._voi, "_done", False):
                self._voi_done = True
            self._ticks += 1
        else:
            op = action - VOI_ACTIONS
            self._last_op = op
            self._item = self._task.world.apply(self._item, op)
            self._ticks += 1
        goal = self._item == self._task.transition.goal
        if self._ticks >= self._task.ticks or (self._chosen is not None and goal):
            self._done = True
        reward = int(self._chosen == self._task.episode.hidden and goal) if self._done else 0
        return reward, self._done


def composite_success(task: CompositeTask, session: CompositeSession) -> bool:
    """Evaluator-only outcome of a finished composite session."""
    return bool(session._done and session._chosen == task.episode.hidden
                and session._item == task.transition.goal)


@dataclass(frozen=True)
class InteractionTask:
    """Interaction C: the outcome of A changes the object condition for B.

    The public transition task is ``transition`` and ``post_op`` is applied once
    after its goal; the resulting item determines whether the hidden object maps
    to itself or flips.  No hidden object or outcome flag is exposed.
    """
    world: I1World
    transition: Task
    post_op: int
    episode: object
    ticks: int = C_TICKS

    @property
    def start(self) -> Item:
        return self.transition.start

    @property
    def goal(self) -> Item:
        return self.transition.goal

    def target(self) -> Item:
        return self.world.apply(self.transition.goal, self.post_op)

    def flip(self) -> int:
        return int(self.target() != self.transition.goal)

    def required_object(self, hidden: int) -> int:
        return int(hidden) ^ self.flip()


def interaction_tasks(split: str, index: int, count: int = C_TASKS, offset: int = 0):
    """Balanced-hidden, balanced-flip interaction tasks from a disjoint task slice."""
    _check(split, index)
    env = world(split, index)
    candidates = a_tasks(split, index, offset + 8 * count, env.rules)[offset:]
    episodes = balanced_episodes(env.voi, split, index * 10000 + 5000 + offset * 100,
                                 count)
    need = [count - count // 2, count // 2]
    buckets = [[], []]
    for task in candidates:
        for want in (0, 1):
            if len(buckets[want]) >= need[want]:
                continue
            ops = [op for op in range(OPS)
                   if int(env.rules.apply(task.goal, op) != task.goal) == want]
            if ops:
                buckets[want].append((task, ops[0]))
                break
        if all(len(buckets[w]) >= need[w] for w in (0, 1)):
            break
    if not all(len(buckets[w]) >= need[w] for w in (0, 1)):
        raise ValueError("not enough interaction tasks with both flip values")
    chosen = buckets[0] + buckets[1]
    return [InteractionTask(env, task, post_op, episode)
            for (task, post_op), episode in zip(chosen[:count], episodes)]


class InteractionSession:
    """Interaction C session: the outcome of A changes the condition for B.

    The transition task ``start -> goal`` is public and ``post_op`` is applied
    once at the goal; the resulting item determines whether the chosen object
    must equal the hidden good object or its flip.  The observation is the same
    public tuple as ``CompositeSession`` and never exposes the hidden object,
    reliabilities or the outcome flag.  Reward is 1 only when the item is the
    post-op target and the chosen object matches that A-dependent condition.
    """
    def __init__(self, task: InteractionTask):
        self._task = task
        self._voi = task.episode.begin()
        self._item = task.transition.start
        self._target = task.target()
        self._flip = task.flip()
        self._chosen = None
        self._last_op = None
        self._voi_done = False
        self._ticks = 0
        self._done = False

    def observation(self):
        return (self._item, self._voi.observation(), self._chosen, self._last_op)

    def step(self, action: int):
        if self._done:
            raise RuntimeError("the episode is already finished")
        if not isinstance(action, int) or not 0 <= action < VOI_ACTIONS + OPS:
            raise ValueError(f"unknown action: {action}")
        if action < VOI_ACTIONS:
            if self._voi_done:
                raise ValueError("VOI part is already finished")
            self._voi.step(action)
            if action >= CHOOSE:
                self._chosen = action - CHOOSE
                self._voi_done = True
            elif getattr(self._voi, "_done", False):
                self._voi_done = True
            self._ticks += 1
        else:
            op = action - VOI_ACTIONS
            self._last_op = op
            self._item = self._task.world.apply(self._item, op)
            self._ticks += 1
        reached = self._item == self._target
        if self._ticks >= self._task.ticks or (self._chosen is not None and reached):
            self._done = True
        reward = (int(self._chosen is not None
                     and self._chosen == (self._task.episode.hidden ^ self._flip)
                     and reached)
                  if self._done else 0)
        return reward, self._done


def interaction_success(task: InteractionTask, session: InteractionSession) -> bool:
    """Evaluator-only outcome of a finished interaction session."""
    return bool(session._done and session._chosen is not None
                and session._chosen == task.required_object(task.episode.hidden)
                and session._item == task.target())
