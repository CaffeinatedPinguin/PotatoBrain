"""NumPy linearization, reward labels and the write rule of the few-shot pilot."""

from __future__ import annotations

import random
from collections import namedtuple

import numpy as np

from lab.env import derive_seed
from lab.fewshot import (ACTIONS, CODE, OBSERVATION, choice_obs, consequence_obs,
                         object_obs, recall_obs)

SLOTS = 16
Experience = namedtuple("Experience", "object_tick consequence_tick code action shown")
Question = namedtuple("Question", "position observations expected metric kind number")
Layout = namedtuple("Layout", "observations write codes experiences questions")
Batch = namedtuple("Batch", "observations write codes actions rewards experiences questions")


def stream(task, split, index):
    """One stream of ``task``; the ``test`` split is never visible to this module."""
    if split == "test":
        raise ValueError("the test split is not available")
    return task.stream(split, index)


def experience_actions(s, split, index):
    """The random action of every experience, seeded from the split and the index."""
    rng = random.Random(derive_seed("fs-action", split, index))
    return [rng.randrange(ACTIONS) for event in s.events if event.kind == "experience"]


def linearize(s, mode="shown"):
    """The main track (object and consequence, distractors) and isolated questions with positions."""
    if mode not in ("shown", "reward"):
        raise ValueError(f"unknown mode {mode!r}")
    observations, write, codes, experiences, questions = [], [], [], [], []

    def add(observation, is_write=False, code=None):
        observations.append(np.asarray(observation, dtype=np.float32))
        write.append(is_write)
        codes.append(np.zeros(CODE, np.float32) if code is None
                     else np.asarray(code, dtype=np.float32))
        return len(observations) - 1

    for event in s.events:
        if event.kind == "distractor":
            add(object_obs(event.code))
        elif event.kind == "experience":
            object_tick = add(object_obs(event.code))
            consequence = (consequence_obs(event.code, event.shown, 1) if mode == "shown"
                           else np.zeros(OBSERVATION, np.float32))
            tick = add(consequence, True, event.code)
            experiences.append(Experience(object_tick, tick, tuple(event.code),
                                          int(event.action), int(event.shown)))
        else:
            choice = event.kind == "choice"
            needed = (choice_obs(event.code, event.second, event.action) if choice
                      else [recall_obs(event.code)])
            questions.append(Question(len(observations), np.asarray(needed, np.float32),
                                      int(event.expected), event.metric,
                                      "choice" if choice else "action", len(questions)))
    return Layout(np.asarray(observations, np.float32), np.asarray(write, bool),
                  np.asarray(codes, np.float32), tuple(experiences), tuple(questions))


def batch(layouts, mode, actions=None):
    """Pad ``layouts`` into one batch; ``actions`` are the reward-mode choices per stream.

    With ``actions=None`` in reward mode the consequence ticks stay empty for the online
    evaluator, which fills them with the network's argmax after every object tick.
    """
    size, ticks = len(layouts), max(len(layout.observations) for layout in layouts)
    observations = np.zeros((ticks, size, OBSERVATION), np.float32)
    write = np.zeros((ticks, size), bool)
    codes = np.zeros((ticks, size, CODE), np.float32)
    chosen = np.zeros((ticks, size), np.int64)
    rewards = np.zeros((ticks, size), np.float32)
    experiences, questions = [], []
    for index, layout in enumerate(layouts):
        length = len(layout.observations)
        observations[:length, index] = layout.observations
        write[:length, index] = layout.write
        codes[:length, index] = layout.codes
        for number, event in enumerate(layout.experiences):
            if mode == "shown":
                action, reward = event.shown, 1.0
            elif actions is None:
                action, reward = 0, 0.0
            else:
                action = int(actions[index][number])
                reward = float(action == event.action)
            if mode == "shown" or actions is not None:
                tick = event.consequence_tick
                observations[tick, index] = consequence_obs(event.code, action, int(reward))
                chosen[tick, index] = action
                rewards[tick, index] = reward
            experiences.append((index, event.object_tick, action, reward))
        for question in layout.questions:
            questions.append((index,) + tuple(question))
    return Batch(observations, write, codes, chosen, rewards, experiences, questions)


class Memory:
    """``slots`` places per stream; a tick of ``-1`` marks a free place."""

    def __init__(self, size, slots=SLOTS):
        if slots < 1:
            raise ValueError("slots must be positive")
        self.codes = np.zeros((size, slots, CODE), np.float32)
        self.values = np.zeros((size, slots, 2 * ACTIONS), np.float32)
        self.tick = np.full((size, slots), -1, np.int64)

    def view(self, tick):
        """Codes, values and the mask of writes from ticks strictly before ``tick``."""
        # Copies: autograd keeps these arrays, and later writes would silently change them.
        return self.codes.copy(), self.values.copy(), (self.tick >= 0) & (self.tick < tick)

    def write(self, selected, code, action, reward, tick):
        """Write the consequence of ``selected`` streams at ``tick``."""
        if not selected.any():
            return
        code = np.asarray(code, np.float32)
        onehot = np.zeros((len(code), ACTIONS), np.float32)
        onehot[np.arange(len(code)), action] = 1.0
        reward = np.asarray(reward, np.float32)[:, None]
        # [action * reward, action * (1 - reward)]: a success leaves the second half zero.
        value = np.concatenate([onehot * reward, onehot * (1.0 - reward)], axis=1)
        same = (self.codes == code[:, None, :]).all(-1) & (self.tick >= 0)
        free = self.tick < 0
        oldest = np.argmin(np.where(self.tick >= 0, self.tick, np.iinfo(np.int64).max), axis=1)
        slot = np.where(free.any(1), np.argmax(free, 1), oldest)
        slot = np.where(same.any(1), np.argmax(same, 1), slot)
        rows = np.nonzero(selected)[0]
        self.codes[rows, slot[rows]] = code[rows]
        self.values[rows, slot[rows]] = value[rows]
        self.tick[rows, slot[rows]] = tick
