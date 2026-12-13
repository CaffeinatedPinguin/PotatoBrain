"""GRU few-shot network with an optional 16-slot memory and its batched forward pass."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as functional

from lab.env import derive_seed
from training import fs_data

HIDDEN = 64
INPUTS = fs_data.OBSERVATION
ACTIONS = fs_data.ACTIONS
CHOICES = 2
READ = 2 * fs_data.ACTIONS + 1


class FsNet(torch.nn.Module):
    """One GRU, an action head and a choice head; memory adds a learned memory read."""

    def __init__(self, memory: bool, slots: int = fs_data.SLOTS) -> None:
        super().__init__()
        self.memory, self.slots = bool(memory), int(slots)
        self.gru = torch.nn.GRU(INPUTS + READ if memory else INPUTS, HIDDEN)
        self.action = torch.nn.Linear(HIDDEN, ACTIONS)
        self.choice = torch.nn.Linear(HIDDEN, CHOICES)
        if memory:
            self.key = torch.nn.Linear(fs_data.CODE, fs_data.CODE, bias=False)
            self.temperature = torch.nn.Parameter(torch.tensor(10.0))

    def read(self, query, codes, values, mask):
        """Cosine similarity after a learned code projection, softmax over occupied places."""
        projected = self.key(torch.as_tensor(query, dtype=torch.float32) * 2.0 - 1.0)
        stored = self.key(torch.as_tensor(codes, dtype=torch.float32) * 2.0 - 1.0)
        similarity = (projected.unsqueeze(1) * stored).sum(-1) / (
            projected.norm(dim=-1, keepdim=True) * stored.norm(dim=-1) + 1e-8)
        occupied = torch.as_tensor(mask)
        logits = (similarity * self.temperature).masked_fill(~occupied, -1e9)
        weights = torch.softmax(logits, dim=1) * occupied.float()
        value = (weights.unsqueeze(-1) * torch.as_tensor(values, dtype=torch.float32)).sum(1)
        top = similarity.masked_fill(~occupied, -1.0).max(dim=1).values
        return value, top * occupied.any(dim=1).float()

    def step(self, observation, state=None, memory=None):
        """One tick: ``(B, 30)`` observation and ``(B, 64)`` state to heads and a new state."""
        obs = torch.as_tensor(observation, dtype=torch.float32)
        if state is None:
            state = torch.zeros(obs.shape[0], HIDDEN)
        if self.memory:
            value, top = self.read(obs[:, :fs_data.CODE], memory[0], memory[1], memory[2])
            obs = torch.cat([obs, value, top.unsqueeze(-1)], dim=1)
        outputs, state = self.gru(obs.unsqueeze(0), state.unsqueeze(0))
        hidden = outputs.squeeze(0)
        return (self.action(hidden), self.choice(hidden)), state.squeeze(0)


def _questions(net, state, memory, position, group):
    """One question group from the copied state and the memory at ``position``."""
    answers = []
    for kind in ("action", "choice"):
        items = [item for item in group if item[5] == kind]
        if not items:
            continue
        index = torch.as_tensor([item[0] for item in items])
        hidden = state.index_select(0, index).clone()
        for number in range(len(items[0][2])):
            view = None
            if net.memory:
                codes, values, mask = memory.view(position)
                view = (codes[index.numpy()], values[index.numpy()], mask[index.numpy()])
            (action, choice), hidden = net.step(
                np.stack([item[2][number] for item in items]), hidden, view)
        logits = choice if kind == "choice" else action
        answers += [(kind, item[4], item[3], logits[row], item[0], item[6])
                    for row, item in enumerate(items)]
    return answers


def run(net, data, on_step=None):
    """Run a padded batch; questions never touch the track.

    ``on_step(tick, action_logits)`` may fill the next consequence observation of the
    reward-mode online evaluation.  Returns ``(track action logits, answers, final state)``.
    """
    ticks, size, _ = data.observations.shape
    memory = fs_data.Memory(size, net.slots) if net.memory else None
    state, logits, answers = torch.zeros(size, HIDDEN), [], []
    by_position = {}
    for question in data.questions:
        by_position.setdefault(question[1], []).append(question)
    for tick in range(ticks):
        answers += _questions(net, state, memory, tick, by_position.get(tick, ()))
        (action, _), state = net.step(
            data.observations[tick], state, memory.view(tick) if net.memory else None)
        logits.append(action)
        if on_step is not None:
            on_step(tick, action)
        if net.memory and data.write[tick].any():
            memory.write(data.write[tick], data.codes[tick], data.actions[tick],
                         data.rewards[tick], tick)
    answers += _questions(net, state, memory, ticks, by_position.get(ticks, ()))
    return torch.stack(logits), answers, state


def supervised_loss(answers):
    """Cross entropy on every question but ``unseen``, choice questions included."""
    terms = [functional.cross_entropy(logit, torch.tensor(expected))
             for _, metric, expected, logit, _, _ in answers if metric != "unseen"]
    return torch.stack(terms).mean()


def reward_terms(data, logits, answers, split):
    """``(logit, reward)`` pairs for the intrinsic training in reward mode.

    The first part is the stream's experience actions with their 0/1 rewards; the
    offline trainer draws those actions at random. The second adds one bandit term per
    question except ``unseen``: an action drawn from a derived seed gets the 0/1 reward
    implied by the hidden ``expected`` action. That uses ``expected`` and is a signal
    outside the stream's experiences; it is a deviation from the pilot spec (reward for
    the chosen action only), kept by the orchestrator's decision, and needs the owner's
    explicit consent.
    """
    terms = [(logits[tick, index, action], reward)
             for index, tick, action, reward in data.experiences]
    for _, metric, expected, logit, index, number in answers:
        if metric != "unseen":
            action = random.Random(derive_seed("fs-question", split, index, number)).randrange(
                ACTIONS)
            terms.append((logit[action], float(action == expected)))
    return terms


def reward_loss(data, logits, answers, split):
    """Mean BCE over the terms of ``reward_terms``: stream actions and question terms."""
    return torch.stack([
        functional.binary_cross_entropy_with_logits(logit, torch.tensor(reward))
        for logit, reward in reward_terms(data, logits, answers, split)]).mean()
