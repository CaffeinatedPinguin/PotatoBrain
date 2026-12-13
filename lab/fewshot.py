"""Few-shot stream generator: object experiences, consequences and questions."""

from __future__ import annotations

import random
from collections import namedtuple
from dataclasses import dataclass

from lab.env import SPLITS, derive_seed

OBSERVATION = 30
CODE, ACTIONS = 16, 4
Event = namedtuple("Event", "kind code action shown metric expected second", defaults=(None,) * 6)
Stream = namedtuple("Stream", "codes good_actions repetitions events")

def _one_hot(value: int, size: int) -> tuple[int, ...]:
    return tuple(int(index == value) for index in range(size))

def _bits(code: int | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(code, int):
        return tuple((code >> (CODE - 1 - bit)) & 1 for bit in range(CODE))
    return tuple(code)

def object_obs(code):
    return _bits(code) + (0,) * ACTIONS + (0,) + (0,) * ACTIONS + (1, 0, 0, 0, 0)

def consequence_obs(code, action, reward):
    return (_bits(code) + _one_hot(action, ACTIONS) + (int(reward),)
            + (0,) * ACTIONS + (0, 1, 0, 0, 0))

def recall_obs(code):
    return _bits(code) + (0,) * ACTIONS + (0,) + (0,) * ACTIONS + (0, 0, 1, 0, 0)

def choice_obs(first_code, second_code, action):
    requested = _one_hot(action, ACTIONS)

    def candidate(code):
        return _bits(code) + (0,) * ACTIONS + (0,) + requested + (0, 0, 0, 1, 0)

    return (candidate(first_code), candidate(second_code),
            (0,) * CODE + (0,) * ACTIONS + (0,) + requested + (0, 0, 0, 0, 1))

@dataclass(frozen=True)
class FewShotTask:
    """A few-shot stream: experiences, optional update, gap and final questions."""

    mode: str
    objects: int
    repetitions: int = 1
    update: bool = False
    shuffled: bool = False
    distractors: int = 2
    gap: int = 4

    def __post_init__(self) -> None:
        if self.mode not in ("shown", "reward"):
            raise ValueError("mode must be 'shown' or 'reward'")
        if not 1 <= self.objects <= 64:
            raise ValueError("objects must be in 1..64")
        if self.repetitions < 1:
            raise ValueError("repetitions must be positive")
        if self.update and self.mode != "shown":
            raise ValueError("update needs the 'shown' mode")
        if self.shuffled and self.mode != "shown":
            raise ValueError("shuffled needs the shown mode")
        if min(self.distractors, self.gap) < 0:
            raise ValueError("distractors and gap must be non-negative")

    def stream(self, split: str, index: int):
        if split not in SPLITS or index < 0:
            raise ValueError(f"bad split {split!r} or index {index}")
        seed = derive_seed("fewshot", split, index)
        code_rng, used = random.Random(derive_seed(seed, "codes")), set()

        def draw_code():
            while True:
                candidate = code_rng.randrange(1 << CODE)
                if candidate in used:
                    continue
                if derive_seed("fewshot-code", candidate) % 3 != SPLITS.index(split):
                    continue
                used.add(candidate)
                return _bits(candidate)

        codes = tuple(draw_code() for _ in range(self.objects))
        action_rng = random.Random(derive_seed(seed, "actions"))
        initial = tuple(action_rng.randrange(ACTIONS) for _ in range(self.objects))
        order_rng = random.Random(derive_seed(seed, "order"))
        orders = []
        for _ in range(self.repetitions):
            order = list(range(self.objects))
            order_rng.shuffle(order)
            orders.append(order)
        distractor_rng = random.Random(derive_seed(seed, "distractors"))
        shuffle_rng = random.Random(derive_seed(seed, "shuffle"))
        events = []
        first = True

        def between() -> None:
            nonlocal first
            if not first:
                for _ in range(distractor_rng.randint(0, self.distractors)):
                    events.append(Event("distractor", code=draw_code()))

        for round_index, order in enumerate(orders):
            for obj in order:
                between()
                shown = (shuffle_rng.randrange(ACTIONS)
                         if self.shuffled else initial[obj])
                events.append(Event("experience", code=codes[obj], action=initial[obj], shown=shown))
                first = False
                if round_index == self.repetitions - 1:
                    events.append(Event("recall", code=codes[obj], metric="acquisition",
                                        expected=initial[obj]))
        final = list(initial)
        updated = None
        if self.update:
            update_rng = random.Random(derive_seed(seed, "update"))
            updated = update_rng.randrange(self.objects)
            new_action = update_rng.randrange(ACTIONS - 1)
            new_action += new_action >= initial[updated]
            final[updated] = new_action
            # Same gap as before the "after" questions, so only the update differs between them.
            events += [Event("distractor", code=draw_code()) for _ in range(self.gap)]
            events += [Event("recall", code=codes[obj], metric="unchanged_before",
                             expected=initial[obj])
                       for obj in range(self.objects) if obj != updated]
            between()
            events.append(Event("experience", code=codes[updated], action=new_action,
                                shown=new_action))
        events += [Event("distractor", code=draw_code()) for _ in range(self.gap)]
        events += [Event("recall", code=codes[obj], metric="retention", expected=final[obj])
                   for obj in range(self.objects)]
        if updated is not None:
            events += [Event("recall", code=codes[obj], metric="unchanged_after",
                             expected=initial[obj])
                       for obj in range(self.objects) if obj != updated]
            events.append(Event("recall", code=codes[updated], metric="updated",
                                expected=final[updated]))
        unseen_answer = random.Random(derive_seed(seed, "unseen")).randrange(ACTIONS)
        events.append(Event("recall", code=draw_code(), metric="unseen", expected=unseen_answer))
        if self.mode == "shown":
            pairs = [(i, j) for i in range(self.objects) for j in range(i + 1, self.objects)
                     if final[i] != final[j]]
            if pairs:
                choice_rng = random.Random(derive_seed(seed, "choice"))
                first_obj, second_obj = pairs[choice_rng.randrange(len(pairs))]
                position = choice_rng.randrange(2)
                requested = final[first_obj] if position == 0 else final[second_obj]
                events.append(Event("choice", code=codes[first_obj], second=codes[second_obj],
                                    action=requested, metric="choice", expected=position))
        return Stream(codes, tuple(final), self.repetitions, tuple(events))
