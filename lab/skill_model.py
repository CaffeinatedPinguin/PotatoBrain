"""General feature model for the skill world (S1): learns how operations change bits.

The agent assumes only binary items and that an operation may change each output bit depending
on the input bits. For every ``(operation, output bit)`` pair it learns a small decision tree of
"this bit flipped" labels; a tree splits on one bit or on a pair of bits, so rules depending on
two bits (including XOR) are learnable. An exactly seen pair returns the observed result.
"""

from __future__ import annotations

import math

from lab.skill import Item
from lab.skill_agent import PlanningAgent

Tree = bool | tuple[tuple[int, ...], dict[tuple[int, ...], "Tree"], bool]

LEGACY_BITS = 8
UNAVAILABLE = -1  # explicit sensor value: missing reading, distinct from 0/1
SCHEMA_VERSIONS = {
    1: {"name": "skill-item", "features": (("bits", LEGACY_BITS, (0, 1)),)},
    2: {"name": "skill-item", "features": (("bits", LEGACY_BITS, (0, 1)),
                                           ("sensor", 1, (0, 1, UNAVAILABLE)))},
}
CURRENT_SCHEMA = 2


def item_schema(item: Item) -> int | None:
    """Semantic schema version of an item, not merely its length."""
    if not isinstance(item, tuple):
        return None
    if len(item) == LEGACY_BITS and all(bit in (0, 1) for bit in item):
        return 1
    if (len(item) == LEGACY_BITS + 1 and all(bit in (0, 1) for bit in item[:LEGACY_BITS])
            and item[LEGACY_BITS] in (0, 1, UNAVAILABLE)):
        return CURRENT_SCHEMA
    return None


def with_sensor(item: Item, sensor: int = UNAVAILABLE) -> Item:
    """Append the schema-2 sensor feature to a legacy item; unavailable is not 0."""
    if item_schema(item) != 1:
        raise ValueError("with_sensor expects a legacy 8-bit item")
    if sensor not in (0, 1, UNAVAILABLE):
        raise ValueError("sensor must be 0, 1 or UNAVAILABLE")
    return tuple(item) + (sensor,)


def _entropy(ones: int, total: int) -> float:
    if ones in (0, total):
        return 0.0
    p = ones / total
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def _better(new: tuple[int, ...], old: tuple[int, ...] | None) -> bool:
    return old is None or (len(new), new) < (len(old), old)


def _build(examples: list[tuple[Item, bool]], bits: tuple[int, ...]) -> Tree:
    ones = sum(label for _, label in examples)
    total = len(examples)
    majority = ones * 2 >= total
    if ones in (0, total) or not bits:
        return majority
    base = _entropy(ones, total)
    best: tuple[int, ...] | None = None
    best_gain = 0.0
    candidates = [(b,) for b in bits] + [(a, b) for i, a in enumerate(bits) for b in bits[i + 1:]]
    for split in candidates:
        counts: dict[tuple[int, ...], list[int]] = {}
        for item, label in examples:
            count = counts.setdefault(tuple(item[bit] for bit in split), [0, 0])
            count[0] += int(label)
            count[1] += 1
        gain = base - sum((c[1] / total) * _entropy(c[0], c[1]) for c in counts.values())
        if gain > best_gain + 1e-12 or (abs(gain - best_gain) <= 1e-12 and _better(split, best)):
            best, best_gain = split, gain
    if best is None or best_gain <= 1e-12:
        return majority
    groups: dict[tuple[int, ...], list[tuple[Item, bool]]] = {}
    for item, label in examples:
        groups.setdefault(tuple(item[bit] for bit in best), []).append((item, label))
    remaining = tuple(bit for bit in bits if bit not in best)
    return best, {key: _build(group, remaining) for key, group in groups.items()}, majority


def _predict(tree: Tree, item: Item) -> bool:
    while isinstance(tree, tuple):
        split, children, tree = tree
        tree = children.get(tuple(item[bit] for bit in split), tree)
    return tree


class FeatureModelAgent(PlanningAgent):
    """Learn, per operation and output bit, whether that bit flips.

    ``confidence`` is the minimum number of observed items for an operation before the agent
    generalizes to unseen items; below it ``predict`` returns ``None``. Seen pairs are exact.
    """

    def __init__(self, seed: int = 0, confidence: int = 0) -> None:
        super().__init__(seed)
        self.confidence = confidence
        self._results: dict[int, dict[Item, Item]] = {}
        self._flips: dict[int, dict[Item, tuple[int, ...]]] = {}
        self._trees: dict[int, tuple[Tree, ...]] = {}
        self._dirty: set[int] = set()
        self._width = 0
        self._schema: int | None = None

    def migrate_sensor(self) -> None:
        """Upgrade schema 1 to schema 2 without dropping samples or built trees."""
        if self._schema == CURRENT_SCHEMA:
            return
        if self._schema != 1 or self._width != LEGACY_BITS:
            raise ValueError("only legacy 8-bit observations can migrate to the sensor schema")
        self._schema, self._width = CURRENT_SCHEMA, LEGACY_BITS + 1

    def _model_bits(self) -> int:
        return LEGACY_BITS if self._schema == CURRENT_SCHEMA else self._width

    def _accepted(self, schema: int | None, item: Item) -> bool:
        if self._schema == CURRENT_SCHEMA:
            return schema in (1, CURRENT_SCHEMA)
        return schema == self._schema and len(item) == self._width

    def observe(self, item: Item, op: int, result: Item) -> None:
        super().observe(item, op, result)
        incoming = item_schema(item)
        if incoming == CURRENT_SCHEMA and self._schema == 1:
            self.migrate_sensor()  # same feature meaning for the first 8 bits
        elif len(item) > self._width:
            self._width = len(item)
            self._trees.clear()
            self._flips.clear()  # narrower samples cannot inform a wider item
            self._schema = incoming if len(item) == LEGACY_BITS + (incoming == 2) else None
        elif self._schema is None and incoming is not None and len(item) == self._width:
            self._schema = incoming
        self._results.setdefault(op, {})[item] = result
        if self._accepted(incoming, item):
            bits = self._model_bits()
            self._flips.setdefault(op, {})[item] = tuple(
                int(a != b) for a, b in zip(item[:bits], result[:bits]))
            self._dirty.add(op)

    def _build_trees(self, op: int) -> None:
        """Rebuild the trees of ``op`` from its samples and clear the dirty flag."""
        flips = self._flips.get(op, {})
        bits = self._model_bits()
        self._trees[op] = tuple(
            _build([(sample, bool(item_flips[j])) for sample, item_flips in flips.items()],
                   tuple(range(bits)))
            for j in range(bits))
        self._dirty.discard(op)

    def prepare(self) -> None:
        """Build every tree once, outside the act measurement (a second call rebuilds nothing)."""
        for op in sorted(self._flips):
            if op in self._dirty or op not in self._trees:
                self._build_trees(op)

    def predict(self, item: Item, op: int) -> Item | None:
        results = self._results.get(op)
        if results is None:
            return None
        if item in results:
            return results[item]
        flips = self._flips.get(op)
        if self._schema == CURRENT_SCHEMA:
            if item_schema(item) not in (1, CURRENT_SCHEMA) or flips is None:
                return None
            if len(flips) < self.confidence:
                return None
            if op in self._dirty or op not in self._trees:
                self._build_trees(op)
            bits = self._model_bits()
            predicted = tuple(bit ^ int(_predict(tree, item))
                              for bit, tree in zip(item[:bits], self._trees[op]))
            return predicted + tuple(item[bits:])  # sensor is preserved, not predicted
        if len(item) != self._width or flips is None or len(flips) < self.confidence:
            return None
        if op in self._dirty or op not in self._trees:
            self._build_trees(op)
        return tuple(bit ^ int(_predict(tree, item)) for bit, tree in zip(item, self._trees[op]))
