import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

import { parseGlossary, stripMarkdown } from "../src/glossary.ts";
import { downsampleMetrics, stormRanges } from "../src/series.ts";
import type { Metric } from "../src/api.ts";

const SAMPLE = `# Słownik

## Budowa sieci

| Pojęcie | Co to | Przykład z ludkiem | Etap |
|---|---|---|---|
| 🔵 **Wejście** | liczba, którą sieć dostaje, [opis](01-neuron.md) | głód 0.6 | ✔ [L1](01-neuron.md) |
| 🫥 **Warstwa ukryta** | neurony pomiędzy wejściami a wyjściami | w etapie 1 jej nie ma | ⏳ 2 |
| ⛰️ **Gradient** | kierunek zmiany wag | sygnał −0.224 | ⏳ 2b (dokładniej) |

## Czas

| Pojęcie | Co to | Przykład z ludkiem | Etap |
|---|---|---|---|
| ⏱️ **Tick** | jeden krok symulacji | co godzinę decyzja | ✔ |
`;

test("parseGlossary reads open and locked entries and removes markdown links", () => {
  const entries = parseGlossary(SAMPLE);
  assert.equal(entries.length, 4);

  const open = entries[0];
  assert.equal(open.name, "Wejście");
  assert.equal(open.icon, "🔵");
  assert.equal(open.locked, false);
  assert.equal(open.stage, "✔ L1", "markdown link in the stage cell is reduced to its label");
  assert.equal(open.definition, "liczba, którą sieć dostaje, opis", "link in the definition keeps only its label");
  assert.equal(open.group, "Budowa sieci");

  const locked = entries[1];
  assert.equal(locked.name, "Warstwa ukryta");
  assert.equal(locked.locked, true);
  assert.equal(locked.stageNumber, 2);
  assert.equal(locked.stageLabel, "zobaczysz w etapie 2");
  assert.equal(locked.example, "w etapie 1 jej nie ma");

  assert.equal(entries[2].stageNumber, 2, "a suffixed stage still maps to its number");
  assert.equal(entries[2].stageLabel, "zobaczysz w etapie 2b");
});

test("stripMarkdown leaves plain text and resolves links", () => {
  assert.equal(stripMarkdown("[L1](01-neuron.md) i **waga** `learn`"), "L1 i waga learn");
});

test("the real docs/learn/slownik.md gives at least 15 entries and both states", () => {
  const markdown = readFileSync(new URL("../../docs/learn/slownik.md", import.meta.url), "utf8");
  const entries = parseGlossary(markdown);
  assert.ok(entries.length >= 15, "only " + entries.length + " entries");
  assert.ok(entries.some((entry) => entry.locked));
  assert.ok(entries.some((entry) => !entry.locked));
  assert.ok(entries.some((entry) => entry.name === "Waga"));
  for (const entry of entries) {
    assert.ok(!entry.definition.includes("]("), "no markdown link left in " + entry.name);
    assert.ok(!entry.stage.includes("]("), "no markdown link left in the stage of " + entry.name);
  }
});

function metric(tick: number, storm = false): Metric {
  return {
    tick,
    p_work_storm: 0.3,
    avg_satisfaction: 0.7,
    avg_reward: 0.01,
    granary: 50,
    storm,
    actions: [4, 4, 4],
  };
}

test("downsampleMetrics caps the curve at the budget and keeps its ends and storms", () => {
  const metrics = Array.from({ length: 5000 }, (_, index) => metric(index + 1, index === 1234));
  const sampled = downsampleMetrics(metrics, 2000);
  assert.ok(sampled.length <= 2000, "got " + sampled.length);
  assert.ok(sampled.length > 1000, "downsampling must not throw away the shape");
  assert.equal(sampled[0].tick, 1);
  assert.equal(sampled[sampled.length - 1].tick, 5000);
  assert.ok(sampled.some((point) => point.storm), "a one-sample storm survives its bucket");
});

test("downsampleMetrics leaves a short series untouched", () => {
  const metrics = [metric(1), metric(2), metric(3)];
  assert.deepEqual(downsampleMetrics(metrics, 2000), metrics);
});

test("stormRanges merges consecutive storm ticks", () => {
  const metrics = [metric(1), metric(2, true), metric(3, true), metric(4), metric(5, true)];
  assert.deepEqual(stormRanges(metrics), [
    { fromTick: 2, toTick: 3 },
    { fromTick: 5, toTick: 5 },
  ]);
});
