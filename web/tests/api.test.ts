import { test } from "node:test";
import assert from "node:assert/strict";

import {
  parseClock,
  parseEvents,
  parseLabResult,
  parseMetrics,
  parseState,
  parseStatus,
  parseTick,
} from "../src/api.ts";

function validState() {
  const weights = [
    [0.1, 0.2, 0.3, 0.4],
    [-0.1, -0.2, -0.3, -0.4],
    [0.5, 0.6, 0.7, 0.8],
  ];
  return {
    world: {
      tick: 12,
      granary: 64,
      storm_hours_left: 2,
      granary_empty: false,
      citizens: [
        {
          id: 0,
          name: "Ania",
          female: true,
          weights,
          biases: [0, 0, 0],
          glod: 0.2,
          zmeczenie: 0.1,
          strach: 0.3,
        },
      ],
      last_decisions: [
        {
          citizen: 0,
          inputs: [0.2, 0.1, 0.3, 0],
          scores: [0.1, 0.2, 0.3],
          probs: [0.25, 0.35, 0.4],
          action: 0,
          outcome: "praca",
          reward: 0.05,
          parts: { glod: 0, zmeczenie: -0.03, strach: 0, zaplata: 0.08 },
          weights_before: weights,
          biases_before: [0, 0, 0],
          weights_after: [
            [0.11, 0.2, 0.3, 0.4],
            [-0.1, -0.2, -0.3, -0.4],
            [0.5, 0.6, 0.7, 0.8],
          ],
          biases_after: [0.01, 0, 0],
          p_before: 0.25,
          p_after: 0.27,
          top_change: [0, 0, 0.1, 0.11],
        },
      ],
    },
    clock: { paused: false, speed: 1, tick: 12, seconds_per_tick: 3600, next_tick_in: 100 },
    brain: { ready: true, error: null },
    labels: { inputs: ["głód", "zmęczenie", "strach", "burza"], actions: ["PRACUJ", "ODPOCZYWAJ", "JEDZ"] },
    learning_rate: 1,
  };
}

function validEvent() {
  return {
    id: 5,
    tick: 12,
    kind: "piorun",
    citizen: 1,
    text: "Bartek pracował w burzy. Kara −0.28.",
    reward: -0.28,
    change: [0, 3, -0.8, -1.02],
  };
}

test("parseState accepts a valid state", () => {
  const state = parseState(validState());
  assert.equal(state.world.citizens[0].name, "Ania");
  assert.equal(state.world.last_decisions[0].top_change?.[3], 0.11);
  assert.equal(state.brain.error, null);
  assert.equal(state.labels.inputs[3], "burza");
});

test("parseState rejects a broken state with a readable path", () => {
  const state = validState();
  const broken = { ...state, world: { ...state.world, tick: "twelve" } };
  assert.throws(() => parseState(broken), /world\.tick: expected a finite number, got string/);

  const noWeights = { ...state, world: { ...state.world, citizens: [{ id: 0 }] } };
  assert.throws(() => parseState(noWeights), /world\.citizens\[0\]\.name: expected a string, got undefined/);
});

test("parseClock accepts a valid clock and rejects a missing number", () => {
  const state = validState();
  assert.equal(parseClock(state.clock).tick, 12);
  assert.throws(() => parseClock({ ...state.clock, next_tick_in: null }), /clock\.next_tick_in/);
});

test("parseEvents accepts valid events and rejects unknown kinds or shapes", () => {
  assert.equal(parseEvents([validEvent()]).length, 1);
  assert.throws(() => parseEvents([{ ...validEvent(), kind: "meteor" }]), /events\[0\]\.kind: unknown event kind/);
  assert.throws(() => parseEvents([{ ...validEvent(), change: [0, 3, -0.8] }]), /events\[0\]\.change: expected an array of length 4/);
});

test("parseTick validates the world, events, metric and clock together", () => {
  const state = validState();
  const tick = {
    world: state.world,
    events: [validEvent()],
    metrics: {
      tick: 12,
      p_work_storm: 0.12,
      avg_satisfaction: 0.7,
      avg_reward: 0.02,
      granary: 64,
      storm: true,
      actions: [3, 5, 4],
    },
    clock: state.clock,
  };
  const parsed = parseTick(tick);
  assert.equal(parsed.events[0].kind, "piorun");
  assert.deepEqual(parsed.metrics.actions, [3, 5, 4]);
});

test("parseStatus and parseMetrics validate their wrappers", () => {
  const state = validState();
  const status = parseStatus({ brain: state.brain, clock: state.clock });
  assert.equal(status.brain.ready, true);
  assert.throws(
    () => parseStatus({ brain: { ready: "yes", error: null }, clock: state.clock }),
    /status\.brain\.ready: expected a boolean, got string/,
  );

  const metrics = parseMetrics([
    {
      tick: 1,
      p_work_storm: 0.3,
      avg_satisfaction: 0.7,
      avg_reward: 0.1,
      granary: 50,
      storm: false,
      actions: [1, 2, 3],
    },
  ]);
  assert.equal(metrics[0].actions[1], 2);
  assert.throws(() => parseMetrics({}), /metrics: expected an array/);
});

test("parseLabResult validates terms and the optional after block", () => {
  const lab = {
    scores: [0.1, 0.2, 0.3],
    probs: [0.2, 0.3, 0.5],
    terms: [
      [0.1, 0.2, 0.3, 0.4],
      [0.5, 0.6, 0.7, 0.8],
      [0.9, 1, 1.1, 1.2],
    ],
  };
  assert.equal(parseLabResult(lab).terms.length, 3);
  const after = {
    weights: lab.terms,
    biases: [0.1, 0.2, 0.3],
    scores: [0.2, 0.3, 0.4],
    probs: [0.25, 0.35, 0.4],
  };
  assert.deepEqual(parseLabResult({ ...lab, after }).after?.biases, [0.1, 0.2, 0.3]);
  assert.throws(() => parseLabResult({ ...lab, probs: [0.2, 0.8] }), /lab\.probs: expected an array of length 3/);
});
