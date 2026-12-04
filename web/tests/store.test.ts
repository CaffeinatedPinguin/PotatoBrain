import { test } from "node:test";
import assert from "node:assert/strict";

import {
  createStore,
  decisionFor,
  initialState,
  reduceState,
  reduceTick,
  selectedCitizen,
  selectedDecision,
  withSelection,
} from "../src/store.ts";
import type { Citizen, Clock, Decision, Metric, State, TickPayload, World } from "../src/api.ts";

function citizen(id: number, name: string, glod = 0.2): Citizen {
  return {
    id,
    name,
    female: id % 2 === 0,
    weights: [
      [0.1, -0.2, 0.3, 0],
      [0, 0.4, -0.1, 0.2],
      [0.5, 0, 0.1, -0.3],
    ],
    biases: [0.1, -0.1, 0],
    glod,
    zmeczenie: 0.3,
    strach: 0.1,
  };
}

function decision(citizenId: number, action: 0 | 1 | 2, reward = 0.1): Decision {
  return {
    citizen: citizenId,
    inputs: [0.2, 0.3, 0.1, 0],
    scores: [0.1, 0.2, 0.3],
    probs: [0.2, 0.3, 0.5],
    action,
    outcome: "praca",
    reward,
    parts: { glod: 0.01, zmeczenie: -0.02, strach: 0, zaplata: reward },
    weights_before: citizen(citizenId, "x").weights,
    biases_before: [0, 0, 0],
    weights_after: citizen(citizenId, "x").weights,
    biases_after: [0.01, 0, 0],
    p_before: 0.2,
    p_after: 0.21,
    top_change: [action, 0, 0.1, 0.11],
  };
}

function world(tick: number, citizens: Citizen[], decisions: Decision[]): World {
  return {
    tick,
    granary: 64,
    storm_hours_left: 0,
    granary_empty: false,
    citizens,
    last_decisions: decisions,
  };
}

function clock(tick: number, paused = false): Clock {
  return { paused, speed: 1, tick, seconds_per_tick: 3600, next_tick_in: 60 };
}

function metric(tick: number): Metric {
  return {
    tick,
    p_work_storm: 0.12,
    avg_satisfaction: 0.7,
    avg_reward: 0.03,
    granary: 64,
    storm: false,
    actions: [4, 4, 4],
  };
}

function state(tick: number): State {
  const citizens = [citizen(0, "Ania"), citizen(1, "Bartek")];
  return {
    world: world(tick, citizens, [decision(0, 0), decision(1, 1)]),
    clock: clock(tick),
    brain: { ready: true, error: null },
    labels: { inputs: ["głód", "zmęczenie", "strach", "burza"], actions: ["PRACUJ", "ODPOCZYWAJ", "JEDZ"] },
    learning_rate: 0.5,
  };
}

function tickPayload(tick: number, decisions: Decision[]): TickPayload {
  const citizens = [citizen(0, "Ania"), citizen(1, "Bartek")];
  return { world: world(tick, citizens, decisions), events: [], metrics: metric(tick), clock: clock(tick) };
}

test("initial state has no world and no selection", () => {
  const state0 = initialState();
  assert.equal(state0.world, null);
  assert.equal(state0.selectedId, null);
  assert.equal(state0.brain.ready, false);
  assert.equal(selectedCitizen(state0), null);
  assert.equal(selectedDecision(state0), null);
});

test("applyState replaces the world, clock, brain and labels and selects the first citizen", () => {
  const next = reduceState(initialState(), state(12));
  assert.equal(next.world?.tick, 12);
  assert.equal(next.clock?.tick, 12);
  assert.equal(next.brain.ready, true);
  assert.equal(next.learningRate, 0.5);
  assert.equal(next.labels?.inputs[3], "burza");
  assert.equal(next.selectedId, 0);
  assert.equal(selectedCitizen(next)?.name, "Ania");
  assert.equal(selectedDecision(next)?.action, 0);
});

test("the selected villager and their fresh decision survive a tick", () => {
  const before = withSelection(reduceState(initialState(), state(12)), 1);
  assert.equal(selectedCitizen(before)?.name, "Bartek");

  const after = reduceTick(before, tickPayload(13, [decision(0, 2), decision(1, 2, -0.28)]));
  assert.equal(after.world?.tick, 13);
  assert.equal(after.clock?.tick, 13);
  assert.equal(after.selectedId, 1, "a click on the map must not be forgotten by the next tick");
  assert.equal(selectedCitizen(after)?.name, "Bartek");
  assert.equal(selectedDecision(after)?.action, 2);
  assert.equal(selectedDecision(after)?.reward, -0.28);
  assert.equal(after.metrics.length, 1);
});

test("a tick with no decision does not blow up and keeps the selected villager", () => {
  const before = withSelection(reduceState(initialState(), state(12)), 1);
  const after = reduceTick(before, tickPayload(13, []));

  assert.equal(after.selectedId, 1);
  assert.equal(selectedCitizen(after)?.name, "Bartek");
  assert.equal(selectedDecision(after), null);
  assert.equal(decisionFor(after, 1), null);
  assert.equal(decisionFor(after, null), null);
  assert.equal(after.world?.last_decisions.length, 0);
});

test("createStore notifies subscribers on state, tick, clock, status and selection", () => {
  const store = createStore();
  const seen: number[] = [];
  const unsubscribe = store.subscribe((current) => seen.push(current.selectedId ?? -1));

  store.applyState(state(12));
  store.select(1);
  store.applyTick(tickPayload(13, [decision(1, 1)]));
  store.applyClock(clock(13, true));
  store.applyStatus({ brain: { ready: false, error: "boom" }, clock: clock(13, true) });
  store.setStreamError("offline");

  assert.deepEqual(seen, [0, 1, 1, 1, 1, 1]);
  assert.equal(store.getState().selectedId, 1);
  assert.equal(store.getState().brain.ready, false);
  assert.equal(store.getState().brain.error, "boom");
  assert.equal(store.getState().streamError, "offline");

  unsubscribe();
  store.select(0);
  assert.equal(seen.length, 6, "unsubscribe stops notifications");
});
