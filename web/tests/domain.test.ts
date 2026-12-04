import { test } from "node:test";
import assert from "node:assert/strict";

import {
  assignSlots,
  dayHour,
  formatDayHour,
  formatPercent,
  formatSigned,
  hudControls,
  labFormula,
  liveReplay,
  moveDurationMs,
  needsLessonHint,
  pickReplayStep,
  replayDecision,
  replayModel,
  replaySteps,
  satisfaction,
  syncReplay,
} from "../src/domain.ts";
import type { Decision } from "../src/api.ts";

test("satisfaction uses the stage 1 weights", () => {
  assert.ok(Math.abs(satisfaction(0.6, 0.2, 0) - 0.74) < 1e-12);
  assert.ok(Math.abs(satisfaction(0, 0, 0) - 1) < 1e-12);
  assert.ok(Math.abs(satisfaction(1, 1, 1) - 0) < 1e-12);
  assert.ok(Math.abs(satisfaction(0.5, 0.5, 0.5) - 0.5) < 1e-12);
});

test("dayHour maps ticks to a 1-based day and hour", () => {
  assert.deepEqual(dayHour(0), { day: 1, hour: 0 });
  assert.deepEqual(dayHour(23), { day: 1, hour: 23 });
  assert.deepEqual(dayHour(24), { day: 2, hour: 0 });
  assert.deepEqual(dayHour(287), { day: 12, hour: 23 });
  assert.equal(formatDayHour(287), "D12 23:00");
});

test("number formatting matches the HUD", () => {
  assert.equal(formatSigned(-0.28), "−0.28");
  assert.equal(formatSigned(0.5), "+0.50");
  assert.equal(formatPercent(0.2003), "20%");
  assert.equal(formatPercent(0.105), "11%");
});

const lightningDecision: Decision = {
  citizen: 1,
  inputs: [0.6, 0.2, 0, 1],
  scores: [-0.4, 0.24, 0.34],
  probs: [0.20030380503557765, 0.37987233630199985, 0.4198238586624224],
  action: 0,
  outcome: "piorun",
  reward: -0.28,
  parts: { glod: 0, zmeczenie: 0, strach: -0.28, zaplata: 0.064 },
  weights_before: [
    [0.1, -0.3, -0.2, -0.8],
    [-0.1, 0.5, 0.3, 0.2],
    [0.9, 0, -0.1, 0],
  ],
  biases_before: [0.4, 0, -0.2],
  weights_after: [
    [-0.023, -0.34, -0.2, -1.02391],
    [-0.04, 0.52, 0.3, 0.30636],
    [0.97, 0.02, -0.1, 0.11755],
  ],
  biases_after: [0.17609, 0.10636, -0.08245],
  p_before: 0.20030380503557765,
  p_after: 0.1,
  top_change: [0, 3, -0.8, -1.02391],
};

test("replay builds six steps and shows the lightning punishment with the weight change", () => {
  const steps = replaySteps(lightningDecision, { learningRate: 1 });
  assert.equal(steps.length, 6);
  assert.deepEqual(
    steps.map((step) => step.step),
    [1, 2, 3, 4, 5, 6],
  );
  assert.equal(steps[0].title, "Wejścia");
  assert.match(steps[0].text, /głód 0\.60/);
  assert.match(steps[1].text, /burza × \(−0\.80\) = −0\.80/);
  assert.match(steps[2].text, /PRACUJ −0\.40/);
  assert.match(steps[3].text, /20%/);
  assert.match(steps[4].text, /Wypadło .*PRACUJ/);

  const last = steps[5];
  assert.equal(last.title, "Kara → nauka");
  assert.match(last.text.toLowerCase(), /kara/);
  assert.ok(last.text.includes("−0.28"), last.text);
  assert.ok(last.text.includes("−0.80 → −1.02"), last.text);
  assert.ok(last.text.includes("20% → 10%"), last.text);
  assert.match(last.text, /wzór learn/);
});

test("replay step 5 marks the drawn action statically and dims the others", () => {
  const four = replayModel(lightningDecision, 4);
  const five = replayModel(lightningDecision, 5);

  assert.equal(four.chosen, undefined);
  assert.equal(four.marker, undefined);
  assert.equal(four.dimmed, undefined);
  assert.deepEqual(five.probs, four.probs, "the draw shows the same softmax chances as step 4");
  assert.equal(five.chosen, 0);
  assert.equal(five.marker, "🎲");
  assert.equal(five.dimmed, true);
});

test("replay freezes the decision until step 6 or another villager", () => {
  const later: Decision = { ...lightningDecision, action: 1, reward: 0.2 };
  let replay = syncReplay(liveReplay(), 1, lightningDecision);
  assert.equal(replayDecision(replay, lightningDecision), lightningDecision, "default is live");

  replay = pickReplayStep(replay, lightningDecision, 3);
  assert.equal(replayDecision(replay, later), lightningDecision, "ticks keep the snapshot");
  replay = pickReplayStep(replay, later, 4);
  assert.equal(replayDecision(replay, later), lightningDecision, "another step keeps the same snapshot");

  replay = pickReplayStep(replay, later, 6);
  assert.equal(replayDecision(replay, later), later, "step 6 is live again");
  replay = pickReplayStep(replay, later, 2);
  const other = syncReplay(replay, 2, later);
  assert.equal(other.step, 6, "another villager resets to live");
  assert.equal(replayDecision(other, later), later);
});

test("villager movement ends within 80% of the tick interval and never above 1.5 s", () => {
  assert.equal(moveDurationMs(1), 800, "a 1 s tick leaves 800 ms");
  assert.equal(moveDurationMs(2), 1500, "1000 ms interval is capped at 1500 ms");
  assert.equal(moveDurationMs(0.5), 400);
  assert.equal(moveDurationMs(3600), 1500);
  assert.equal(moveDurationMs(null), 1500);
  assert.equal(moveDurationMs(0), 1500);
});

test("the brain banner adds its lesson path only when the error lacks one", () => {
  assert.equal(needsLessonHint(null), true);
  assert.equal(needsLessonHint("forward i softmax muszą zwracać 3 liczby."), true);
  assert.equal(needsLessonHint("Mózg jeszcze nie jest napisany: Lekcja: docs/learn/01-neuron.md"), false);
});

test("assignSlots gives twelve citizens twelve distinct places by last action", () => {
  const citizens = Array.from({ length: 12 }, (_, id) => ({ id }));
  const actions = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2];
  const decisions = citizens.map((citizen, index) => ({ citizen: citizen.id, action: actions[index] }));
  const slots = assignSlots(citizens, decisions);

  assert.equal(slots.length, 12);
  assert.equal(new Set(slots.map((slot) => slot.citizen)).size, 12);
  assert.equal(new Set(slots.map((slot) => slot.x + "," + slot.y)).size, 12);
  for (const [index, slot] of slots.entries()) {
    const expected = actions[index] === 0 ? "pole" : actions[index] === 1 ? "dom" : "spichlerz";
    assert.equal(slot.area, expected);
  }
});

test("assignSlots keeps twelve places even when everyone picks the same action", () => {
  const citizens = Array.from({ length: 12 }, (_, id) => ({ id }));
  const decisions = citizens.map((citizen) => ({ citizen: citizen.id, action: 0 }));
  const slots = assignSlots(citizens, decisions);
  assert.equal(new Set(slots.map((slot) => slot.x + "," + slot.y)).size, 12);
});

test("replay steps 1-3 show unknown chances instead of 0% 0% 0%", () => {
  for (const step of [1, 2, 3]) {
    assert.equal(replayModel(lightningDecision, step).probsUnknown, true, "step " + step);
  }
  for (const step of [4, 5, 6]) {
    const model = replayModel(lightningDecision, step);
    assert.notEqual(model.probsUnknown, true, "step " + step + " already has softmax chances");
    assert.deepEqual(model.probs, lightningDecision.probs);
  }
});

test("the lab formula keeps one sign per term, including the bias", () => {
  const positive = labFormula([0.6, 0.2, 0.56, 1], [0.1, -0.3, -0.2, -0.8], 0.4, -0.512);
  assert.ok(!positive.includes("+ +"), positive);
  assert.ok(positive.includes("0.20×(−0.30)"), positive);
  assert.ok(positive.includes("+0.40"), positive);
  assert.ok(positive.endsWith("= −0.51"), positive);

  const negative = labFormula([0.5], [0.2], -0.2, -0.1);
  assert.ok(negative.includes("+ (−0.20)"), negative);
  assert.ok(!negative.includes("+ +"), negative);
});

test("without a ready brain every clock control is disabled and unlit", () => {
  assert.deepEqual(hudControls(false, false, 1), { disabled: true, pauseOn: false, speedOn: null });
  assert.deepEqual(hudControls(false, true, 3600), { disabled: true, pauseOn: false, speedOn: null });
  assert.deepEqual(hudControls(true, true, 2), { disabled: false, pauseOn: true, speedOn: 2 });
  assert.deepEqual(hudControls(true, false, 1), { disabled: false, pauseOn: false, speedOn: 1 });
});
