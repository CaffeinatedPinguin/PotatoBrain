// Pure domain helpers: no DOM, no network, no D3. Everything here can be tested with node --test.
// UI wording is Polish; identifiers and comments are English.

import type { Citizen, Decision } from "./api.ts";
import {
  ACTIONS,
  GRANARY_CAPACITY,
  INPUTS,
  OUTCOMES,
  SATISFACTION_WEIGHTS,
  actionMeta,
  inputMeta,
  outcomeMeta,
} from "./labels.ts";

// --- numbers and time -------------------------------------------------------------------------

/** Satisfaction = 1 - (0.35*glod + 0.25*zmeczenie + 0.4*strach), the same formula as sim/world.py. */
export function satisfaction(glod: number, zmeczenie: number, strach: number): number {
  return (
    1 -
    (SATISFACTION_WEIGHTS.hunger * glod +
      SATISFACTION_WEIGHTS.fatigue * zmeczenie +
      SATISFACTION_WEIGHTS.fear * strach)
  );
}

export function satisfactionOf(citizen: Pick<Citizen, "glod" | "zmeczenie" | "strach">): number {
  return satisfaction(citizen.glod, citizen.zmeczenie, citizen.strach);
}

/** Sim tick -> day number (1-based) and hour 0..23. */
export function dayHour(tick: number): { day: number; hour: number } {
  const whole = Math.floor(tick);
  return { day: Math.floor(whole / 24) + 1, hour: ((whole % 24) + 24) % 24 };
}

/** "D12 14:00", matching the HUD in the mockup. */
export function formatDayHour(tick: number): string {
  const { day, hour } = dayHour(tick);
  return "D" + day + " " + String(hour).padStart(2, "0") + ":00";
}

export function formatFixed(value: number, digits = 2): string {
  return value.toFixed(digits);
}

/** "+0.28", "−0.28", "0.00" — the typographic minus of the mockup. */
export function formatSigned(value: number, digits = 2): string {
  const threshold = 0.5 * Math.pow(10, -digits);
  const rounded = Math.abs(value) < threshold ? 0 : value;
  const text = Math.abs(rounded).toFixed(digits);
  if (rounded > 0) return "+" + text;
  if (rounded < 0) return "−" + text;
  return text;
}

export function formatPercent(probability: number): string {
  return Math.round(probability * 100) + "%";
}

/** A negative operand gets parentheses: "(−0.28)" reads as a term, not as two signs. */
export function signedTerm(value: number, digits = 2): string {
  const text = formatSigned(value, digits);
  return value < 0 ? "(" + text + ")" : text;
}

/** The expanded forward pass under the lab waterfall, with one sign per operand. */
export function labFormula(
  inputs: ReadonlyArray<number>,
  weights: ReadonlyArray<number>,
  bias: number,
  score: number,
): string {
  const parts = inputs.map((value, index) => value.toFixed(2) + "×" + signedTerm(weights[index] ?? 0));
  const head = parts.join(" + ");
  let biasText: string;
  if (bias < 0) biasText = " + " + signedTerm(bias);
  else if (bias > 0) biasText = " " + formatSigned(bias);
  else biasText = " + " + formatSigned(bias);
  return head + biasText + " = " + formatSigned(score);
}

export function formatGranary(value: number): string {
  const capped = Math.max(0, Math.min(GRANARY_CAPACITY, value));
  return formatFixed(capped, 0) + "/" + GRANARY_CAPACITY;
}

// --- replay of one decision -------------------------------------------------------------------

export interface ReplayStep {
  step: number;
  title: string;
  text: string;
}

export interface ReplayOptions {
  learningRate?: number;
}

function inputName(index: number): string {
  const meta = inputMeta(index);
  return meta.icon + " " + meta.label;
}

function actionName(action: number): string {
  const meta = actionMeta(action);
  return meta.icon + " " + meta.label;
}

/**
 * The six replay steps for one Decision: inputs, one product, sums with biases, softmax,
 * the draw and finally the learning step. Every number comes from the decision itself.
 */
export function replaySteps(decision: Decision, options: ReplayOptions = {}): ReplayStep[] {
  const learningRate = options.learningRate ?? 1;
  const inputsText = decision.inputs
    .map((value, index) => inputName(index) + " " + formatFixed(value))
    .join(" · ");
  const scoresText = decision.scores
    .map((value, index) => actionName(index) + " " + formatSigned(value))
    .join(" · ");
  const probsText = decision.probs
    .map((value, index) => actionName(index) + " " + formatPercent(value))
    .join(" · ");

  const change = decision.top_change;
  const focusAction = change ? change[0] : decision.action;
  const focusInput = change ? change[1] : 0;
  const focusValue = decision.inputs[focusInput] ?? 0;
  const focusWeight = decision.weights_before[focusAction]?.[focusInput] ?? 0;
  const focusProduct = focusValue * focusWeight;
  const direction =
    focusProduct > 0 ? "popycha do" : focusProduct < 0 ? "odpycha od" : "nie zmienia";

  const chosenName = actionName(decision.action);
  const punished = decision.reward < 0 || decision.outcome === "piorun";
  const outcome = outcomeMeta(decision.outcome);
  const rewardWord = punished ? "kara" : decision.reward > 0 ? "nagroda" : "brak zmiany";

  let learnText = outcome.icon + " " + outcome.label + ": " + rewardWord + " " + formatSigned(decision.reward) + ".";
  learnText +=
    " Szansa na " +
    chosenName +
    ": " +
    formatPercent(decision.p_before) +
    " → " +
    formatPercent(decision.p_after) +
    ".";
  if (change) {
    const [changedAction, changedInput, before, after] = change;
    const probability = decision.probs[changedAction] ?? 0;
    const selected = changedAction === decision.action ? 1 : 0;
    const delta =
      learningRate * decision.reward * (selected - probability) * (decision.inputs[changedInput] ?? 0);
    const calculated = before + delta;
    learnText +=
      " Waga " +
      inputMeta(changedInput).icon +
      "→" +
      actionMeta(changedAction).icon +
      ": " +
      formatSigned(before) +
      " → " +
      formatSigned(after) +
      ".";
    learnText +=
      " wzór learn: " +
      formatSigned(before) +
      " + " +
      formatFixed(learningRate) +
      " · " +
      formatSigned(decision.reward) +
      " · (" +
      formatFixed(selected) +
      " − " +
      formatFixed(probability) +
      ") · " +
      formatFixed(decision.inputs[changedInput] ?? 0) +
      " = " +
      formatSigned(calculated) +
      ".";
  }

  return [
    { step: 1, title: "Wejścia", text: inputsText + "." },
    {
      step: 2,
      title: "Wejście × waga",
      text:
        inputName(focusInput) +
        " × (" +
        formatSigned(focusWeight) +
        ") = " +
        formatSigned(focusProduct) +
        " — " +
        direction +
        " " +
        actionName(focusAction) +
        ".",
    },
    { step: 3, title: "Suma + bias", text: "Wyniki: " + scoresText + " (wejście × waga + bias)." },
    { step: 4, title: "Softmax", text: "Szanse: " + probsText + "." },
    {
      step: 5,
      title: "Rzut kością",
      text: "Wypadło " + chosenName + " (szansa " + formatPercent(decision.p_before) + ") — eksploracja.",
    },
    { step: 6, title: punished ? "Kara → nauka" : "Nagroda → nauka", text: learnText },
  ];
}

// --- replay panel -----------------------------------------------------------------------------

export interface ReplayModel {
  inputs: number[];
  weights: number[][];
  biases?: number[];
  ghost?: number[][];
  probs: number[];
  /** Steps 1-3 have no softmax yet; the brain must write "?" instead of a made-up chance. */
  probsUnknown?: boolean;
  products?: boolean;
  focus?: number;
  highlight?: [number, number];
  chosen?: number;
  /** Step 5: keep the drawn action bright and fade the rest. */
  dimmed?: boolean;
  /** Marker next to the drawn action, e.g. the die of step 5. */
  marker?: string;
}

export function zeroWeights(): number[][] {
  return [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
  ];
}

/** Brain drawing for one replay step: 1-5 are before learning, 6 is after it. */
export function replayModel(decision: Decision, step: number): ReplayModel {
  const focus = decision.top_change?.[0] ?? decision.action;
  if (step === 1) {
    return { inputs: decision.inputs, weights: zeroWeights(), probs: [0, 0, 0], probsUnknown: true };
  }
  if (step === 2) {
    return {
      inputs: decision.inputs,
      weights: decision.weights_before,
      products: true,
      focus,
      probs: [0, 0, 0],
      probsUnknown: true,
    };
  }
  if (step <= 3) {
    return {
      inputs: decision.inputs,
      weights: decision.weights_before,
      biases: decision.biases_before,
      probs: [0, 0, 0],
      probsUnknown: true,
    };
  }
  if (step === 4) {
    return { inputs: decision.inputs, weights: decision.weights_before, probs: decision.probs, probsUnknown: false };
  }
  if (step === 5) {
    return {
      inputs: decision.inputs,
      weights: decision.weights_before,
      probs: decision.probs,
      probsUnknown: false,
      chosen: decision.action,
      dimmed: true,
      marker: "🎲",
    };
  }
  const change = decision.top_change;
  return {
    inputs: decision.inputs,
    weights: decision.weights_after,
    biases: decision.biases_after,
    ghost: decision.weights_before,
    probs: decision.probs,
    probsUnknown: false,
    highlight: change ? [change[0], change[1]] : undefined,
  };
}

export const LIVE_STEP = 6;

export interface ReplaySelection {
  citizen: number | null;
  step: number;
  frozen: Decision | null;
}

export function liveReplay(): ReplaySelection {
  return { citizen: null, step: LIVE_STEP, frozen: null };
}

/** Go live again when another villager is selected; freeze the first decision seen meanwhile. */
export function syncReplay(current: ReplaySelection, citizen: number | null, live: Decision | null): ReplaySelection {
  if (current.citizen !== citizen) return { citizen, step: LIVE_STEP, frozen: null };
  if (current.step < LIVE_STEP && current.frozen === null && live !== null) return { ...current, frozen: live };
  return current;
}

/** A click on step 1-5 freezes the decision; step 6 ("na żywo") returns to the newest one. */
export function pickReplayStep(current: ReplaySelection, live: Decision | null, step: number): ReplaySelection {
  if (step >= LIVE_STEP) return { ...current, step: LIVE_STEP, frozen: null };
  const frozen = current.step < LIVE_STEP && current.frozen !== null ? current.frozen : live;
  return { ...current, step, frozen };
}

/** What the panel draws: the frozen snapshot on steps 1-5, the newest decision on step 6. */
export function replayDecision(selection: ReplaySelection, live: Decision | null): Decision | null {
  if (selection.step >= LIVE_STEP) return live;
  return selection.frozen ?? live;
}

/** Villager movement must end before the next tick: at most 80% of the interval, max 1.5 s. */
export function moveDurationMs(secondsPerTick: number | null | undefined): number {
  const max = 1500;
  if (!secondsPerTick || !Number.isFinite(secondsPerTick)) return max;
  return Math.min(max, 0.8 * secondsPerTick * 1000);
}

export interface HudControlState {
  disabled: boolean;
  pauseOn: boolean;
  /** The speed button that may look active, or null when nothing should be highlighted. */
  speedOn: number | null;
}

/** Without a ready brain the clock cannot move: disable pause, step and speed and highlight none. */
export function hudControls(brainReady: boolean, paused: boolean, speed: number): HudControlState {
  if (!brainReady) return { disabled: true, pauseOn: false, speedOn: null };
  return { disabled: false, pauseOn: paused, speedOn: speed };
}

/** The banner adds its lesson path only when the server error does not already carry one. */
export function needsLessonHint(error: string | null): boolean {
  return error === null || !/docs\/learn|lekcj/i.test(error);
}

// --- map slots --------------------------------------------------------------------------------

export type MapArea = "pole" | "dom" | "spichlerz";

export interface MapPoint {
  x: number;
  y: number;
}

export interface MapSlot extends MapPoint {
  citizen: number;
  action: number;
  area: MapArea;
  /** Position within the area, 0-based. */
  slot: number;
}

function gridSlots(x0: number, y0: number, cols: number, rows: number, dx: number, dy: number): MapPoint[] {
  const points: MapPoint[] = [];
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) {
      points.push({ x: x0 + col * dx, y: y0 + row * dy });
    }
  }
  return points;
}

// Twelve distinct, non-overlapping places per area, in map tiles. Areas do not touch.
const AREA_SLOTS: Record<MapArea, MapPoint[]> = {
  pole: gridSlots(2.6, 3.4, 4, 3, 1.5, 1.5),
  dom: gridSlots(14.2, 4.6, 4, 3, 1.4, 1.1),
  spichlerz: gridSlots(9.8, 7.6, 4, 3, 1.0, 0.8),
};

function areaOfAction(action: number): MapArea {
  if (action === 0) return "pole";
  if (action === 1) return "dom";
  return "spichlerz";
}

/**
 * Place every citizen on a free slot in the area of their last action: work -> field,
 * rest -> house, eat -> granary. Twelve citizens get twelve different (x, y) points.
 */
export function assignSlots(
  citizens: ReadonlyArray<{ id: number }>,
  decisions: ReadonlyArray<{ citizen: number; action: number }>,
): MapSlot[] {
  const actionByCitizen = new Map<number, number>();
  for (const decision of decisions) actionByCitizen.set(decision.citizen, decision.action);

  const ids: number[] = [];
  for (const citizen of citizens) {
    if (!ids.includes(citizen.id)) ids.push(citizen.id);
  }
  if (ids.length === 0) {
    for (const decision of decisions) {
      if (!ids.includes(decision.citizen)) ids.push(decision.citizen);
    }
  }

  const used: Record<MapArea, number> = { pole: 0, dom: 0, spichlerz: 0 };
  const slots: MapSlot[] = [];
  for (const id of ids) {
    const action = actionByCitizen.get(id) ?? 0;
    const area = areaOfAction(action);
    const index = used[area];
    const point = AREA_SLOTS[area][index] ?? AREA_SLOTS[area][0];
    used[area] = index + 1;
    slots.push({ citizen: id, action, area, slot: index, x: point.x, y: point.y });
  }
  return slots;
}

// Re-export the small presentation tables the views need, so they can import domain only.
export { ACTIONS, INPUTS, OUTCOMES };
